"""
Refinement Ablation Models for Reviewer 3
==========================================
ไฟล์นี้สร้าง model variants ที่แทน Diffusion ด้วย:
  1) MLP Head (deterministic refinement)
  2) MC Dropout (uncertainty via dropout at inference)
  3) Quantile Regression (uncertainty via quantile loss)

วิธีใช้: copy ไฟล์นี้ไปที่ xFMixAR/models_diffusion/refinement_ablation.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from models_diffusion.xlstm_module import xLSTMEncoder


class BaseRefinementModel(nn.Module):
    """
    Base class: เหมือน DDPM แต่ไม่มี diffusion
    ใช้ AR + xLSTM + Future Mixup เหมือนเดิม แต่ step สุดท้ายเปลี่ยน
    """
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.input_size = args.num_vars
        self.pred_len = args.pred_len
        self.seq_len = args.seq_len
        self.label_len = args.label_len

        # === Step 2: Channel-wise AR (เหมือน DDPM.py) ===
        ar_input_len = self.label_len
        self.ar_models = nn.ModuleList([
            nn.Linear(ar_input_len, self.pred_len)
            for _ in range(self.input_size)
        ])

        # === Step 3: xLSTM Encoder (เหมือน DDPM.py) ===
        xlstm_hidden = getattr(args, 'xlstm_hidden', 64)
        xlstm_layers = getattr(args, 'xlstm_layers', 2)
        self.xlstm_encoder = xLSTMEncoder(
            input_size=self.input_size,
            hidden_size=xlstm_hidden,
            num_layers=xlstm_layers
        )

        # === Step 4: F(h_t) projection ===
        self.F_proj = nn.Linear(xlstm_hidden, self.pred_len * self.input_size)

        # === Future Mixup parameters ===
        gamma_init = getattr(args, 'gamma_init', 0.1)
        self.m_k_logit = nn.Parameter(torch.zeros(1, self.input_size, self.pred_len))
        self.gamma = nn.Parameter(torch.tensor(gamma_init))

    def compute_ar_and_xlstm(self, batch_x, batch_x_mark):
        """
        ส่วน AR + xLSTM + Future Mixup (เหมือน DDPM.py ทุกประการ)
        Returns: z_combined [B, D, 2H], z_ar [B, D, H], mean_, std_
        """
        B, L, D = batch_x.shape
        H = self.pred_len

        # Instance normalization (mean-only)
        mean_ = batch_x.mean(dim=1, keepdim=True)  # [B,1,D]
        std_ = torch.ones_like(mean_)
        x_enc_n = batch_x - mean_

        # Step 2: AR per-channel
        x_ar_input = x_enc_n[:, -self.label_len:, :]  # [B, label_len, D]
        z_ar_list = []
        with torch.no_grad():
            for i in range(D):
                z_i = self.ar_models[i](x_ar_input[:, :, i])  # [B, H]
                z_ar_list.append(z_i)
        z_ar = torch.stack(z_ar_list, dim=1)  # [B, D, H]

        # Step 3: xLSTM
        h_last = self.xlstm_encoder(x_enc_n)  # [B, xlstm_hidden]
        F_ht = self.F_proj(h_last)  # [B, D*H]
        F_ht = F_ht.view(B, D, H)  # [B, D, H]

        # Step 4: Future Mixup
        m_k = torch.sigmoid(self.m_k_logit)  # [1, D, H]

        return F_ht, z_ar, m_k, mean_, std_


class MLPRefinement(BaseRefinementModel):
    """
    Variant 1: Deterministic MLP Head
    แทน diffusion ด้วย MLP(z_combined) → prediction
    """
    def __init__(self, args):
        super().__init__(args)
        H = self.pred_len
        D = self.input_size
        hidden_dim = H * 2

        # MLP head แทน diffusion
        self.mlp_head = nn.Sequential(
            nn.Linear(2 * H, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, H)
        )

    def forward(self, batch_x, batch_x_mark, dec_inp, batch_y_mark, sample_times=1):
        B, L, D = batch_x.shape
        H = self.pred_len

        F_ht, z_ar, m_k, mean_, std_ = self.compute_ar_and_xlstm(batch_x, batch_x_mark)

        # Future Mixup (training: use ground truth; inference: use z_ar)
        if self.training:
            # Ground truth for x_hat_0
            batch_y_target = dec_inp[:, -H:, :]  # [B, H, D]
            mean_expanded = mean_.squeeze(1).unsqueeze(-1)  # [B, D, 1]
            batch_y_n = batch_y_target.permute(0, 2, 1) - mean_expanded  # [B, D, H]
            x_hat_0 = batch_y_n
        else:
            x_hat_0 = z_ar

        z_mix = m_k * F_ht + (1.0 - m_k) * x_hat_0 + self.gamma * z_ar
        z_combined = torch.cat([z_mix, z_ar], dim=-1)  # [B, D, 2H]

        # MLP refinement (per channel)
        out = self.mlp_head(z_combined)  # [B, D, H]

        # Denormalization
        out = out.permute(0, 2, 1)  # [B, H, D]
        mean_rep = mean_.repeat(1, H, 1)  # [B, H, D]
        std_rep = std_.repeat(1, H, 1)
        out = out * std_rep + mean_rep

        if not self.training:
            out = out.unsqueeze(1).repeat(1, sample_times, 1, 1)  # [B, S, H, D]

        # Return format เหมือน DDPM: (outputs, batch_x, batch_y, mean, label)
        batch_y = dec_inp[:, -H:, :]
        return out, batch_x, batch_y, None, None

    def train_forward(self, batch_x, batch_x_mark, dec_inp, batch_y_mark):
        """สำหรับ training — return loss"""
        B, L, D = batch_x.shape
        H = self.pred_len

        F_ht, z_ar, m_k, mean_, std_ = self.compute_ar_and_xlstm(batch_x, batch_x_mark)

        # Ground truth
        batch_y_target = dec_inp[:, -H:, :]  # [B, H, D]
        mean_expanded = mean_.squeeze(1).unsqueeze(-1)  # [B, D, 1]
        batch_y_n = batch_y_target.permute(0, 2, 1) - mean_expanded  # [B, D, H]

        z_mix = m_k * F_ht + (1.0 - m_k) * batch_y_n + self.gamma * z_ar
        z_combined = torch.cat([z_mix, z_ar], dim=-1)  # [B, D, 2H]

        out = self.mlp_head(z_combined)  # [B, D, H]

        # Loss: MSE on normalized predictions
        loss = F.mse_loss(out, batch_y_n)
        return loss


class MCDropoutRefinement(BaseRefinementModel):
    """
    Variant 2: MLP + MC Dropout
    เหมือน MLP แต่ใช้ dropout ตอน inference เพื่อ uncertainty estimation
    """
    def __init__(self, args):
        super().__init__(args)
        H = self.pred_len
        D = self.input_size
        hidden_dim = H * 2
        dropout_rate = 0.1

        self.mlp_head = nn.Sequential(
            nn.Linear(2 * H, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, H)
        )

    def forward(self, batch_x, batch_x_mark, dec_inp, batch_y_mark, sample_times=1):
        B, L, D = batch_x.shape
        H = self.pred_len

        F_ht, z_ar, m_k, mean_, std_ = self.compute_ar_and_xlstm(batch_x, batch_x_mark)

        if self.training:
            batch_y_target = dec_inp[:, -H:, :]
            mean_expanded = mean_.squeeze(1).unsqueeze(-1)
            batch_y_n = batch_y_target.permute(0, 2, 1) - mean_expanded
            x_hat_0 = batch_y_n
        else:
            x_hat_0 = z_ar

        z_mix = m_k * F_ht + (1.0 - m_k) * x_hat_0 + self.gamma * z_ar
        z_combined = torch.cat([z_mix, z_ar], dim=-1)

        if not self.training and sample_times > 1:
            # MC Dropout: enable dropout at inference, sample multiple times
            self.mlp_head.train()  # enable dropout
            samples = []
            for _ in range(sample_times):
                out_s = self.mlp_head(z_combined)  # [B, D, H]
                out_s = out_s.permute(0, 2, 1)  # [B, H, D]
                mean_rep = mean_.repeat(1, H, 1)
                std_rep = std_.repeat(1, H, 1)
                out_s = out_s * std_rep + mean_rep
                samples.append(out_s)
            self.mlp_head.eval()  # restore
            out = torch.stack(samples, dim=1)  # [B, S, H, D]
        else:
            out = self.mlp_head(z_combined)
            out = out.permute(0, 2, 1)
            mean_rep = mean_.repeat(1, H, 1)
            std_rep = std_.repeat(1, H, 1)
            out = out * std_rep + mean_rep
            if not self.training:
                out = out.unsqueeze(1).repeat(1, sample_times, 1, 1)

        batch_y = dec_inp[:, -H:, :]
        return out, batch_x, batch_y, None, None

    def train_forward(self, batch_x, batch_x_mark, dec_inp, batch_y_mark):
        B, L, D = batch_x.shape
        H = self.pred_len

        F_ht, z_ar, m_k, mean_, std_ = self.compute_ar_and_xlstm(batch_x, batch_x_mark)

        batch_y_target = dec_inp[:, -H:, :]
        mean_expanded = mean_.squeeze(1).unsqueeze(-1)
        batch_y_n = batch_y_target.permute(0, 2, 1) - mean_expanded

        z_mix = m_k * F_ht + (1.0 - m_k) * batch_y_n + self.gamma * z_ar
        z_combined = torch.cat([z_mix, z_ar], dim=-1)

        out = self.mlp_head(z_combined)
        loss = F.mse_loss(out, batch_y_n)
        return loss


class QuantileRefinement(BaseRefinementModel):
    """
    Variant 3: Quantile Regression Head
    Output quantiles (0.1, 0.5, 0.9) แทน diffusion samples
    """
    def __init__(self, args):
        super().__init__(args)
        H = self.pred_len
        D = self.input_size
        hidden_dim = H * 2
        self.quantiles = [0.1, 0.5, 0.9]
        self.num_quantiles = len(self.quantiles)

        self.mlp_head = nn.Sequential(
            nn.Linear(2 * H, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, H * self.num_quantiles)  # output 3 quantiles
        )

    def quantile_loss(self, pred, target, quantiles):
        """Pinball loss for quantile regression"""
        losses = []
        for i, q in enumerate(quantiles):
            errors = target - pred[:, :, :, i]  # [B, D, H]
            losses.append(torch.max(q * errors, (q - 1) * errors).mean())
        return sum(losses) / len(losses)

    def forward(self, batch_x, batch_x_mark, dec_inp, batch_y_mark, sample_times=1):
        B, L, D = batch_x.shape
        H = self.pred_len

        F_ht, z_ar, m_k, mean_, std_ = self.compute_ar_and_xlstm(batch_x, batch_x_mark)

        if self.training:
            batch_y_target = dec_inp[:, -H:, :]
            mean_expanded = mean_.squeeze(1).unsqueeze(-1)
            batch_y_n = batch_y_target.permute(0, 2, 1) - mean_expanded
            x_hat_0 = batch_y_n
        else:
            x_hat_0 = z_ar

        z_mix = m_k * F_ht + (1.0 - m_k) * x_hat_0 + self.gamma * z_ar
        z_combined = torch.cat([z_mix, z_ar], dim=-1)

        raw_out = self.mlp_head(z_combined)  # [B, D, H*3]
        raw_out = raw_out.view(B, D, H, self.num_quantiles)  # [B, D, H, 3]

        # ใช้ median (quantile 0.5) เป็น point prediction
        out_median = raw_out[:, :, :, 1]  # [B, D, H]
        out_median = out_median.permute(0, 2, 1)  # [B, H, D]
        mean_rep = mean_.repeat(1, H, 1)
        std_rep = std_.repeat(1, H, 1)
        out_median = out_median * std_rep + mean_rep

        if not self.training:
            # สร้าง "samples" จาก quantiles สำหรับ CRPS
            samples = []
            for qi in range(self.num_quantiles):
                out_q = raw_out[:, :, :, qi].permute(0, 2, 1)  # [B, H, D]
                out_q = out_q * std_rep + mean_rep
                samples.append(out_q)
            # Repeat median to fill sample_times
            out = out_median.unsqueeze(1).repeat(1, sample_times, 1, 1)
        else:
            out = out_median.unsqueeze(1)

        batch_y = dec_inp[:, -H:, :]
        return out, batch_x, batch_y, None, None

    def train_forward(self, batch_x, batch_x_mark, dec_inp, batch_y_mark):
        B, L, D = batch_x.shape
        H = self.pred_len

        F_ht, z_ar, m_k, mean_, std_ = self.compute_ar_and_xlstm(batch_x, batch_x_mark)

        batch_y_target = dec_inp[:, -H:, :]
        mean_expanded = mean_.squeeze(1).unsqueeze(-1)
        batch_y_n = batch_y_target.permute(0, 2, 1) - mean_expanded

        z_mix = m_k * F_ht + (1.0 - m_k) * batch_y_n + self.gamma * z_ar
        z_combined = torch.cat([z_mix, z_ar], dim=-1)

        raw_out = self.mlp_head(z_combined).view(B, D, H, self.num_quantiles)

        # Pinball loss
        target_expanded = batch_y_n.unsqueeze(-1).expand_as(raw_out)  # [B, D, H, 3]
        loss = self.quantile_loss(raw_out, target_expanded, self.quantiles)
        return loss
