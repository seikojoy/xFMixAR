"""
xFMixAR Model (DDPM.py)
========================
Hybrid Diffusion-xLSTM Framework for Time Series Prediction.

Architecture (Paper Section 3.3):
  Step 1: Data Preparation (lookback/forecast split, normalization)
  Step 2: Channel-wise AR modeling → z_ar
  Step 3: xLSTM encoding → h_t, then F(h_t) = W_F·h_t + b_F
  Step 4: Future Mixup → z_mix = m_k⊙F(h_t) + (1-m_k)⊙x̂₀ + γ·z_ar  (Eq.12)
  Step 5: Feature Concatenation → z_combined = concat(z_mix, z_ar)
  Step 6: Diffusion Refinement (100-step DDPM)
"""

from typing import List, Optional, Tuple, Union
from typing import Any, Dict
from functools import partial
from inspect import isfunction
from tqdm import tqdm
import math
import torch
import torch.nn as nn
from torch import nn, einsum
import torch.nn.functional as F
from torch.nn.modules import loss
import numpy as np

from einops import rearrange, repeat
from einops.layers.torch import Rearrange

from models_diffusion.DDPM_modules.DDPM_CNNNet import CNN_DiffusionUnet
from models_diffusion.diffusion_worker import Diffusion_Worker
from models_diffusion.xlstm_module import xLSTMEncoder

from .samplers.dpm_sampler import DPMSolverSampler


class Model(nn.Module):
    
    def __init__(self, args):
        super(Model, self).__init__()

        self.args = args
        self.device = args.device

        self.seq_len = args.seq_len
        self.pred_len = args.pred_len
        self.label_len = args.label_len
        self.input_size = args.num_vars
        self.diff_steps = args.diff_steps

        # ============================================================
        # Step 2: Channel-wise AR Model (Paper Section 3.3.2)
        # Applied independently to each variable
        # ============================================================
        self.short_term_range = args.label_len
        self.ar_models = nn.ModuleList()
        for i in range(self.input_size):
            self.ar_models.append(nn.Linear(self.short_term_range, self.pred_len))
        
        # ============================================================
        # Step 3: xLSTM Encoder (Paper Section 3.3.3)
        # ============================================================
        xlstm_hidden = getattr(args, 'xlstm_hidden', 64)
        xlstm_layers = getattr(args, 'xlstm_layers', 2)
        self.xlstm_encoder = xLSTMEncoder(
            input_size=self.input_size,
            hidden_size=xlstm_hidden,
            num_layers=xlstm_layers,
            dropout=0.1,
        )
        
        # F(h_t) projection: W_F·h_t + b_F
        self.F_proj = nn.Linear(xlstm_hidden, self.pred_len * self.input_size)
        
        # ============================================================
        # Step 4: Future Mixup Parameters (Paper Eq.12)
        # m_k: learnable tensor [1, D, H] for element-wise operation
        # γ: learnable scalar
        # ============================================================
        self.m_k_logit = nn.Parameter(torch.zeros(1, self.input_size, self.pred_len)) 
        gamma_init = getattr(args, 'gamma_init', 0.1)
        self.gamma = nn.Parameter(torch.tensor(gamma_init))
        
        # ============================================================
        # Step 6: Diffusion Refinement (Paper Section 3.3.6)
        # ============================================================
        cond_len = 2 * self.pred_len  # z_mix (H) + z_ar (H) = 2H
        
        u_net = CNN_DiffusionUnet(args, self.input_size, cond_len, self.pred_len, self.diff_steps)
        self.diffusion_worker = Diffusion_Worker(args, u_net, self.diff_steps)

        if args.type_sampler == "none":
            pass
        elif args.type_sampler == "dpm":
            assert self.args.parameterization == "x_start"
            self.sampler = DPMSolverSampler(u_net, self.diffusion_worker)

        self.norm_len = args.label_len

    def _compute_ar(self, x_enc):
        B, L, D = x_enc.shape
        z_ar = torch.zeros(B, D, self.pred_len, device=x_enc.device, dtype=x_enc.dtype)
        for i in range(D):
            z_ar[:, i, :] = self.ar_models[i](x_enc[:, -self.short_term_range:, i])
        return z_ar

    def _compute_xlstm_features(self, x_enc):
        B = x_enc.shape[0]
        _, h_last = self.xlstm_encoder(x_enc)
        F_ht = self.F_proj(h_last)  
        F_ht = F_ht.view(B, self.input_size, self.pred_len) 
        return F_ht

    def _future_mixup(self, F_ht, x_hat_0, z_ar):
        m_k = torch.sigmoid(self.m_k_logit)  # Shape [1, D, H], broadcasts to [B, D, H]
        z_mix = m_k * F_ht + (1.0 - m_k) * x_hat_0 + self.gamma * z_ar
        return z_mix

    def _normalize(self, x_enc, x_dec, z_ar):
        mean_ = torch.mean(x_enc[:, -self.norm_len:, :], dim=1).unsqueeze(1)
        std_ = torch.ones_like(torch.std(x_enc, dim=1).unsqueeze(1))
        
        seq_len_enc = x_enc.shape[1]
        x_enc_n = (x_enc - mean_.repeat(1, seq_len_enc, 1)) / (std_.repeat(1, seq_len_enc, 1) + 1e-5)
        
        seq_len_dec = x_dec.shape[1]
        x_dec_n = (x_dec - mean_.repeat(1, seq_len_dec, 1)) / (std_.repeat(1, seq_len_dec, 1) + 1e-5)
        
        mean_ar = mean_.squeeze(1).unsqueeze(-1)  
        std_ar = std_.squeeze(1).unsqueeze(-1)      
        z_ar_n = (z_ar - mean_ar) / (std_ar + 1e-5)
        
        return x_enc_n, x_dec_n, z_ar_n, mean_, std_

    def pretrain_forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        
        self.diffusion_worker.eval()
        self.xlstm_encoder.eval()
        
        for ar in self.ar_models:
            ar.train()
        
        z_ar = self._compute_ar(x_enc) 
        target = x_dec[:, -self.pred_len:, :].permute(0, 2, 1)  
        
        f_dim = -1 if self.args.features == 'MS' else 0
        loss = F.mse_loss(z_ar[:, f_dim:, :], target[:, f_dim:, :])
        
        return loss

    def train_forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        
        self.diffusion_worker.train()
        self.xlstm_encoder.train()
        
        for ar in self.ar_models:
            ar.eval()
        
        with torch.no_grad():
            z_ar_raw = self._compute_ar(x_enc)  
        
        if self.args.use_window_normalization:
            x_enc_n, x_dec_n, z_ar, mean_, std_ = self._normalize(x_enc, x_dec, z_ar_raw)
        else:
            x_enc_n, x_dec_n = x_enc, x_dec
            z_ar = z_ar_raw
        
        x_future = x_dec_n[:, -self.pred_len:, :].permute(0, 2, 1)  
        
        F_ht = self._compute_xlstm_features(x_enc_n)  
        
        x_hat_0 = x_future  
        z_mix = self._future_mixup(F_ht, x_hat_0, z_ar) 
        
        z_combined = torch.cat([z_mix, z_ar], dim=-1)  
        
        f_dim = -1 if self.args.features in ['MS'] else 0
        loss = self.diffusion_worker(x_future[:, f_dim:, :], z_combined)
        
        return loss

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None, sample_times=5):
        
        self.diffusion_worker.eval()
        self.xlstm_encoder.eval()
        for ar in self.ar_models:
            ar.eval()
        
        z_ar_raw = self._compute_ar(x_enc)  
        
        if self.args.use_window_normalization:
            x_enc_n, x_dec_n, z_ar, mean_, std_ = self._normalize(x_enc, x_dec, z_ar_raw)
        else:
            x_enc_n, x_dec_n = x_enc, x_dec
            z_ar = z_ar_raw
            mean_, std_ = None, None
        
        x_future = x_dec_n[:, -self.pred_len:, :].permute(0, 2, 1)  
        
        F_ht = self._compute_xlstm_features(x_enc_n)  
        
        x_hat_0 = z_ar  
        z_mix = self._future_mixup(F_ht, x_hat_0, z_ar)  
        
        z_combined = torch.cat([z_mix, z_ar], dim=-1)  
        
        B = x_enc.shape[0]
        nF = 1 if self.args.features in ['MS'] else self.input_size
        nL = self.pred_len
        shape = [nF, nL]
        
        all_outs = []
        for i in range(sample_times):
            start_code = torch.randn((B, nF, nL), device=self.device)
            
            if self.args.type_sampler == "none":
                f_dim = -1 if self.args.features in ['MS'] else 0
                outs_i = self.diffusion_worker.sample(x_future[:, f_dim:, :], z_combined)
            else:
                samples_ddim, _ = self.sampler.sample(
                    S=20,
                    conditioning=z_combined,
                    batch_size=B,
                    shape=shape,
                    verbose=False,
                    unconditional_guidance_scale=1.0,
                    unconditional_conditioning=None,
                    eta=0.,
                    x_T=start_code,
                )
                outs_i = samples_ddim.permute(0, 2, 1)
            
            if self.args.use_window_normalization and mean_ is not None:
                out_len = outs_i.shape[1]
                outs_i = outs_i * std_.repeat(1, out_len, 1) + mean_.repeat(1, out_len, 1)
            
            all_outs.append(outs_i)
        
        all_outs = torch.stack(all_outs, dim=0)
        
        outs = all_outs.permute(1, 0, 2, 3)
        f_dim = -1 if self.args.features in ['MS'] else 0
        outs = outs[:, :, -self.pred_len:, f_dim:]
        
        if self.args.use_window_normalization and mean_ is not None:
            out_len = x_enc_n.shape[1]
            x_enc_out = x_enc_n * std_.repeat(1, out_len, 1) + mean_.repeat(1, out_len, 1)
            out_len = x_dec_n.shape[1]
            x_dec_out = x_dec_n * std_.repeat(1, out_len, 1) + mean_.repeat(1, out_len, 1)
        else:
            x_enc_out = x_enc
            x_dec_out = x_dec
        
        return outs, x_enc_out[:, :, f_dim:], x_dec_out[:, -self.pred_len:, f_dim:], None, None