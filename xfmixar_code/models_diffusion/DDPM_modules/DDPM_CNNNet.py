"""
CNN Denoising Network for xFMixAR (DDPM_CNNNet.py)
====================================================
Denoising network for the diffusion refinement stage (Paper Step 6).

Takes as input:
  - yn: noisy target [B, D, H] being denoised
  - diffusion_step: current diffusion timestep
  - cond_info: z_combined = concat(z_mix, z_ar) [B, D, 2H]

Architecture:
  1. Input projection: yn → high-dim features
  2. Diffusion step embedding (sinusoidal)
  3. Conditioning projection: z_combined → conditioning features
  4. Feature fusion + output projection → denoised prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from einops import rearrange, repeat
from einops.layers.torch import Rearrange


class Conv1dWithInitialization(nn.Module):
    def __init__(self, **kwargs):
        super(Conv1dWithInitialization, self).__init__()
        self.conv1d = torch.nn.Conv1d(**kwargs)
        torch.nn.init.orthogonal_(self.conv1d.weight.data, gain=1)

    def forward(self, x):
        return self.conv1d(x)


class DiffusionEmbedding(nn.Module):
    """Sinusoidal diffusion step embedding."""
    
    def __init__(self, num_steps, embedding_dim=128, projection_dim=None):
        super().__init__()
        if projection_dim is None:
            projection_dim = embedding_dim
        self.register_buffer(
            "embedding",
            self._build_embedding(num_steps, embedding_dim / 2),
            persistent=False,
        )
        self.projection1 = nn.Linear(embedding_dim, projection_dim)
        self.projection2 = nn.Linear(projection_dim, projection_dim)

    def forward(self, diffusion_step):
        x = self.embedding[diffusion_step]
        x = self.projection1(x)
        x = F.silu(x)
        x = self.projection2(x)
        x = F.silu(x)
        return x

    def _build_embedding(self, num_steps, dim=64):
        steps = torch.arange(num_steps).unsqueeze(1)
        frequencies = 10.0 ** (torch.arange(dim) / (dim - 1) * 4.0).unsqueeze(0)
        table = steps * frequencies
        table = torch.cat([torch.sin(table), torch.cos(table)], dim=1)
        return table


class InputConvNetwork(nn.Module):
    """Multi-layer 1D CNN with BatchNorm and LeakyReLU."""

    def __init__(self, args, inp_num_channel, out_num_channel, num_layers=3, ddpm_channels_conv=None):
        super(InputConvNetwork, self).__init__()

        self.args = args
        kernel_size = 3
        padding = 1
        self.channels = ddpm_channels_conv if ddpm_channels_conv else args.ddpm_channels_conv
        self.num_layers = num_layers

        self.net = nn.ModuleList()

        if num_layers == 1:
            self.net.append(Conv1dWithInitialization(
                in_channels=inp_num_channel,
                out_channels=out_num_channel,
                kernel_size=kernel_size, stride=1, padding=padding, bias=True))
        else:
            for i in range(self.num_layers - 1):
                dim_inp = inp_num_channel if i == 0 else self.channels
                self.net.append(Conv1dWithInitialization(
                    in_channels=dim_inp,
                    out_channels=self.channels,
                    kernel_size=kernel_size, stride=1, padding=padding, bias=True))
                self.net.append(torch.nn.BatchNorm1d(self.channels))
                self.net.append(torch.nn.LeakyReLU(0.1))
                self.net.append(torch.nn.Dropout(0.1, inplace=True))

            self.net.append(Conv1dWithInitialization(
                in_channels=self.channels,
                out_channels=out_num_channel,
                kernel_size=kernel_size, stride=1, padding=padding, bias=True))

    def forward(self, x=None):
        out = x
        for m in self.net:
            out = m(out)
        return out


class CNN_DiffusionUnet(nn.Module):
    """
    CNN-based denoising network for xFMixAR.
    
    Simplified from TimeDiff: the xLSTM features, Future Mixup, and AR predictions
    are computed OUTSIDE this network (in DDPM.py). This network receives z_combined
    as conditioning and performs the denoising.
    
    Args:
        args: configuration
        num_vars: number of time series variables (D)
        cond_len: conditioning sequence length (2*H for z_combined)
        pred_len: forecast horizon (H)
        diff_steps: number of diffusion steps (100)
    """

    def __init__(self, args, num_vars, cond_len, pred_len, diff_steps):
        super(CNN_DiffusionUnet, self).__init__()

        self.args = args
        self.num_vars = num_vars
        self.cond_len = cond_len   # 2*H (z_mix + z_ar concatenated)
        self.pred_len = pred_len

        self.channels = args.ddpm_inp_embed
        self.dim_diff_steps = args.ddpm_dim_diff_steps

        # Input projection for noisy target yn [B, D, H] → [B, channels, H]
        if self.args.features in ['MS']:
            self.input_projection = InputConvNetwork(args, 1, self.channels)
        else:
            self.input_projection = InputConvNetwork(args, self.num_vars, self.channels, 
                                                      num_layers=args.ddpm_layers_inp)

        # Diffusion step embedding
        self.diffusion_embedding = DiffusionEmbedding(
            num_steps=diff_steps,
            embedding_dim=self.dim_diff_steps,
        )
        self.act = lambda x: x * torch.sigmoid(x)  # SiLU/Swish

        # Encoder: fuse noisy input + diffusion embedding
        self.dim_intermediate_enc = args.ddpm_channels_fusion_I
        self.enc_conv = InputConvNetwork(
            args, self.channels + self.dim_diff_steps, self.dim_intermediate_enc, 
            num_layers=args.ddpm_layers_I)

        # Conditioning projection: z_combined [B, D, 2H] → [B, D, H]
        self.cond_proj = InputConvNetwork(
            args, self.num_vars, self.num_vars,
            num_layers=args.cond_ddpm_num_layers, 
            ddpm_channels_conv=args.cond_ddpm_channels_conv)
        self.cond_linear = nn.Linear(self.cond_len, self.pred_len)

        # Output projection: fuse encoded features + conditioning → denoised output
        self.combine_conv = InputConvNetwork(
            args, self.dim_intermediate_enc + self.num_vars, self.num_vars, 
            num_layers=args.ddpm_layers_II)

    def forward(self, yn=None, diffusion_step=None, cond_info=None, y_clean=None):
        """
        Args:
            yn: [B, D, H] noisy target being denoised
            diffusion_step: [B] current diffusion timestep
            cond_info: [B, D, 2H] z_combined = concat(z_mix, z_ar)
            y_clean: [B, D, H] clean target (only during training, for loss)
        
        Returns:
            out: [B, D, H] denoised prediction
            (optional) cond_out for auxiliary loss
        """
        # 1. Input projection of noisy target
        x = self.input_projection(yn)  # [B, channels, H]

        # 2. Diffusion step embedding
        diffusion_emb = self.diffusion_embedding(diffusion_step.long())
        diffusion_emb = self.act(diffusion_emb)
        diffusion_emb = diffusion_emb.unsqueeze(-1).repeat(1, 1, x.shape[-1])  # [B, dim_diff, H]

        # 3. Encode: concat noisy features + diffusion embedding
        x = self.enc_conv(torch.cat([diffusion_emb, x], dim=1))  # [B, dim_intermediate, H]

        # 4. Process conditioning z_combined
        cond_features = self.cond_proj(cond_info)     # [B, D, 2H] → [B, D, 2H]
        cond_features = self.cond_linear(cond_features)  # [B, D, 2H] → [B, D, H]

        # 5. Combine and output
        inp = torch.cat([x, cond_features], dim=1)  # [B, dim_intermediate+D, H]
        out = self.combine_conv(inp)  # [B, D, H]

        if y_clean is not None:
            return out, cond_features  # Return conditioning for potential auxiliary loss
        return out
