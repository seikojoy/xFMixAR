"""
xLSTM Module for xFMixAR Framework
===================================
Implements Extended Long Short-Term Memory (xLSTM) following Beck et al. (2024).
Two variants:
  - sLSTM: scalar memory with exponential gating (local dynamics)
  - mLSTM: matrix memory with covariance update (long-range dependencies)

Paper Eq. (8-13) in Section 2.4.
Architecture: sLSTM blocks in early layers, mLSTM blocks in deeper layers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class sLSTMCell(nn.Module):
    """
    sLSTM cell with exponential gating and normalizer state.
    
    Equations (Paper Eq. 8-10):
        c_t = f_t * c_{t-1} + i_t * z_t
        n_t = f_t * n_{t-1} + i_t
        h_t = o_t * (c_t / n_t)
    
    Where:
        i_t = exp(ĩ_t)           # exponential input gate
        f_t = sigma(f̃_t) or exp(f̃_t)  # forget gate
        o_t = sigma(õ_t)          # output gate
    """
    
    def __init__(self, input_size, hidden_size):
        super(sLSTMCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Combined projection for efficiency: z, i, f, o
        self.W_x = nn.Linear(input_size, 4 * hidden_size)
        self.W_h = nn.Linear(hidden_size, 4 * hidden_size, bias=False)
        
        # Layer normalization for stability with exponential gating
        self.ln = nn.LayerNorm(hidden_size)
        
    def forward(self, x_t, state):
        """
        Args:
            x_t: [B, input_size]
            state: tuple of (c, n, h) each [B, hidden_size]
        Returns:
            h_t: [B, hidden_size]
            new_state: (c_t, n_t, h_t)
        """
        c_prev, n_prev, h_prev = state
        
        # Combined linear transformation
        gates_x = self.W_x(x_t)
        gates_h = self.W_h(h_prev)
        gates = gates_x + gates_h
        
        # Split into z, i_tilde, f_tilde, o_tilde
        z_t, i_tilde, f_tilde, o_tilde = gates.chunk(4, dim=-1)
        
        # Activations
        z_t = torch.tanh(z_t)
        
        # Exponential gating (key innovation of xLSTM)
        # Use stabilized exponential: subtract max for numerical stability
        i_t = torch.exp(torch.clamp(i_tilde, max=10.0))  # exp input gate
        f_t = torch.sigmoid(f_tilde)  # sigmoid forget gate (more stable variant)
        o_t = torch.sigmoid(o_tilde)
        
        # Update cell state and normalizer
        c_t = f_t * c_prev + i_t * z_t
        n_t = f_t * n_prev + i_t
        
        # Normalized hidden state
        h_t = o_t * (c_t / (n_t + 1e-6))
        h_t = self.ln(h_t)
        
        return h_t, (c_t, n_t, h_t)
    
    def init_state(self, batch_size, device):
        return (
            torch.zeros(batch_size, self.hidden_size, device=device),
            torch.ones(batch_size, self.hidden_size, device=device),
            torch.zeros(batch_size, self.hidden_size, device=device),
        )


class mLSTMCell(nn.Module):
    """
    mLSTM cell with matrix-valued memory and covariance update rule.
    
    Equations (Paper Eq. 11-13):
        C_t = f_t * C_{t-1} + i_t * v_t * k_t^T
        n_t = f_t * n_{t-1} + i_t * k_t
        h_t = o_t * (C_t * q_t) / max(|n_t^T * q_t|, 1)
    
    Where C_t ∈ R^{d×d} is a matrix-valued memory cell.
    """
    
    def __init__(self, input_size, hidden_size):
        super(mLSTMCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Projections for query, key, value
        self.W_q = nn.Linear(input_size, hidden_size)
        self.W_k = nn.Linear(input_size, hidden_size)
        self.W_v = nn.Linear(input_size, hidden_size)
        
        # Gate projections
        self.W_i = nn.Linear(input_size, 1)   # scalar input gate
        self.W_f = nn.Linear(input_size, 1)   # scalar forget gate
        self.W_o = nn.Linear(input_size, hidden_size)
        
        # Recurrent connections for gates
        self.U_i = nn.Linear(hidden_size, 1, bias=False)
        self.U_f = nn.Linear(hidden_size, 1, bias=False)
        self.U_o = nn.Linear(hidden_size, hidden_size, bias=False)
        
        self.ln = nn.LayerNorm(hidden_size)
        self.scale = 1.0 / math.sqrt(hidden_size)
        
    def forward(self, x_t, state):
        """
        Args:
            x_t: [B, input_size]
            state: tuple of (C, n, h) where C is [B, d, d], n is [B, d], h is [B, d]
        Returns:
            h_t: [B, hidden_size]
            new_state: (C_t, n_t, h_t)
        """
        C_prev, n_prev, h_prev = state
        
        # Query, Key, Value
        q_t = self.W_q(x_t)  # [B, d]
        k_t = self.W_k(x_t)  # [B, d]
        v_t = self.W_v(x_t)  # [B, d]
        
        # Gates (scalar for i, f; vector for o)
        i_tilde = self.W_i(x_t) + self.U_i(h_prev)
        f_tilde = self.W_f(x_t) + self.U_f(h_prev)
        o_tilde = self.W_o(x_t) + self.U_o(h_prev)
        
        i_t = torch.exp(torch.clamp(i_tilde, max=10.0))  # [B, 1]
        f_t = torch.sigmoid(f_tilde)   # [B, 1]
        o_t = torch.sigmoid(o_tilde)   # [B, d]
        
        # Update matrix memory: C_t = f_t * C_{t-1} + i_t * v_t * k_t^T
        # C_prev: [B, d, d], v_t: [B, d], k_t: [B, d]
        vk = torch.bmm(v_t.unsqueeze(2), k_t.unsqueeze(1))  # [B, d, d]
        C_t = f_t.unsqueeze(-1) * C_prev + i_t.unsqueeze(-1) * vk  # [B, d, d]
        
        # Update normalizer: n_t = f_t * n_{t-1} + i_t * k_t
        n_t = f_t * n_prev + i_t * k_t  # [B, d]
        
        # Compute output: h_t = o_t * C_t @ q_t / max(|n_t^T @ q_t|, 1)
        Cq = torch.bmm(C_t, q_t.unsqueeze(2)).squeeze(2)  # [B, d]
        nq = torch.sum(n_t * q_t, dim=-1, keepdim=True)    # [B, 1]
        denom = torch.clamp(nq.abs(), min=1.0)
        
        h_t = o_t * (Cq / denom)
        h_t = self.ln(h_t)
        
        return h_t, (C_t, n_t, h_t)
    
    def init_state(self, batch_size, device):
        d = self.hidden_size
        return (
            torch.zeros(batch_size, d, d, device=device),   # C
            torch.zeros(batch_size, d, device=device),       # n
            torch.zeros(batch_size, d, device=device),       # h
        )


class xLSTMBlock(nn.Module):
    """
    Residual xLSTM block wrapping either sLSTM or mLSTM cell.
    """
    
    def __init__(self, input_size, hidden_size, cell_type='sLSTM', dropout=0.1):
        super(xLSTMBlock, self).__init__()
        
        self.cell_type = cell_type
        self.hidden_size = hidden_size
        
        # Input projection
        self.input_proj = nn.Linear(input_size, hidden_size) if input_size != hidden_size else nn.Identity()
        
        # xLSTM cell
        if cell_type == 'sLSTM':
            self.cell = sLSTMCell(hidden_size, hidden_size)
        elif cell_type == 'mLSTM':
            self.cell = mLSTMCell(hidden_size, hidden_size)
        else:
            raise ValueError(f"Unknown cell type: {cell_type}")
        
        # Post-processing
        self.ln = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        
        # Residual projection (if input size differs)
        self.residual_proj = nn.Linear(input_size, hidden_size) if input_size != hidden_size else nn.Identity()
        
    def forward(self, x):
        """
        Args:
            x: [B, L, input_size]
        Returns:
            output: [B, L, hidden_size]
        """
        B, L, _ = x.shape
        residual = self.residual_proj(x)
        
        # Project input
        x_proj = self.input_proj(x)
        
        # Initialize state
        state = self.cell.init_state(B, x.device)
        
        # Process sequence
        outputs = []
        for t in range(L):
            h_t, state = self.cell(x_proj[:, t, :], state)
            outputs.append(h_t)
        
        output = torch.stack(outputs, dim=1)  # [B, L, hidden_size]
        output = self.dropout(output)
        
        # Residual connection
        output = self.ln(output + residual)
        
        return output


class xLSTMEncoder(nn.Module):
    """
    xLSTM Encoder for temporal feature extraction.
    
    Architecture (Paper Section 2.4):
        - Early layers: sLSTM blocks (local temporal dynamics)
        - Deep layers: mLSTM blocks (long-range dependencies)
        - Linear complexity O(L) in sequence length
    
    Args:
        input_size: number of input features (num_vars)
        hidden_size: hidden dimension (64-256)
        num_layers: number of xLSTM blocks (2-4)
        dropout: dropout rate
    """
    
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.1):
        super(xLSTMEncoder, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Build blocks: sLSTM in early layers, mLSTM in deeper layers
        blocks = []
        for i in range(num_layers):
            inp_dim = input_size if i == 0 else hidden_size
            
            # sLSTM for first half, mLSTM for second half
            if i < num_layers // 2 or num_layers == 1:
                cell_type = 'sLSTM'
            else:
                cell_type = 'mLSTM'
            
            blocks.append(xLSTMBlock(inp_dim, hidden_size, cell_type=cell_type, dropout=dropout))
        
        self.blocks = nn.ModuleList(blocks)
        
    def forward(self, x):
        """
        Args:
            x: [B, L, D] input time series (lookback window)
        Returns:
            h_all: [B, L, hidden_size] all hidden states
            h_last: [B, hidden_size] last hidden state
        """
        out = x
        for block in self.blocks:
            out = block(out)
        
        return out, out[:, -1, :]  # all states, last state
