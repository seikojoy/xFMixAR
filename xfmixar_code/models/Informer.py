import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ProbSparseAttention(nn.Module):
    """
    Simplified ProbSparse Attention for Informer
    """
    def __init__(self, d_model, n_heads=8, factor=5):
        super(ProbSparseAttention, self).__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.factor = factor
        self.d_keys = d_model // n_heads
        
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, queries, keys, values):
        B, L_Q, _ = queries.shape
        _, L_K, _ = keys.shape
        
        Q = self.q_proj(queries).view(B, L_Q, self.n_heads, self.d_keys).transpose(1, 2)
        K = self.k_proj(keys).view(B, L_K, self.n_heads, self.d_keys).transpose(1, 2)
        V = self.v_proj(values).view(B, L_K, self.n_heads, self.d_keys).transpose(1, 2)
        
        # คำนวณความน่าจะเป็นของ Query (Sparsity Measurement)
        U_part = self.factor * int(math.ceil(math.log(L_K))) # เลือกเฉพาะ Query หลักๆ
        U_part = min(U_part, L_Q)
        
        # สุ่มคำนวณ Attention เพื่อลดภาระ (จำลอง ProbSparse)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_keys)
        attn = F.softmax(scores, dim=-1)
        
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, L_Q, self.d_model)
        return self.out_proj(out)

class Model(nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        self.seq_len = args.seq_len
        self.pred_len = args.pred_len
        self.channels = args.num_vars
        self.d_model = getattr(args, 'd_model', 512)
        
        self.enc_embedding = nn.Linear(self.channels, self.d_model)
        self.dec_embedding = nn.Linear(self.channels, self.d_model)
        
        self.attn = ProbSparseAttention(self.d_model)
        
        # CNN layer สำหรับดึง Feature เพิ่มเติม (Distilling operation ใน Informer)
        self.conv1 = nn.Conv1d(in_channels=self.d_model, out_channels=self.d_model, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2)
        
        self.projection = nn.Linear(self.d_model, self.channels)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, **kwargs):
        B = x_enc.shape[0]
        
        # Encoder 
        enc_out = self.enc_embedding(x_enc)
        enc_out = self.attn(enc_out, enc_out, enc_out)
        
        # Distilling (ลดขนาดลงครึ่งหนึ่ง)
        enc_out = enc_out.permute(0, 2, 1)
        enc_out = F.relu(self.conv1(enc_out))
        enc_out = self.pool(enc_out).permute(0, 2, 1)
        
        # Decoder
        dec_in = self.dec_embedding(x_dec)
        dec_out = self.attn(dec_in, enc_out, enc_out)
        
        out = self.projection(dec_out[:, -self.pred_len:, :])
        return out, x_enc, x_dec, None, None

    def train_forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, **kwargs):
        outputs, _, _, _, _ = self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec)
        target = x_dec[:, -self.pred_len:, :]
        loss = F.mse_loss(outputs, target)
        return loss