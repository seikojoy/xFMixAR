import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class Model(nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        self.seq_len = args.seq_len
        self.pred_len = args.pred_len
        self.input_size = args.num_vars
        self.d_model = getattr(args, 'd_model', 256)
        self.nhead = getattr(args, 'nhead', 8)
        self.num_layers = getattr(args, 'e_layers', 3)

        self.enc_embedding = nn.Linear(self.input_size, self.d_model)
        self.positional_encoding = PositionalEncoding(self.d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=self.d_model, nhead=self.nhead, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)
        
        self.projection = nn.Linear(self.d_model, self.pred_len * self.input_size)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, **kwargs):
        enc_out = self.enc_embedding(x_enc)
        enc_out = self.positional_encoding(enc_out)
        
        enc_out = self.transformer_encoder(enc_out) 
        last_hidden = enc_out[:, -1, :] # ดึง feature ของ time step สุดท้ายมาใช้
        
        out = self.projection(last_hidden)
        out = out.view(-1, self.pred_len, self.input_size) 
        
        return out, x_enc, x_dec, None, None

    def train_forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, **kwargs):
        outputs, _, _, _, _ = self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec)
        target = x_dec[:, -self.pred_len:, :]
        loss = F.mse_loss(outputs, target)
        return loss