import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class moving_avg(nn.Module):
    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        return x

class series_decomp(nn.Module):
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean

class AutoCorrelation(nn.Module):
    """
    Simplified AutoCorrelation Mechanism using FFT
    """
    def __init__(self, d_model, c_out):
        super(AutoCorrelation, self).__init__()
        self.d_model = d_model
        self.out_projection = nn.Linear(d_model, c_out)

    def forward(self, queries, keys, values):
        B, L, E = queries.shape
        _, S, _ = values.shape

        # ใช้ FFT เพื่อหา Correlation เชิงเวลา
        q_fft = torch.fft.rfft(queries.permute(0, 2, 1), dim=-1)
        k_fft = torch.fft.rfft(keys.permute(0, 2, 1), dim=-1)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, n=L, dim=-1)

        # ถ่วงน้ำหนัก Values ด้วย Correlation
        weights = F.softmax(corr, dim=-1)
        out = torch.einsum('b e l, b s e -> b l e', weights, values)
        return self.out_projection(out)

class Model(nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        self.seq_len = args.seq_len
        self.pred_len = args.pred_len
        self.label_len = getattr(args, 'label_len', args.seq_len // 2)
        self.channels = args.num_vars
        self.d_model = getattr(args, 'd_model', 512)
        
        # Decomposition
        self.decomp = series_decomp(25)
        
        # Embedding (อย่างง่าย)
        self.enc_embedding = nn.Linear(self.channels, self.d_model)
        self.dec_embedding = nn.Linear(self.channels, self.d_model)
        
        # Encoder & Decoder AutoCorrelation
        self.encoder_attn = AutoCorrelation(self.d_model, self.d_model)
        self.decoder_attn = AutoCorrelation(self.d_model, self.d_model)
        
        self.projection = nn.Linear(self.d_model, self.channels)
        self.trend_projection = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, **kwargs):
        B, L, D = x_enc.shape
        
        # 1. Decomp หา Trend และ Seasonal ของ Input
        seasonal_init, trend_init = self.decomp(x_enc)
        
        # 2. ทำนาย Trend เชิงเส้นตรง
        trend_part = self.trend_projection(trend_init.permute(0, 2, 1)).permute(0, 2, 1)
        
        # 3. ประมวลผล Seasonal ด้วย AutoCorrelation (จำลองโครงสร้างหลัก)
        enc_out = self.enc_embedding(seasonal_init)
        enc_out = self.encoder_attn(enc_out, enc_out, enc_out)
        
        dec_in = self.dec_embedding(x_dec)
        dec_out = self.decoder_attn(dec_in, enc_out, enc_out)
        seasonal_part = self.projection(dec_out[:, -self.pred_len:, :])
        
        # 4. รวมผลลัพธ์
        out = trend_part + seasonal_part
        return out, x_enc, x_dec, None, None

    def train_forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, **kwargs):
        outputs, _, _, _, _ = self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec)
        target = x_dec[:, -self.pred_len:, :]
        loss = F.mse_loss(outputs, target)
        return loss