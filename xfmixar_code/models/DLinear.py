import torch
import torch.nn as nn
import torch.nn.functional as F

class moving_avg(nn.Module):
    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x

class series_decomp(nn.Module):
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean

class Model(nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        self.seq_len = args.seq_len
        self.pred_len = args.pred_len
        self.channels = args.num_vars
        self.decompsition = series_decomp(25)

        # Cross-channel linear to match O(d^2) complexity mentioned in the paper
        self.Linear_Seasonal = nn.Linear(self.seq_len * self.channels, self.pred_len * self.channels)
        self.Linear_Trend = nn.Linear(self.seq_len * self.channels, self.pred_len * self.channels)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, **kwargs):
        B = x_enc.shape[0]
        seasonal_init, trend_init = self.decompsition(x_enc)
        
        # Flatten across sequence and channels
        seasonal_init = seasonal_init.reshape(B, -1)
        trend_init = trend_init.reshape(B, -1)
        
        seasonal_output = self.Linear_Seasonal(seasonal_init)
        trend_output = self.Linear_Trend(trend_init)

        x = seasonal_output + trend_output
        x = x.view(B, self.pred_len, self.channels)
        
        # คืนค่า format ให้ตรงกับที่ exp_main.py ต้องการ
        return x, x_enc, x_dec, None, None

    def train_forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, **kwargs):
        outputs, _, _, _, _ = self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec)
        target = x_dec[:, -self.pred_len:, :]
        loss = F.mse_loss(outputs, target)
        return loss