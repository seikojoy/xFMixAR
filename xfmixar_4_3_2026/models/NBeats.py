import torch
import torch.nn as nn
import torch.nn.functional as F

class NBeatsBlock(nn.Module):
    def __init__(self, seq_len, pred_len, hidden_units=256):
        super().__init__()
        self.fc1 = nn.Linear(seq_len, hidden_units)
        self.fc2 = nn.Linear(hidden_units, hidden_units)
        self.fc3 = nn.Linear(hidden_units, hidden_units)
        self.fc4 = nn.Linear(hidden_units, hidden_units)
        
        self.theta_b = nn.Linear(hidden_units, seq_len)
        self.theta_f = nn.Linear(hidden_units, pred_len)

    def forward(self, x):
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        h = F.relu(self.fc3(h))
        h = F.relu(self.fc4(h))
        backcast = self.theta_b(h)
        forecast = self.theta_f(h)
        return backcast, forecast

class Model(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.seq_len = args.seq_len
        self.pred_len = args.pred_len
        self.num_blocks = 3  # จำนวน Block มาตรฐาน
        
        self.blocks = nn.ModuleList([
            NBeatsBlock(self.seq_len, self.pred_len) for _ in range(self.num_blocks)
        ])

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, **kwargs):
        B, L, M = x_enc.shape
        # วิเคราะห์แต่ละตัวแปรแบบอิสระ
        x = x_enc.permute(0, 2, 1).reshape(B * M, L)
        
        forecast = torch.zeros(B * M, self.pred_len, device=x.device)
        backcast = x
        
        for block in self.blocks:
            b, f = block(backcast)
            backcast = backcast - b  # หักลบฟีเจอร์ที่จับได้แล้วออก
            forecast = forecast + f  # สะสมคำทำนาย
            
        forecast = forecast.reshape(B, M, self.pred_len).permute(0, 2, 1)
        return forecast, x_enc, x_dec, None, None

    def train_forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, **kwargs):
        outputs, _, _, _, _ = self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec)
        target = x_dec[:, -self.pred_len:, :]
        loss = F.mse_loss(outputs, target)
        return loss