import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, hidden_size, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=dilation, dilation=dilation)
        self.activation = nn.Mish()

    def forward(self, x):
        res = x
        x = self.activation(self.conv1(x))
        x = self.activation(self.conv2(x))
        return x + res

class SSSD_Network(nn.Module):
    def __init__(self, input_size, hidden_size, pred_len):
        super().__init__()
        self.cond_conv = nn.Conv1d(input_size, hidden_size, 1)
        self.noise_conv = nn.Conv1d(input_size, hidden_size, 1)
        
        # จำลองการทำ State Space ด้วย Dilated Convolutions (เก็บ Long-range dependency)
        self.ss_blocks = nn.ModuleList([
            ResidualBlock(hidden_size, dilation=2**i) for i in range(4)
        ])
        
        self.time_mlp = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.Mish(),
            nn.Linear(hidden_size, hidden_size)
        )
        
        self.out_conv = nn.Conv1d(hidden_size, input_size, 1)

    def forward(self, noisy_target, cond_feat, t):
        # เปลี่ยนรูปร่างให้เข้ากับ Conv1d: [B, D, L]
        noisy_target = noisy_target.permute(0, 2, 1)
        cond_feat = cond_feat.permute(0, 2, 1)
        
        x = self.noise_conv(noisy_target) + self.cond_conv(cond_feat)
        
        t_emb = self.time_mlp(t.float().unsqueeze(1))
        t_emb = t_emb.unsqueeze(-1) # [B, hidden_size, 1]
        
        x = x + t_emb
        for block in self.ss_blocks:
            x = block(x)
            
        out = self.out_conv(x)
        return out.permute(0, 2, 1) # กลับไปเป็น [B, L, D]

class Model(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.seq_len = args.seq_len
        self.pred_len = args.pred_len
        self.input_size = args.num_vars
        self.hidden_size = getattr(args, 'd_model', 128)
        self.diff_steps = getattr(args, 'diff_steps', 50) # SSSD มักใช้ step น้อยกว่า
        
        self.sssd_net = SSSD_Network(self.input_size, self.hidden_size, self.pred_len)
        
        # ตัวจัดเตรียม Condition จากหน้าต่าง lookback
        self.cond_projection = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, **kwargs):
        B = x_enc.shape[0]
        
        # สร้าง condition vector ความยาวเท่ากับ pred_len
        cond_feat = self.cond_projection(x_enc.permute(0, 2, 1)).permute(0, 2, 1)
        
        # Sampling
        x_t = torch.randn(B, self.pred_len, self.input_size, device=x_enc.device)
        
        for i in reversed(range(1, self.diff_steps + 1)):
            t = torch.full((B,), i, device=x_enc.device, dtype=torch.long)
            
            pred_noise = self.sssd_net(x_t, cond_feat, t / self.diff_steps)
            
            alpha_t = 1.0 - (1.0 / self.diff_steps)
            x_t = (1 / torch.sqrt(torch.tensor(alpha_t))) * (x_t - (1 - alpha_t) * pred_noise)
            
        return x_t, x_enc, x_dec, None, None

    def train_forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, **kwargs):
        B = x_enc.shape[0]
        target = x_dec[:, -self.pred_len:, :]
        
        cond_feat = self.cond_projection(x_enc.permute(0, 2, 1)).permute(0, 2, 1)
        
        t = torch.randint(1, self.diff_steps + 1, (B,), device=x_enc.device).long()
        noise = torch.randn_like(target)
        
        alpha = 1.0 - (t / self.diff_steps)
        alpha = alpha.view(-1, 1, 1)
        noisy_target = torch.sqrt(alpha) * target + torch.sqrt(1 - alpha) * noise
        
        pred_noise = self.sssd_net(noisy_target, cond_feat, t / self.diff_steps)
        
        loss = F.mse_loss(pred_noise, noise)
        return loss