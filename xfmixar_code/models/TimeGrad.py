import torch
import torch.nn as nn
import torch.nn.functional as F

class TimeGradNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, pred_len, diff_steps=100):
        super().__init__()
        self.pred_len = pred_len
        self.diff_steps = diff_steps
        
        # RNN Encoder สำหรับอดีต
        self.rnn = nn.GRU(input_size=input_size, hidden_size=hidden_size, num_layers=2, batch_first=True)
        
        # Diffusion Denoising Network (MLP/CNN แบบย่อสำหรับ TimeGrad)
        self.fc_time = nn.Linear(1, hidden_size)
        self.fc_cond = nn.Linear(hidden_size, hidden_size)
        self.fc_noise = nn.Linear(input_size * pred_len, hidden_size)
        
        self.decoder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Linear(hidden_size * 2, input_size * pred_len)
        )

    def forward_diffusion(self, x_target, cond_state, t):
        B = x_target.shape[0]
        # จำลองการสร้าง Noise (ในเปเปอร์ TimeGrad ปกติจะค่อยๆ เติม Noise ทีละสเต็ป)
        noise = torch.randn_like(x_target)
        alpha = 1.0 - (t / self.diff_steps)
        alpha = alpha.view(-1, 1, 1)
        
        noisy_x = torch.sqrt(alpha) * x_target + torch.sqrt(1 - alpha) * noise
        
        # Denoise
        t_emb = self.fc_time(t.view(-1, 1).float() / self.diff_steps)
        c_emb = self.fc_cond(cond_state)
        n_emb = self.fc_noise(noisy_x.view(B, -1))
        
        hidden = t_emb + c_emb + n_emb
        pred_noise = self.decoder(hidden).view_as(x_target)
        return pred_noise, noise

class Model(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.seq_len = args.seq_len
        self.pred_len = args.pred_len
        self.input_size = args.num_vars
        self.hidden_size = getattr(args, 'd_model', 128)
        self.diff_steps = getattr(args, 'diff_steps', 100)
        
        self.timegrad_net = TimeGradNetwork(self.input_size, self.hidden_size, self.pred_len, self.diff_steps)

    def _get_cond_state(self, x_enc):
        _, h_n = self.timegrad_net.rnn(x_enc)
        return h_n[-1] # ใช้ state ของ layer สุดท้ายเป็น condition

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, **kwargs):
        B = x_enc.shape[0]
        cond_state = self._get_cond_state(x_enc)
        
        # Sampling process (Reverse Diffusion)
        x_t = torch.randn(B, self.pred_len, self.input_size, device=x_enc.device)
        
        for i in reversed(range(1, self.diff_steps + 1)):
            t = torch.full((B,), i, device=x_enc.device, dtype=torch.long)
            
            t_emb = self.timegrad_net.fc_time(t.view(-1, 1).float() / self.diff_steps)
            c_emb = self.timegrad_net.fc_cond(cond_state)
            n_emb = self.timegrad_net.fc_noise(x_t.view(B, -1))
            
            hidden = t_emb + c_emb + n_emb
            pred_noise = self.timegrad_net.decoder(hidden).view_as(x_t)
            
            # Simplified DDPM update step
            alpha_t = 1.0 - (1.0 / self.diff_steps)
            x_t = (1 / torch.sqrt(torch.tensor(alpha_t))) * (x_t - (1 - alpha_t) * pred_noise)
            if i > 1:
                x_t = x_t + torch.randn_like(x_t) * 0.01

        return x_t, x_enc, x_dec, None, None

    def train_forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, **kwargs):
        B = x_enc.shape[0]
        target = x_dec[:, -self.pred_len:, :]
        cond_state = self._get_cond_state(x_enc)
        
        # สุ่ม Time step สำหรับเทรน Diffusion
        t = torch.randint(1, self.diff_steps + 1, (B,), device=x_enc.device).long()
        
        pred_noise, true_noise = self.timegrad_net.forward_diffusion(target, cond_state, t)
        loss = F.mse_loss(pred_noise, true_noise)
        return loss