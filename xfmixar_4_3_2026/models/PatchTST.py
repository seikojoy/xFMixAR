import torch
from torch import nn
import torch.nn.functional as F

class FlattenHead(nn.Module):
    def __init__(self, d_model, target_window, head_dropout=0):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(d_model, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x

class Model(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.seq_len = args.seq_len
        self.pred_len = args.pred_len
        self.patch_len = getattr(args, 'patch_len', 16)
        self.stride = getattr(args, 'stride', 8)
        self.d_model = getattr(args, 'd_model', 128)
        
        # คำนวณจำนวน Patch
        self.patch_num = int((self.seq_len - self.patch_len) / self.stride + 1)
        
        self.value_embedding = nn.Linear(self.patch_len, self.d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=8, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=3)
        self.head = FlattenHead(self.d_model * self.patch_num, self.pred_len)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, **kwargs):
        B, L, M = x_enc.shape
        # Channel-Independent Patching: รวม Batch และ Feature เข้าด้วยกัน
        x_enc = x_enc.permute(0, 2, 1)  # [B, M, L]
        
        # Unfold เพื่อสร้าง Patches
        patches = x_enc.unfold(dimension=-1, size=self.patch_len, step=self.stride) 
        patches = patches.reshape(B * M, self.patch_num, self.patch_len)
        
        x = self.value_embedding(patches)
        x = self.encoder(x)
        x = self.head(x)  # [B*M, pred_len]
        
        # Reshape กลับคืน
        x = x.reshape(B, M, self.pred_len).permute(0, 2, 1)  # [B, pred_len, M]
        return x, x_enc, x_dec, None, None
        
    def train_forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, **kwargs):
        outputs, _, _, _, _ = self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec)
        target = x_dec[:, -self.pred_len:, :]
        loss = F.mse_loss(outputs, target)
        return loss