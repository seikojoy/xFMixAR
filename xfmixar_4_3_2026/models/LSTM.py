import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        self.seq_len = args.seq_len
        self.pred_len = args.pred_len
        self.input_size = args.num_vars
        self.hidden_size = getattr(args, 'lstm_hidden', 128)
        self.num_layers = getattr(args, 'lstm_layers', 2)

        self.lstm = nn.LSTM(input_size=self.input_size, 
                            hidden_size=self.hidden_size, 
                            num_layers=self.num_layers, 
                            batch_first=True)
        self.projection = nn.Linear(self.hidden_size, self.pred_len * self.input_size)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, **kwargs):
        _, (h_n, _) = self.lstm(x_enc)
        last_hidden = h_n[-1] # เอา state ของ layer สุดท้าย
        
        out = self.projection(last_hidden) 
        out = out.view(-1, self.pred_len, self.input_size) 
        
        return out, x_enc, x_dec, None, None

    def train_forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, **kwargs):
        outputs, _, _, _, _ = self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec)
        target = x_dec[:, -self.pred_len:, :]
        loss = F.mse_loss(outputs, target)
        return loss