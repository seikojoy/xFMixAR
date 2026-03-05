"""
exp_refinement.py — Training/Test for Refinement Ablation Models
================================================================
วิธีใช้: copy ไปที่ xFMixAR/exp/exp_refinement.py

รองรับ: MLPRefinement, MCDropoutRefinement, QuantileRefinement
"""

import os
import time
import torch
import torch.nn as nn
import numpy as np
from torch import optim
from exp.exp_basic import Exp_Basic
from utils.metrics import metric, calc_quantile_CRPS
from models_diffusion.refinement_ablation import (
    MLPRefinement, MCDropoutRefinement, QuantileRefinement
)


class Exp_Refinement(Exp_Basic):
    def __init__(self, args):
        super().__init__(args)

    def _build_model(self):
        model_map = {
            'MLPRefinement': MLPRefinement,
            'MCDropout': MCDropoutRefinement,
            'QuantileRegression': QuantileRefinement,
        }
        model_cls = model_map[self.args.model]
        model = model_cls(self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    def pretrain(self, setting):
        """Pretrain AR models (เหมือน exp_main.py)"""
        train_data, train_loader = self._get_data(flag='train')
        
        # สร้าง AR optimizer แยก
        ar_params = list(self.model.ar_models.parameters())
        ar_optimizer = optim.Adam(ar_params, lr=self.args.learning_rate * 10)
        criterion = nn.MSELoss()
        
        print(f">>> Pretraining AR models for {self.args.pretrain_epochs} epochs...")
        
        for epoch in range(self.args.pretrain_epochs):
            self.model.train()
            total_loss = 0
            count = 0
            
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, *_) in enumerate(train_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                
                B, L, D = batch_x.shape
                H = self.args.pred_len
                
                # Normalize
                mean_ = batch_x.mean(dim=1, keepdim=True)
                x_enc_n = batch_x - mean_
                
                # AR input
                x_ar_input = x_enc_n[:, -self.args.label_len:, :]
                
                # Target
                y_target = batch_y[:, -H:, :]
                y_target_n = y_target - mean_
                
                loss = 0
                for d in range(D):
                    pred_d = self.model.ar_models[d](x_ar_input[:, :, d])  # [B, H]
                    loss += criterion(pred_d, y_target_n[:, :, d])
                loss = loss / D
                
                ar_optimizer.zero_grad()
                loss.backward()
                ar_optimizer.step()
                
                total_loss += loss.item()
                count += 1
            
            print(f"  AR Pretrain Epoch {epoch+1}/{self.args.pretrain_epochs}, Loss: {total_loss/count:.6f}")
        
        # Save pretrained AR
        path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(path, exist_ok=True)
        torch.save(self.model.ar_models.state_dict(), 
                    os.path.join(path, 'pretrain_ar_checkpoint.pth'))
        print(">>> AR pretrain complete!")

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        
        path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(path, exist_ok=True)
        
        # Load pretrained AR & freeze
        ar_path = os.path.join(path, 'pretrain_ar_checkpoint.pth')
        if os.path.exists(ar_path):
            self.model.ar_models.load_state_dict(torch.load(ar_path))
            print(">>> Loaded pretrained AR models")
        for param in self.model.ar_models.parameters():
            param.requires_grad = False
        
        optimizer = self._select_optimizer()
        best_vali_loss = float('inf')
        patience = getattr(self.args, 'patience', 20)
        patience_counter = 0
        
        for epoch in range(self.args.train_epochs):
            self.model.train()
            total_loss = 0
            count = 0
            
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, *_) in enumerate(train_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                
                dec_inp = batch_y
                loss = self.model.train_forward(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
                total_loss += loss.item()
                count += 1
            
            train_loss = total_loss / count
            
            # Validation
            vali_loss = self.validate(vali_loader)
            
            print(f"Epoch {epoch+1}/{self.args.train_epochs} | Train Loss: {train_loss:.6f} | Vali Loss: {vali_loss:.6f}")
            
            if vali_loss < best_vali_loss:
                best_vali_loss = vali_loss
                torch.save(self.model.state_dict(), os.path.join(path, 'checkpoint.pth'))
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        # Load best
        self.model.load_state_dict(torch.load(os.path.join(path, 'checkpoint.pth')))
        return self.model

    def validate(self, vali_loader):
        self.model.eval()
        total_loss = 0
        count = 0
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, *_) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                
                dec_inp = batch_y
                sample_times = getattr(self.args, 'sample_times', 1)
                outputs, _, batch_y_out, _, _ = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, sample_times=1)
                
                if len(outputs.shape) == 4:
                    outputs = outputs.mean(dim=1)
                
                target = batch_y[:, -self.args.pred_len:, :]
                loss = nn.functional.mse_loss(outputs, target)
                total_loss += loss.item()
                count += 1
        return total_loss / count

    def test(self, setting, mode="test"):
        test_data, test_loader = self._get_data(flag=mode)
        
        path = os.path.join(self.args.checkpoints, setting)
        self.model.load_state_dict(torch.load(os.path.join(path, 'checkpoint.pth')))
        print("Successfully loaded trained model!")
        
        preds = []
        trues = []
        all_generated_samples = []
        
        self.model.eval()
        sample_times = getattr(self.args, 'sample_times', 1)
        
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, *_) in enumerate(test_loader):
            batch_x = batch_x.float().to(self.device)
            batch_y = batch_y.float().to(self.device)
            batch_x_mark = batch_x_mark.float().to(self.device)
            batch_y_mark = batch_y_mark.float().to(self.device)
            
            dec_inp = batch_y
            
            with torch.no_grad():
                outputs, _, _, _, _ = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, sample_times=sample_times)
            
            pred = outputs.detach().cpu().numpy()
            true = batch_y[:, -self.args.pred_len:, :].detach().cpu().numpy()
            
            if len(pred.shape) == 4:
                preds.append(pred.mean(axis=1))
                if sample_times > 1:
                    all_generated_samples.append(pred)
            else:
                preds.append(pred)
            trues.append(true)
        
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        
        mae, mse, rmse, mape, mspe, corr = metric(preds, trues)
        
        if sample_times > 1 and len(all_generated_samples) > 0:
            all_generated_samples = np.concatenate(all_generated_samples, axis=0)
            crps = calc_quantile_CRPS(all_generated_samples, trues)
            print(f'MSE: {mse:.6f} | MAE: {mae:.6f} | CRPS: {crps:.6f}')
        else:
            crps = None
            print(f'MSE: {mse:.6f} | MAE: {mae:.6f}')
        
        # Save results
        result_file = os.path.join(path, 'test_results.txt')
        with open(result_file, 'w') as f:
            f.write(f"MSE: {mse}\n")
            f.write(f"MAE: {mae}\n")
            f.write(f"RMSE: {rmse}\n")
            if crps is not None:
                f.write(f"CRPS: {crps}\n")
        
        # Also append to global result file
        with open("result.txt", 'a') as f:
            f.write(f"{setting}\n")
            f.write(f"mse:{mse}, mae:{mae}\n\n")
        
        return {'mse': mse, 'mae': mae, 'rmse': rmse, 'crps': crps}
