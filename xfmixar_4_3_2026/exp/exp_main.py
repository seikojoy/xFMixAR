import numpy as np
import torch
import torch.nn as nn
from torch import optim

import pickle as pkl
import os
import time
import math
from typing import Callable, Optional, Union, Dict, Tuple

import warnings
import matplotlib.pyplot as plt
from matplotlib import cm

import pickle

from data_provider.data_factory import data_provider

from exp.exp_basic import Exp_Basic
from models_diffusion import DDPM

# นำเข้าโมเดล Baseline (ต้องมีไฟล์เหล่านี้อยู่ในโฟลเดอร์ models/)
from models import DLinear, LSTM, Transformer, PatchTST, NBeats, TimeGrad, SSSD, Autoformer, Informer

from utils.metrics import metric, calc_quantile_CRPS
from utils.tools import visual, visual_prob, visual2D

class Exp_Main(Exp_Basic):
    def __init__(self, args):
        super(Exp_Main, self).__init__(args)

    def _build_model(self):
        model_dict = {
            'DDPM': DDPM,
            'DLinear': DLinear,
            'LSTM': LSTM,
            'Transformer': Transformer,
            'PatchTST': PatchTST,
            'NBeats': NBeats,
            'TimeGrad': TimeGrad,
            'SSSD': SSSD,
            'Autoformer': Autoformer,
            'Informer': Informer
        }
        self.args.device = self.device
        model = model_dict[self.args.model].Model(self.args).float()
        
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag, shuffle_flag_train=True):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(model_optim, T_max=self.args.train_epochs)
        return model_optim, lr_scheduler

    def _get_full_train_val_data(self):
        data_set, train_data = data_provider(self.args, flag='train', return_full_data=True)
        return train_data 

    def pretrain(self, setting):
        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        train_data, train_loader = self._get_data(flag='train')
        if self.args.use_valset:
            vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        time_now = time.time()
        train_steps = len(train_loader)
        model_optim = optim.Adam(self.model.parameters(), lr=0.0001)
        best_train_loss = 10000000.0

        for epoch in range(self.args.pretrain_epochs):
            iter_count = 0
            train_loss = []
            self.model.train()
            epoch_time = time.time()

            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, idx, t1, t2, max_lens) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = batch_y

                loss = self.model.pretrain_forward(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                train_loss.append(loss.item())
                loss.backward()
                model_optim.step()

            print("PreTraining Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            print("PreTraining Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} ".format(epoch + 1, train_steps, train_loss))

            if train_loss < best_train_loss:
                print("-------------------------")
                best_train_loss = train_loss
                
                # รองรับกรณีเป็น Baseline ที่ไม่มี ar_models
                if hasattr(self.model, 'ar_models'):
                    torch.save(self.model.ar_models.state_dict(), path + '/' + 'pretrain_model_checkpoint.pth')

    def train(self, setting):
        if self.args.model in ['depts']:
            full_train_seqs = self._get_full_train_val_data()
            fast_len = min([np.shape(full_train_seqs)[0], 2048])
            full_train_seqs = full_train_seqs[-fast_len:]
            fftwarmlen = int(np.shape(full_train_seqs)[0]*0.5)
            self.model.initialize(full_train_seqs, fftwarmlen)

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)
         
        if self.args.stage_mode == "TWO" and hasattr(self.model, 'ar_models'):
            best_model_path = path + '/' + 'pretrain_model_checkpoint.pth'
            self.model.ar_models.load_state_dict(torch.load(best_model_path))
            print("Successfully loading pretrained AR models!")

        # ---------------------------------------------------------
        # แช่แข็ง AR models อย่างสมบูรณ์ระหว่างการเทรนโครงข่ายหลัก
        # ป้องกัน Optimizer นำไปอัปเดตน้ำหนัก
        # ---------------------------------------------------------
        if hasattr(self.model, 'ar_models'):
            for ar in self.model.ar_models:
                for param in ar.parameters():
                    param.requires_grad = False

        train_data, train_loader = self._get_data(flag='train')
        if self.args.use_valset:
            vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        time_now = time.time()
        train_steps = len(train_loader)
        model_optim, lr_scheduler = self._select_optimizer()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        best_train_loss = 10000000.0
        training_process = {}
        training_process["train_loss"] = []
        training_process["val_loss"] = []

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []
            self.model.train()
            epoch_time = time.time()

            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, idx, t1, t2, max_lens) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = batch_y

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        loss = self.model.train_forward(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if 'SDSB' in self.args.model:
                        loss = self.model.train_forward(batch_x, batch_x_mark, dec_inp, batch_y_mark, epoch=epoch)
                    else:
                        loss = self.model.train_forward(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()
                    
            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            training_process["train_loss"].append(train_loss)

            if epoch % 1 == 0:
                val_loss = self.val(setting, vali_loader)
                print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Val Loss: {3:.7f} ".format(epoch + 1, train_steps, train_loss, val_loss))
                training_process["val_loss"].append(val_loss)

                if val_loss < best_train_loss:
                    print("-------------------------")
                    best_train_loss = val_loss
                    best_model_path = path + '/' + 'checkpoint.pth'
                    torch.save(self.model.state_dict(), path + '/' + 'checkpoint.pth')

            lr_scheduler.step()

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        f=open(path + '/' + 'losses.pkl','wb')
        pkl.dump(training_process,f)
        f.close()

        return self.model

    def val(self, setting, vali_loader):
        test_loader = vali_loader
        inps = []    
        preds = []
        trues = []
        self.model.eval()

        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, idx, t1, t2, max_lens) in enumerate(test_loader):
            batch_x = batch_x.float().to(self.device)
            batch_y = batch_y.float().to(self.device)
            batch_x_mark = batch_x_mark.float().to(self.device)
            batch_y_mark = batch_y_mark.float().to(self.device)
            dec_inp = batch_y

            outputs, batch_x, batch_y, mean, label_part = self.model.forward(batch_x, batch_x_mark, dec_inp, batch_y_mark, sample_times=1)

            if len(np.shape(outputs)) == 4:
                outputs = outputs.mean(dim=1)

            pred = outputs.detach().cpu().numpy()
            true = batch_y.detach().cpu().numpy()

            preds.append(pred)
            trues.append(true)
            inps.append(batch_x.detach().cpu().numpy())

            if i > 5:
                break

        inps = np.array(inps)
        preds = np.array(preds)
        trues = np.array(trues)

        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        mae, mse, rmse, mape, mspe, corr = metric(preds, trues)
        return mse

    def test(self, setting, mode="test"):
        test_data, test_loader = self._get_data(flag=mode)

        if self.args.model not in ['ARIMA']:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))
            print("Successfully loading trained model!")

        inps = []   
        preds = []
        all_generated_samples = []
        trues = []
        time_stamps = []
        return_mean = []
        return_label = []

        folder_path = os.path.join(self.args.checkpoints, setting)
        self.model.eval()

        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, idx, t1, t2, max_lens) in enumerate(test_loader):
            if True: 
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                dec_inp = batch_y
                
                start_time = time.time()
                
                # ป้องกัน error กรณี Baseline ตัวอื่นไม่มี args.sample_times
                sample_times = getattr(self.args, 'sample_times', 1) 
                
                outputs, batch_x, batch_y, mean, label_part = self.model.forward(batch_x, batch_x_mark, dec_inp, batch_y_mark, sample_times=sample_times)
                end_time = time.time()
                elapsed_time_ms = (end_time - start_time) * 1000 / np.shape(batch_x)[0]

                if i < 5:
                    print(f"Elapsed time: {elapsed_time_ms:.2f} ms")

                pred = outputs.detach().cpu().numpy()
                true = batch_y.detach().cpu().numpy()
                return_mean_i = mean
                return_label_i = label_part

                if len(np.shape(pred)) == 4:
                    preds.append(pred.mean(axis=1))
                    if sample_times > 1:
                        all_generated_samples.append(pred)
                else:
                    preds.append(pred)
                trues.append(true)

                if return_mean_i is not None:
                    return_mean.append(return_mean_i.detach().cpu().numpy())
                if return_label_i is not None:
                    return_label.append(return_label_i.detach().cpu().numpy())

                time_stamps.append(t2[:, -self.args.pred_len:])

                if self.args.model not in ['ARIMA']:
                    if getattr(self.args, 'out_figures', 0) > 0 and i % 10 == 0 and i < 100:
                        if self.args.dataset_name == "system_KS":
                            input = batch_x.detach().cpu().numpy()
                            if len(np.shape(pred)) == 4:
                                pred = pred.mean(axis=1)
                            his = input[0]
                            gt = true[0]
                            pd = pred[0]
                            his = test_data.inverse_transform(his)[-96:, :]
                            gt = test_data.inverse_transform(gt)
                            pd = test_data.inverse_transform(pd)
                            visual2D(his, gt, pd, os.path.join(folder_path, mode + str(i) + '.png'))
                        else:
                            id_worst = -1 
                            input = batch_x.detach().cpu().numpy()
                            his = input[0, -336:, id_worst]
                            gt = true[0, :, id_worst]
                            if return_mean_i is not None:
                                return_mean_i = return_mean_i.detach().cpu().numpy()[0, :, id_worst]
                            if return_label_i is not None:
                                return_label_i = return_label_i.detach().cpu().numpy()[0, :, id_worst]

                            if sample_times > 1:
                                pd = pred[0][:, :, id_worst]
                                prob_pd = all_generated_samples[-1][0][:, :, id_worst]
                                visual_prob(self.args, his, gt, pd, name=os.path.join(folder_path, mode + str(i) + '.png'), mean_pred=return_mean_i, label_part=return_label_i, prob_pd=prob_pd)
                            else:
                                pd = pred[0][0, :, id_worst] if len(np.shape(pred[0])) == 3 else pred[0][:, id_worst]
                                visual(self.args, his, gt, pd, name=os.path.join(folder_path, mode + str(i) + '.png'), mean_pred=return_mean_i, label_part=return_label_i)

        inps = np.array(inps)
        preds = np.array(preds)
        trues = np.array(trues)
        id_worst = None

        if self.args.features == 'M' and getattr(self.args, 'vis_MTS_analysis', False):
            N, B, L, D = np.shape(preds)
            VIS_P = preds.reshape((N*B, L, D))        
            VIS_T = trues.reshape((N*B, L, D))   

            res = np.mean((VIS_P - VIS_T) ** 2, axis=1)
            res = np.mean(res, axis=0)

            print("id_worst", np.argmax(res))
            id_worst = np.argmax(res)
            ind = np.argpartition(res, -5)[-5:]
            print("top5", ind) 

            plt.figure(figsize=(12,5))
            plt.bar(range(self.args.num_vars),res,align = "center",color = "steelblue",alpha = 0.6)
            plt.ylabel("MSE")
            plt.savefig(os.path.join(folder_path, 'MTS_errors.png'))
            
            plt.figure(figsize=(10,5))
            plt.hist(res, bins=40, facecolor="blue", edgecolor="black", alpha=0.7)
            plt.xlabel("mse")
            plt.ylabel("frequency")
            plt.savefig(os.path.join(folder_path, 'MTS_errors_hist.png'))

        if getattr(self.args, 'sample_times', 1) > 1:
            all_generated_samples = np.array(all_generated_samples)

        preds = preds.reshape(-1, trues.shape[-2], trues.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        if getattr(self.args, 'sample_times', 1) > 1:
            all_generated_samples = all_generated_samples.reshape(-1, self.args.sample_times , trues.shape[-2], trues.shape[-1])
            crps = calc_quantile_CRPS(all_generated_samples, trues)

        mae, mse, rmse, mape, mspe, corr = metric(preds, trues)

        if getattr(self.args, 'sample_times', 1) > 1:
            print('mse|mae|crps|rmse|mape|mspe|corr')
            print(mse, mae, crps, rmse, mape, mspe, corr)
        else:
            print('mse|mae|rmse|mape|mspe|corr')
            print(mse, mae, rmse, mape, mspe, corr)

        f = open("result.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}'.format(mse, mae))
        f.write('\n')
        f.write('\n')
        f.close()