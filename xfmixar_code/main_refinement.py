"""
main_refinement.py — Entry point for Refinement Ablation Experiments
====================================================================
วิธีใช้: copy ไปที่ xFMixAR/main_refinement.py

python main_refinement.py --dataset_name weather --model MLPRefinement --is_training 1
python main_refinement.py --dataset_name weather --model MCDropout --is_training 1
python main_refinement.py --dataset_name weather --model QuantileRegression --is_training 1
"""

import argparse
import os
import sys
import random
import numpy as np
import torch

parser = argparse.ArgumentParser(description='Refinement Ablation for Reviewer 3')

# Basic
parser.add_argument('--is_training', type=int, default=1)
parser.add_argument('--model', type=str, default='MLPRefinement',
                    choices=['MLPRefinement', 'MCDropout', 'QuantileRegression'])
parser.add_argument('--dataset_name', type=str, default='weather')

# Data
parser.add_argument('--seq_len', type=int, default=336)
parser.add_argument('--label_len', type=int, default=48)
parser.add_argument('--pred_len', type=int, default=168)
parser.add_argument('--num_vars', type=int, default=21)
parser.add_argument('--features', type=str, default='M')
parser.add_argument('--target', type=str, default='OT')

# Model
parser.add_argument('--xlstm_hidden', type=int, default=64)
parser.add_argument('--xlstm_layers', type=int, default=2)
parser.add_argument('--gamma_init', type=float, default=0.1)

# Training
parser.add_argument('--pretrain_epochs', type=int, default=10)
parser.add_argument('--train_epochs', type=int, default=100)
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--learning_rate', type=float, default=0.0001)
parser.add_argument('--patience', type=int, default=20)
parser.add_argument('--sample_times', type=int, default=5)
parser.add_argument('--seed', type=int, default=2021)

# Misc
parser.add_argument('--use_gpu', type=bool, default=True)
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--use_multi_gpu', action='store_true', default=False)
parser.add_argument('--devices', type=str, default='0')
parser.add_argument('--checkpoints', type=str, default='./checkpoints/')
parser.add_argument('--num_workers', type=int, default=4)

args = parser.parse_args()

# ============================================================
# Dataset configuration (เหมือน main_ddpm.py)
# ============================================================
args.DATAdir = "../datasets"
args.data = "custom"
args.use_valset = True

if args.dataset_name == "ECL":
    args.root_path = os.path.join(args.DATAdir, 'prediction/data_autoformer/electricity/')
    args.data_path = 'electricity.csv'
elif args.dataset_name == "ETTh1":
    args.root_path = os.path.join(args.DATAdir, 'prediction/data_autoformer/ETT-small/')
    args.data_path = 'ETTh1.csv'
    args.data = "ETTh1"
elif args.dataset_name == "ETTm1":
    args.root_path = os.path.join(args.DATAdir, 'prediction/data_autoformer/ETT-small/')
    args.data_path = 'ETTm1.csv'
    args.data = "ETTm1"
elif args.dataset_name == "Exchange":
    args.root_path = os.path.join(args.DATAdir, 'prediction/data_autoformer/exchange_rate/')
    args.data_path = 'exchange_rate.csv'
elif args.dataset_name == "traffic":
    args.root_path = os.path.join(args.DATAdir, 'prediction/data_autoformer/traffic/')
    args.data_path = 'traffic.csv'
elif args.dataset_name == "weather":
    args.root_path = os.path.join(args.DATAdir, 'prediction/data_autoformer/weather/')
    args.data_path = 'weather.csv'
elif args.dataset_name == "wind":
    args.root_path = os.path.join(args.DATAdir, 'prediction/data_autoformer/wind/')
    args.data_path = 'wind.csv'
    args.data = "wind"
    args.target = 'wind_power'
elif args.dataset_name in ["caiso", "caiso_m"]:
    args.root_path = os.path.join(args.DATAdir, 'prediction/data_depts/caiso/')
    args.data_path = ''
    args.data = args.dataset_name

# ============================================================
# Seed
# ============================================================
fix_seed = args.seed
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)

# ============================================================
# GPU setup
# ============================================================
args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False
if args.use_gpu:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu) if not args.use_multi_gpu else args.devices
    args.device_ids = [int(d) for d in args.devices.replace(' ', '').split(',')]

# ============================================================
# Run
# ============================================================
from exp.exp_refinement import Exp_Refinement

setting = f"{args.model}_{args.dataset_name}_{args.seq_len}_{args.pred_len}_seed{args.seed}"
print(f"\n{'='*60}")
print(f" Refinement Ablation: {args.model}")
print(f" Dataset: {args.dataset_name}, pred_len: {args.pred_len}")
print(f" Setting: {setting}")
print(f"{'='*60}\n")

exp = Exp_Refinement(args)

if args.is_training:
    # Stage 1: Pretrain AR
    print(">>> Stage 1: Pretrain AR...")
    exp.pretrain(setting)
    
    # Stage 2: Train refinement head
    print(">>> Stage 2: Train refinement model...")
    exp.train(setting)
    
    # Stage 3: Test
    print(">>> Stage 3: Testing...")
    results = exp.test(setting)
    print(f"\n>>> Final Results: MSE={results['mse']:.6f}, MAE={results['mae']:.6f}")
else:
    results = exp.test(setting)
    print(f"\n>>> Test Results: MSE={results['mse']:.6f}, MAE={results['mae']:.6f}")
