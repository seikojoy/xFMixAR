"""
per_horizon_eval.py — Per-step MSE Analysis for Error Propagation
=================================================================
วิธีใช้: copy ไปที่ xFMixAR/per_horizon_eval.py

คำนวณ MSE ที่แต่ละ timestep t ใน prediction horizon
เพื่อ quantify error propagation ตามที่ Reviewer 3 ต้องการ

python per_horizon_eval.py --dataset_name weather --model DDPM --pred_len 168
"""

import argparse
import os
import sys
import json
import random
import numpy as np
import torch
import torch.nn as nn

parser = argparse.ArgumentParser(description='Per-Horizon Error Analysis')
parser.add_argument('--dataset_name', type=str, required=True)
parser.add_argument('--model', type=str, default='DDPM')
parser.add_argument('--seq_len', type=int, default=336)
parser.add_argument('--label_len', type=int, default=48)
parser.add_argument('--pred_len', type=int, default=168)
parser.add_argument('--num_vars', type=int, default=21)
parser.add_argument('--features', type=str, default='M')
parser.add_argument('--target', type=str, default='OT')
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--xlstm_hidden', type=int, default=64)
parser.add_argument('--xlstm_layers', type=int, default=2)
parser.add_argument('--gamma_init', type=float, default=0.1)
parser.add_argument('--diff_steps', type=int, default=100)
parser.add_argument('--sample_times', type=int, default=5)
parser.add_argument('--seed', type=int, default=2021)
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--output_dir', type=str, default='./results_per_horizon/')
parser.add_argument('--checkpoint_path', type=str, default=None,
                    help='Path to checkpoint directory. If None, auto-detect.')

# Additional args needed by model
parser.add_argument('--type_sampler', type=str, default='dpm')
parser.add_argument('--parameterization', type=str, default='x_start')
parser.add_argument('--use_gpu', type=bool, default=True)
parser.add_argument('--use_multi_gpu', action='store_true', default=False)
parser.add_argument('--devices', type=str, default='0')
parser.add_argument('--num_workers', type=int, default=4)
parser.add_argument('--checkpoints', type=str, default='./checkpoints/')

args = parser.parse_args()

# ============================================================
# Dataset configuration
# ============================================================
args.DATAdir = "../datasets"
args.data = "custom"
args.use_valset = True

dataset_configs = {
    "ECL":      ("prediction/data_autoformer/electricity/", "electricity.csv", "custom"),
    "ETTh1":    ("prediction/data_autoformer/ETT-small/", "ETTh1.csv", "ETTh1"),
    "ETTm1":    ("prediction/data_autoformer/ETT-small/", "ETTm1.csv", "ETTm1"),
    "Exchange":  ("prediction/data_autoformer/exchange_rate/", "exchange_rate.csv", "custom"),
    "traffic":   ("prediction/data_autoformer/traffic/", "traffic.csv", "custom"),
    "weather":   ("prediction/data_autoformer/weather/", "weather.csv", "custom"),
    "wind":      ("prediction/data_autoformer/wind/", "wind.csv", "wind"),
}

if args.dataset_name in dataset_configs:
    rp, dp, dt = dataset_configs[args.dataset_name]
    args.root_path = os.path.join(args.DATAdir, rp)
    args.data_path = dp
    args.data = dt
    if args.dataset_name == "wind":
        args.target = 'wind_power'
elif args.dataset_name in ["caiso", "caiso_m"]:
    args.root_path = os.path.join(args.DATAdir, 'prediction/data_depts/caiso/')
    args.data_path = ''
    args.data = args.dataset_name

# Seed
random.seed(args.seed)
torch.manual_seed(args.seed)
np.random.seed(args.seed)

# GPU
args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
if args.use_gpu:
    args.device_ids = [0]

# ============================================================
# Build model & load checkpoint
# ============================================================
args.is_training = 0
args.model_id = f"{args.dataset_name}_{args.seq_len}_{args.pred_len}"

if args.model == 'DDPM':
    from exp.exp_main import Exp_Main
    exp = Exp_Main(args)
else:
    # Baselines
    from exp.exp_main import Exp_Main
    exp = Exp_Main(args)

# Auto-detect checkpoint
if args.checkpoint_path:
    ckpt_dir = args.checkpoint_path
else:
    # ใช้ setting string เดียวกับตอน train
    setting = f"{args.model_id}_{args.model}_{args.seq_len}_{args.pred_len}"
    # Try common patterns
    for pattern in [
        os.path.join(args.checkpoints, f"*{args.dataset_name}*{args.model}*"),
        os.path.join(args.checkpoints, args.model_id + "*"),
    ]:
        import glob
        matches = glob.glob(pattern)
        if matches:
            ckpt_dir = matches[0]
            break
    else:
        ckpt_dir = os.path.join(args.checkpoints, setting)

print(f"Loading checkpoint from: {ckpt_dir}")

# ============================================================
# Run test and collect per-step MSE
# ============================================================
device = torch.device('cuda:0' if args.use_gpu else 'cpu')

test_data, test_loader = exp._get_data(flag='test')

# Load model
ckpt_file = os.path.join(ckpt_dir, 'checkpoint.pth')
if os.path.exists(ckpt_file):
    exp.model.load_state_dict(torch.load(ckpt_file, map_location=device))
    print("Model loaded successfully!")
else:
    print(f"ERROR: Checkpoint not found at {ckpt_file}")
    sys.exit(1)

exp.model.eval()

all_preds = []
all_trues = []

print("Running inference...")
with torch.no_grad():
    for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, *rest) in enumerate(test_loader):
        batch_x = batch_x.float().to(device)
        batch_y = batch_y.float().to(device)
        batch_x_mark = batch_x_mark.float().to(device)
        batch_y_mark = batch_y_mark.float().to(device)
        
        dec_inp = batch_y
        sample_times = args.sample_times
        
        outputs, _, _, _, _ = exp.model.forward(
            batch_x, batch_x_mark, dec_inp, batch_y_mark,
            sample_times=sample_times
        )
        
        pred = outputs.detach().cpu().numpy()
        true = batch_y[:, -args.pred_len:, :].detach().cpu().numpy()
        
        # Average over samples if multiple
        if len(pred.shape) == 4:
            pred = pred.mean(axis=1)  # [B, H, D]
        
        all_preds.append(pred)
        all_trues.append(true)

all_preds = np.concatenate(all_preds, axis=0)  # [N, H, D]
all_trues = np.concatenate(all_trues, axis=0)  # [N, H, D]

print(f"Predictions shape: {all_preds.shape}")
print(f"Targets shape: {all_trues.shape}")

# ============================================================
# Compute per-step metrics
# ============================================================
H = args.pred_len
D = args.num_vars

# Per-step MSE: average over batch & variables
per_step_mse = np.mean((all_preds - all_trues) ** 2, axis=(0, 2))  # [H]
per_step_mae = np.mean(np.abs(all_preds - all_trues), axis=(0, 2))  # [H]

# Per-variable per-step MSE (optional, for detailed analysis)
per_var_step_mse = np.mean((all_preds - all_trues) ** 2, axis=0)  # [H, D]

# Overall MSE
overall_mse = np.mean((all_preds - all_trues) ** 2)
overall_mae = np.mean(np.abs(all_preds - all_trues))

# Error growth rate (ratio of last-step to first-step MSE)
error_growth_ratio = per_step_mse[-1] / per_step_mse[0] if per_step_mse[0] > 0 else float('inf')

# ============================================================
# Save results
# ============================================================
os.makedirs(args.output_dir, exist_ok=True)
output_file = os.path.join(args.output_dir, f"{args.model}_{args.dataset_name}.json")

results = {
    'model': args.model,
    'dataset': args.dataset_name,
    'pred_len': H,
    'num_vars': D,
    'overall_mse': float(overall_mse),
    'overall_mae': float(overall_mae),
    'error_growth_ratio': float(error_growth_ratio),
    'per_step_mse': per_step_mse.tolist(),
    'per_step_mae': per_step_mae.tolist(),
}

with open(output_file, 'w') as f:
    json.dump(results, f, indent=2)

# Also save numpy arrays for plotting
np.save(os.path.join(args.output_dir, f"{args.model}_{args.dataset_name}_step_mse.npy"), per_step_mse)
np.save(os.path.join(args.output_dir, f"{args.model}_{args.dataset_name}_var_step_mse.npy"), per_var_step_mse)

print(f"\n{'='*60}")
print(f" Per-Horizon Results: {args.model} on {args.dataset_name}")
print(f"{'='*60}")
print(f" Overall MSE: {overall_mse:.6f}")
print(f" Step 1 MSE:  {per_step_mse[0]:.6f}")
print(f" Step H MSE:  {per_step_mse[-1]:.6f}")
print(f" Error Growth Ratio (step_H / step_1): {error_growth_ratio:.2f}x")
print(f" Results saved to: {output_file}")
