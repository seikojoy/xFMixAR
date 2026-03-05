# xFMixAR: Code Changes from TimeDiff

## Summary of All Modifications

This document details every change made to convert the TimeDiff codebase into the xFMixAR framework as described in the paper.

---

## NEW FILES

### 1. `models_diffusion/xlstm_module.py` (NEW)
**Paper Reference:** Section 2.4, Eq. 8–13

Implements the Extended Long Short-Term Memory (xLSTM) encoder:
- **sLSTMCell**: Scalar memory with exponential gating and normalizer state
  - `c_t = f_t * c_{t-1} + i_t * z_t`
  - `n_t = f_t * n_{t-1} + i_t` (normalizer)
  - `h_t = o_t * (c_t / n_t)`
  - Input gate: `i_t = exp(ĩ_t)` (exponential)
  - Forget gate: `f_t = σ(f̃_t)` (sigmoid for stability)
  
- **mLSTMCell**: Matrix memory with covariance update
  - `C_t = f_t * C_{t-1} + i_t * v_t * k_t^T` (matrix memory)
  - `n_t = f_t * n_{t-1} + i_t * k_t`
  - `h_t = o_t * (C_t * q_t) / max(|n_t^T * q_t|, 1)`
  
- **xLSTMBlock**: Residual block wrapping sLSTM or mLSTM
- **xLSTMEncoder**: Stacks blocks (sLSTM early, mLSTM deep), O(L) complexity

---

## MODIFIED FILES

### 2. `models_diffusion/DDPM.py` (MAJOR REWRITE)
**Paper Reference:** Section 3.3, Algorithm 1 & 2

| Component | TimeDiff (Before) | xFMixAR (After) |
|---|---|---|
| AR Model | `nn.Linear(label_len, pred_len)` shared | `nn.ModuleList` of per-variable `nn.Linear` (channel-wise) |
| Encoder | CNN `cond_projections` + `cnn_cond_projections` | **xLSTMEncoder** + F projection `nn.Linear(hidden, H*D)` |
| Future Mixup | `rand_mask * pred + (1-rand_mask) * y_clean` | Learnable `m_k⊙F(h_t) + (1-m_k)⊙x̂₀ + γ·z_ar` (Eq.38) |
| m_k | Random `torch.rand_like()` | `nn.Parameter` with sigmoid (init 0.5) |
| γ | Not present | `nn.Parameter(0.1)` |
| Conditioning | `concat(x_enc, linear_out)` [B,D,L+H] | `z_combined = concat(z_mix, z_ar)` [B,D,2H] |
| Train x̂₀ | Random mask | Ground truth future |
| Infer x̂₀ | Not applicable | `z_ar` (AR surrogate) |

New methods:
- `_compute_ar()`: Channel-wise AR predictions
- `_compute_xlstm_features()`: xLSTM encoding + F(h_t) projection
- `_future_mixup()`: Eq.38 with learnable m_k and γ
- `_normalize()`: Window normalization

### 3. `models_diffusion/DDPM_modules/DDPM_CNNNet.py` (SIMPLIFIED)
**Paper Reference:** Section 3.3.6

| Component | TimeDiff (Before) | xFMixAR (After) |
|---|---|---|
| Internal AR | `cond_projections` (per-var linear inside UNet) | Removed (AR computed in DDPM.py) |
| Internal CNN cond | `cnn_cond_projections` | Removed (xLSTM computed in DDPM.py) |
| Internal mixing | `rand * pred + (1-rand) * y_clean` | Removed (Future Mixup in DDPM.py) |
| Conditioning input | `cond_info[:,:,:seq_len]` + internal projections | `z_combined` [B,D,2H] → `cond_proj` + `cond_linear` |
| Output combination | `combine_conv([enc_out, pred_out, ar_out])` | `combine_conv([enc_out, cond_features])` |

### 4. `models_diffusion/diffusion_worker.py` (MINOR CHANGE)
**Paper Reference:** Section 3.3.6, Section 3.4.1

| Parameter | TimeDiff (Before) | xFMixAR (After) |
|---|---|---|
| `beta_schedule` | `"cosine"` | `"linear"` |
| β range | Cosine schedule | Linear from 10⁻⁴ to 0.02 |

Also removed `self.scaling_noise` reference in `q_sample` (was undefined).

### 5. `main_ddpm.py` (ARGS ADDED)
**Paper Reference:** Section 3.4.1

New arguments:
- `--xlstm_hidden` (default 64): xLSTM hidden dimension
- `--xlstm_layers` (default 2): Number of xLSTM blocks
- `--gamma_init` (default 0.1): Initial γ for Future Mixup

### 6. `exp/exp_main.py` (MINOR FIX)

Changed pretrain save/load:
- Before: `self.model.dlinear_model.state_dict()`
- After: `self.model.ar_models.state_dict()`

---

## UNCHANGED FILES

These files are identical to the TimeDiff codebase:
- `exp/exp_basic.py`
- `data_provider/data_factory.py`
- `data_provider/data_loader.py`
- `data_provider/data_loader_depts.py`
- `utils/data_utils.py`
- `utils/diffusion_utils.py`
- `utils/masking.py`
- `utils/metrics.py`
- `utils/timefeatures.py`
- `utils/tools.py`
- `models_diffusion/DDPM_modules/base.py`
- `models_diffusion/samplers/dpm_sampler.py`
- `models_diffusion/samplers/dpm_solver.py`

---

## Dataset Directory Structure

Place your datasets at `../datasets/prediction/data_autoformer/` relative to the code:

```
datasets/
└── prediction/
    └── data_autoformer/
        ├── ETT-small/
        │   ├── ETTh1.csv
        │   ├── ETTm1.csv
        │   └── ...
        ├── electricity/
        │   └── electricity.csv
        ├── exchange_rate/
        │   └── exchange_rate.csv
        ├── traffic/
        │   └── traffic.csv
        ├── weather/
        │   └── weather.csv
        └── wind/
            └── wind.csv
```

---

## Run Commands

```bash
# ETTh1 (7 variables)
CUDA_VISIBLE_DEVICES=0 python main_ddpm.py \
  --dataset_name ETTh1 --is_training 1 \
  --pretrain_epochs 10 --train_epochs 100 \
  --xlstm_hidden 64 --xlstm_layers 2 \
  --learning_rate 0.0001 --label_len 336 \
  --ddpm_layers_I 5 --cond_ddpm_channels_conv 32 \
  --ddpm_layers_inp 5 --cond_ddpm_num_layers 30 \
  --ddpm_layers_II 10

# Weather (21 variables)
CUDA_VISIBLE_DEVICES=0 python main_ddpm.py \
  --dataset_name weather --is_training 1 \
  --pretrain_epochs 10 --train_epochs 100 \
  --xlstm_hidden 128 --xlstm_layers 3 \
  --learning_rate 0.0001 --label_len 336 \
  --num_vars 21

# Traffic (861 variables) - use larger xLSTM
CUDA_VISIBLE_DEVICES=0 python main_ddpm.py \
  --dataset_name traffic --is_training 1 \
  --pretrain_epochs 10 --train_epochs 100 \
  --xlstm_hidden 256 --xlstm_layers 4 \
  --learning_rate 0.0001 --label_len 336 \
  --num_vars 861
```
