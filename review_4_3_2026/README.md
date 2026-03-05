# Reviewer 3 Experiments — 3-Day Plan
## แผนการรันทดลองทั้งหมดเพื่อตอบ Reviewer 3

---

## 📋 สรุป: Reviewer 3 ต้องการอะไร → รันอะไร

| # | ข้อ Reviewer 3 | ต้องรัน? | Script | ผลลัพธ์ |
|---|---|---|---|---|
| R3.1 | mean ± std (5 seeds) | ✅ รัน | `01_multiseed_xfmixar.sh` + `02_multiseed_baselines.sh` | `results/tables/table_multiseed.tex` |
| R3.2 | Friedman / Nemenyi อัปเดต | 🟡 post-process | `post_process_friedman.py` | `results/tables/friedman_nemenyi_results.json` |
| R3.3 | Per-horizon error propagation | ✅ รัน | `04_per_horizon_eval.sh` | `results/figures/per_horizon_*.pdf` |
| R3.4 | Refinement alternatives (MLP/MC/Quantile) | ✅ รัน | `03_refinement_ablation.sh` | `results/refinement_ablation/` |
| R3.5 | GPU memory (เพิ่มเติม) | ✅ รัน | `05_gpu_memory.sh` | `results/gpu_memory/` |
| R3.6 | Abstract revision | ❌ เขียน | — | แก้ใน paper |
| R3.7 | Theoretical justification | ❌ เขียน | — | แก้ใน paper |
| R3.8 | Condense Sections 2.1–2.5 | ❌ เขียน | — | แก้ใน paper |
| R3.9 | New references (5 papers) | ❌ เขียน | — | แก้ใน paper |
| R3.10 | Figure 1 + notation + grammar | ❌ เขียน | — | แก้ใน paper |

---

## 🗓️ แผน 3 วัน

### Day 1: Multi-seed xFMixAR (สำคัญที่สุด)
**เวลา:** ~24-30 ชม. (sequential) หรือ ~12-15 ชม. (2 GPUs parallel)

```bash
# Option A: Sequential (GPU เดียว)
cd reviewer3_scripts
bash master_run.sh day1

# Option B: Parallel (2 GPUs) — แนะนำ
# Terminal 1:
tmux new -s gpu0
cd reviewer3_scripts/run_scripts
bash 01b_multiseed_xfmixar_parallel.sh GPU0
# Ctrl+B, D เพื่อ detach

# Terminal 2:
tmux new -s gpu1
cd reviewer3_scripts/run_scripts
bash 01b_multiseed_xfmixar_parallel.sh GPU1
# Ctrl+B, D เพื่อ detach
```

**GPU0 (dataset ใหญ่):** traffic (~11 ชม.), ECL (~8 ชม.), weather (~10 ชม.), caiso (~3 ชม.)
**GPU1 (dataset เล็ก):** Exchange (~2.5 ชม.), ETTh1 (~3 ชม.), ETTm1 (~3 ชม.), wind (~3 ชม.)

### Day 2: Baselines + Refinement Ablation
**เวลา:** ~12-18 ชม.

```bash
# Baselines (เร็วมาก ~5-8 ชม. ทั้งหมด)
cd reviewer3_scripts/run_scripts
bash 02_multiseed_baselines.sh

# Refinement Ablation (~4-6 ชม.)
bash 03_refinement_ablation.sh
```

### Day 3: Analysis + Post-processing
**เวลา:** ~3-5 ชม.

```bash
# Per-horizon (test-only, เร็ว)
cd reviewer3_scripts/run_scripts
bash 04_per_horizon_eval.sh

# GPU Memory (ถ้าต้องเพิ่ม models ใน Table 4)
bash 05_gpu_memory.sh

# Post-processing → สร้าง tables + figures
cd ../post_processing
python post_process_multiseed.py
python post_process_friedman.py
python post_process_per_horizon.py
```

---

## 🔧 Setup (ทำก่อนเริ่ม)

### 1. ติดตั้ง code modifications
```bash
cd reviewer3_scripts
bash setup.sh /path/to/xFMixAR
```

### 2. ตรวจสอบ dataset_config.sh
เปิดไฟล์ `dataset_config.sh` แล้วตรวจสอบ:
- `PRED_LEN` ต่อแต่ละ dataset ว่าตรงกับที่ใช้จริง
- Path ไป datasets directory

### 3. ตรวจสอบ paths ใน run scripts
- `XFMIXAR_DIR` ใน script แต่ละตัว
- `GPU_ID` ถ้ามีหลาย GPU

---

## 📁 โครงสร้าง Output

```
results/
├── multiseed/
│   ├── xFMixAR/           ← {dataset}_seed{N}.log
│   ├── DLinear/            ← {dataset}_seed{N}.log
│   └── PatchTST/           ← {dataset}_seed{N}.log
├── refinement_ablation/
│   ├── MLPRefinement_{dataset}.log
│   ├── MCDropout_{dataset}.log
│   └── QuantileRegression_{dataset}.log
├── per_horizon/
│   ├── {model}_{dataset}.json     ← per-step MSE data
│   └── {model}_{dataset}_step_mse.npy
├── gpu_memory/
│   └── {model}_{dataset}_profile.log
├── tables/
│   ├── table_multiseed.tex         ← LaTeX table (mean±std)
│   ├── multiseed_summary.json      ← raw data
│   ├── friedman_nemenyi_results.json
│   ├── friedman_nemenyi_latex.tex
│   └── table_error_propagation.tex
└── figures/
    ├── per_horizon_{dataset}.pdf    ← per-step MSE plots
    ├── per_horizon_combined.pdf
    └── cd_diagram_updated.pdf       ← CD diagram
```

---

## ⚠️ หมายเหตุสำคัญ

1. **PRED_LEN:** ตรวจสอบให้แน่ใจว่าตรงกับ Table 2 ใน paper
   - ถ้าใช้ pred_len ต่างกันต่อ dataset → แก้ใน `dataset_config.sh`

2. **DLinear + Traffic:** จะ OOM เพราะ 861 dims → script skip ให้อัตโนมัติ

3. **Checkpoint paths:** Per-horizon eval ต้องใช้ checkpoint จาก Day 1-2
   - ถ้า checkpoint path ไม่ตรง → ใช้ `--checkpoint_path` flag

4. **ถ้ามี GPU เดียว:** ให้รัน Day 1 ก่อนจนเสร็จ แล้วค่อย Day 2
   - dataset เล็ก (Exchange, ETTh1) เสร็จเร็ว → เริ่มก่อน

5. **Memory:** xFMixAR ใช้ VRAM น้อย (0.07-3.12 GB ตาม Table 4)
   - ถ้า A40 (48GB) → รัน 2-3 experiments พร้อมกันได้

6. **Ensemble method:** Reviewer ขอ Ensemble ด้วย แต่ไม่ได้รวมไว้เป็น variant
   - ใช้ multi-seed results ของ xFMixAR เฉลี่ย → implicit ensemble
   - หรือเขียนอธิบายว่า diffusion sampling เป็น implicit ensemble
