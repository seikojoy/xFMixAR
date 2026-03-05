#!/bin/bash
# ============================================================
# SETUP: ติดตั้ง code modifications ลง xFMixAR directory
# ============================================================
# วิธีใช้: bash setup.sh /path/to/xFMixAR
# ============================================================

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

XFMIXAR_DIR=${1:-"../xFMixAR"}

if [ ! -d "$XFMIXAR_DIR" ]; then
    echo "ERROR: xFMixAR directory not found at $XFMIXAR_DIR"
    echo "Usage: bash setup.sh /path/to/xFMixAR"
    exit 1
fi

echo "============================================================"
echo " Installing Reviewer 3 experiment files into: $XFMIXAR_DIR"
echo "============================================================"

# 1. Copy refinement ablation model
echo ">>> Installing refinement_ablation.py..."
cp "$SCRIPT_DIR/code_mods/refinement_ablation.py" "$XFMIXAR_DIR/models_diffusion/refinement_ablation.py"

# 2. Copy refinement experiment
echo ">>> Installing exp_refinement.py..."
cp "$SCRIPT_DIR/code_mods/exp_refinement.py" "$XFMIXAR_DIR/exp/exp_refinement.py"

# 3. Copy refinement main entry
echo ">>> Installing main_refinement.py..."
cp "$SCRIPT_DIR/code_mods/main_refinement.py" "$XFMIXAR_DIR/main_refinement.py"

# 4. Copy per-horizon evaluation
echo ">>> Installing per_horizon_eval.py..."
cp "$SCRIPT_DIR/code_mods/per_horizon_eval.py" "$XFMIXAR_DIR/per_horizon_eval.py"

# 5. Create results directories
echo ">>> Creating results directories..."
mkdir -p "$SCRIPT_DIR/results/multiseed/xFMixAR"
mkdir -p "$SCRIPT_DIR/results/multiseed/DLinear"
mkdir -p "$SCRIPT_DIR/results/multiseed/PatchTST"
mkdir -p "$SCRIPT_DIR/results/refinement_ablation"
mkdir -p "$SCRIPT_DIR/results/per_horizon"
mkdir -p "$SCRIPT_DIR/results/gpu_memory"
mkdir -p "$SCRIPT_DIR/results/tables"
mkdir -p "$SCRIPT_DIR/results/figures"

echo ""
echo "============================================================"
echo " ✅ Setup complete!"
echo "============================================================"
echo ""
echo " โครงสร้าง directory:"
echo ""
echo " reviewer3_scripts/"
echo " ├── setup.sh                    ← (ไฟล์นี้)"
echo " ├── dataset_config.sh           ← ตั้งค่า dataset params"
echo " ├── master_run.sh               ← orchestrator หลัก"
echo " ├── run_scripts/"
echo " │   ├── 01_multiseed_xfmixar.sh       ← Day 1: xFMixAR 5 seeds"
echo " │   ├── 01b_..._parallel.sh           ← Day 1: parallel version"
echo " │   ├── 02_multiseed_baselines.sh      ← Day 2: DLinear + PatchTST"
echo " │   ├── 03_refinement_ablation.sh      ← Day 2: MLP/MCDropout/Quantile"
echo " │   ├── 04_per_horizon_eval.sh         ← Day 3: per-step MSE"
echo " │   └── 05_gpu_memory.sh               ← Day 3: GPU memory profiling"
echo " ├── code_mods/"
echo " │   ├── refinement_ablation.py  ← MLP/MCDropout/Quantile models"
echo " │   ├── exp_refinement.py       ← Training loop สำหรับ refinement"
echo " │   ├── main_refinement.py      ← Entry point สำหรับ refinement"
echo " │   └── per_horizon_eval.py     ← Per-step MSE evaluation"
echo " ├── post_processing/"
echo " │   ├── post_process_multiseed.py      ← mean±std table"
echo " │   ├── post_process_friedman.py       ← Friedman + CD diagram"
echo " │   └── post_process_per_horizon.py    ← error propagation plots"
echo " └── results/                    ← ผลลัพธ์ทั้งหมด"
echo ""
echo " ขั้นตอนต่อไป:"
echo "   1. ตรวจสอบ dataset_config.sh → PRED_LEN ให้ตรงกับ paper"
echo "   2. bash master_run.sh day1   → เริ่ม multi-seed xFMixAR"
echo "   หรือ"  
echo "   tmux new -s gpu0 → bash run_scripts/01b_multiseed_xfmixar_parallel.sh GPU0"
echo "   tmux new -s gpu1 → bash run_scripts/01b_multiseed_xfmixar_parallel.sh GPU1"
echo ""
