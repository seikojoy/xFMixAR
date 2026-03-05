#!/bin/bash
# ============================================================
# MASTER ORCHESTRATOR: 3-Day Experiment Plan for Reviewer 3
# ============================================================
# วิธีใช้: bash master_run.sh [day1|day2|day3|all]
# ============================================================
# 
# แผน 3 วัน:
#   Day 1: Multi-seed xFMixAR (8 datasets × 5 seeds = 40 runs)     ~24-30 ชม.
#   Day 2: Multi-seed baselines + Refinement ablation               ~12-18 ชม.
#   Day 3: Per-horizon analysis + GPU memory + Post-processing      ~3-5 ชม.
#
# Tips:
#   - ใช้ tmux เพื่อรันหลาย session พร้อมกัน (ถ้ามี VRAM พอ)
#   - Traffic (861 dims) ใช้ VRAM ~3GB → รันพร้อม dataset เล็กได้
#   - dataset เล็ก (Exchange, ETTh1) ใช้ VRAM ~0.1GB → รันหลาย session ได้
# ============================================================

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

DAY=${1:-"all"}

echo "============================================================"
echo " Reviewer 3 Experiment Runner"
echo " Day: $DAY"
echo "============================================================"

case $DAY in
    day1)
        echo ">>> DAY 1: Multi-seed xFMixAR (40 runs)"
        echo ">>> เวลาโดยประมาณ: 24-30 ชม. (sequential), 10-12 ชม. (2 GPUs)"
        echo ""
        echo "แนะนำ: เปิด 2 tmux sessions เพื่อรัน parallel"
        echo "  tmux 1: GPU 0 → dataset ใหญ่ (traffic, ECL, weather)"
        echo "  tmux 2: GPU 1 → dataset เล็ก (Exchange, ETTh1, ETTm1, wind, caiso)"
        echo ""
        echo "เริ่มรัน..."
        bash run_scripts/01_multiseed_xfmixar.sh
        ;;
    day2)
        echo ">>> DAY 2: Multi-seed Baselines + Refinement Ablation"
        echo ">>> เวลาโดยประมาณ: 12-18 ชม."
        echo ""
        echo "แนะนำ: รัน baselines (เร็วมาก) แล้ว refinement ablation ตาม"
        echo ""
        bash run_scripts/02_multiseed_baselines.sh
        echo ""
        echo ">>> เริ่ม Refinement Ablation..."
        bash run_scripts/03_refinement_ablation.sh
        ;;
    day3)
        echo ">>> DAY 3: Per-Horizon + GPU Memory + Post-Processing"
        echo ">>> เวลาโดยประมาณ: 3-5 ชม."
        echo ""
        bash run_scripts/04_per_horizon_eval.sh
        echo ""
        echo ">>> GPU Memory Profiling..."
        bash run_scripts/05_gpu_memory.sh
        echo ""
        echo ">>> Post-Processing & Analysis..."
        cd post_processing
        python post_process_multiseed.py
        python post_process_friedman.py
        python post_process_per_horizon.py
        echo ""
        echo "✅ เสร็จทั้งหมด! ผลลัพธ์อยู่ใน results/"
        ;;
    all)
        echo ">>> Running ALL 3 days sequentially..."
        bash "$0" day1
        bash "$0" day2
        bash "$0" day3
        ;;
    *)
        echo "Usage: bash master_run.sh [day1|day2|day3|all]"
        exit 1
        ;;
esac

echo ""
echo "============================================================"
echo " Done! Check results/ directory for outputs"
echo "============================================================"
