#!/bin/bash
# ============================================================
# 01b: Multi-seed xFMixAR — PARALLEL VERSION (2 GPUs)
# ============================================================
# วิธีใช้:
#   tmux session 1: bash 01b_multiseed_xfmixar_parallel.sh GPU0
#   tmux session 2: bash 01b_multiseed_xfmixar_parallel.sh GPU1
#
# GPU0: traffic, ECL, weather, caiso  (dataset ใหญ่/กลาง)
# GPU1: Exchange, ETTh1, ETTm1, wind  (dataset เล็ก)
# ============================================================

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/../dataset_config.sh"

SPLIT=${1:-"GPU0"}
XFMIXAR_DIR="../xFMixAR"
RESULTS_DIR="../results/multiseed/xFMixAR"
PRETRAIN_EPOCHS=10
TRAIN_EPOCHS=100
LR=0.0001
DIFF_STEPS=100
GAMMA_INIT=0.1

mkdir -p "$RESULTS_DIR"

if [ "$SPLIT" == "GPU0" ]; then
    GPU_ID=0
    # Dataset ใหญ่ → ช้ากว่า แต่ใช้ VRAM มาก
    RUN_DATASETS=(
        "traffic|861|48|96|24|256|4|8|M|custom"
        "ECL|320|24|168|24|128|3|16|M|custom"
        "weather|20|72|720|24|128|3|32|M|custom"
    )
    echo ">>> GPU0: traffic, ECL, weather, caiso"
elif [ "$SPLIT" == "GPU1" ]; then
    GPU_ID=1
    # Dataset เล็ก → เร็ว, VRAM น้อย
    RUN_DATASETS=(
        "Exchange|7|12|128|24|64|2|64|M|custom"
        "ETTh1|7|24|168|24|64|2|64|M|ETTh1"
        "ETTm1|7|24|96|24|64|2|64|M|ETTm1"
        "wind|7|48|256|24|64|2|64|M|wind"
    )
    echo ">>> GPU1: Exchange, ETTh1, ETTm1, wind"
else
    echo "Usage: bash 01b_multiseed_xfmixar_parallel.sh [GPU0|GPU1]"
    exit 1
fi

cd "$XFMIXAR_DIR"

for ds_config in "${RUN_DATASETS[@]}"; do
    parse_dataset "$ds_config"
    
    for SEED in "${SEEDS[@]}"; do
        SETTING="${DS_NAME}_seed${SEED}"
        LOG_FILE="$SCRIPT_DIR/$RESULTS_DIR/${SETTING}.log"
        
        echo ""
        echo "[GPU$GPU_ID] $DS_NAME seed=$SEED → $LOG_FILE"
        
        CUDA_VISIBLE_DEVICES=$GPU_ID python main_ddpm.py \
            --dataset_name "$DS_NAME" \
            --is_training 1 \
            --seq_len "$SEQ_LEN" \
            --label_len "$LABEL_LEN" \
            --pred_len "$PRED_LEN" \
            --num_vars "$NUM_VARS" \
            --features "$FEATURES" \
            --pretrain_epochs "$PRETRAIN_EPOCHS" \
            --train_epochs "$TRAIN_EPOCHS" \
            --xlstm_hidden "$XLSTM_HIDDEN" \
            --xlstm_layers "$XLSTM_LAYERS" \
            --learning_rate "$LR" \
            --batch_size "$BATCH_SIZE" \
            --diff_steps "$DIFF_STEPS" \
            --gamma_init "$GAMMA_INIT" \
            --seed "$SEED" \
            --sample_times 5 \
            2>&1 | tee "$LOG_FILE"
        
        echo "  ✅ $SETTING done"
    done
done

echo "✅ $SPLIT complete!"
