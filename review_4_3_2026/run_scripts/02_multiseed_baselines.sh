#!/bin/bash
# ============================================================
# 02: Multi-seed Baselines (DLinear + PatchTST)
# ============================================================
# Baselines เร็วมาก (~1-5 min per run) → ทั้งหมดไม่เกิน 5-8 ชม.
# DLinear: OOM บน Traffic (861 dims) → skip
# ============================================================

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/../dataset_config.sh"

GPU_ID=0
XFMIXAR_DIR="../xFMixAR"
RESULTS_DIR="../results/multiseed"
TRAIN_EPOCHS=100
LR=0.001

mkdir -p "$RESULTS_DIR"

cd "$XFMIXAR_DIR"

for MODEL in "${BASELINES[@]}"; do
    MODEL_DIR="$SCRIPT_DIR/$RESULTS_DIR/$MODEL"
    mkdir -p "$MODEL_DIR"
    
    echo "============================================================"
    echo " Baseline: $MODEL"
    echo "============================================================"
    
    for ds_config in "${DATASETS[@]}"; do
        parse_dataset "$ds_config"
        
        # DLinear OOM บน Traffic (861 dims) — skip
        if [ "$MODEL" == "DLinear" ] && [ "$DS_NAME" == "traffic" ]; then
            echo "  [SKIP] DLinear + traffic (OOM)"
            continue
        fi
        
        for SEED in "${SEEDS[@]}"; do
            SETTING="${DS_NAME}_seed${SEED}"
            LOG_FILE="$MODEL_DIR/${SETTING}.log"
            
            echo "  [$MODEL] $DS_NAME seed=$SEED"
            
            CUDA_VISIBLE_DEVICES=$GPU_ID python main_ddpm.py \
                --dataset_name "$DS_NAME" \
                --is_training 1 \
                --model "$MODEL" \
                --seq_len "$SEQ_LEN" \
                --label_len "$LABEL_LEN" \
                --pred_len "$PRED_LEN" \
                --num_vars "$NUM_VARS" \
                --features "$FEATURES" \
                --train_epochs "$TRAIN_EPOCHS" \
                --learning_rate "$LR" \
                --batch_size "$BATCH_SIZE" \
                --seed "$SEED" \
                --stage_mode ONE \
                2>&1 | tee "$LOG_FILE"
            
            echo "    ✅ $SETTING"
        done
    done
done

echo ""
echo "✅ All baselines complete!"
