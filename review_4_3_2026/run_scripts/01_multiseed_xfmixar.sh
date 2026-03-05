#!/bin/bash
# ============================================================
# 01: Multi-seed xFMixAR (8 datasets × 5 seeds = 40 runs)
# ============================================================
# ผลลัพธ์: results/multiseed/xFMixAR/{dataset}_seed{N}/
# ============================================================

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/../dataset_config.sh"

# ============================================================
# !! ตั้งค่าตรงนี้ !!
GPU_ID=0                    # เปลี่ยนถ้ามีหลาย GPU
XFMIXAR_DIR="../xFMixAR"   # path ไป code directory
RESULTS_DIR="../results/multiseed/xFMixAR"
PRETRAIN_EPOCHS=10
TRAIN_EPOCHS=100
LR=0.0001
DIFF_STEPS=100
GAMMA_INIT=0.1
# ============================================================

mkdir -p "$RESULTS_DIR"

TOTAL=${#DATASETS[@]}
TOTAL_RUNS=$((TOTAL * ${#SEEDS[@]}))
RUN_COUNT=0

echo "============================================================"
echo " Multi-seed xFMixAR: $TOTAL datasets × ${#SEEDS[@]} seeds = $TOTAL_RUNS runs"
echo "============================================================"

cd "$XFMIXAR_DIR"

for ds_config in "${DATASETS[@]}"; do
    parse_dataset "$ds_config"
    
    for SEED in "${SEEDS[@]}"; do
        RUN_COUNT=$((RUN_COUNT + 1))
        SETTING="${DS_NAME}_seed${SEED}"
        LOG_FILE="$SCRIPT_DIR/$RESULTS_DIR/${SETTING}.log"
        
        echo ""
        echo "[$RUN_COUNT/$TOTAL_RUNS] $DS_NAME seed=$SEED"
        echo "  Log: $LOG_FILE"
        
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
        
        echo "  ✅ Done: $SETTING"
    done
done

echo ""
echo "============================================================"
echo " ✅ Multi-seed xFMixAR complete: $TOTAL_RUNS runs"
echo " Results in: $RESULTS_DIR/"
echo "============================================================"
