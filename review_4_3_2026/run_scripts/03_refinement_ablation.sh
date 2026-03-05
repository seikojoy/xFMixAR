#!/bin/bash
# ============================================================
# 03: Refinement Ablation (MLP / MC Dropout / Quantile)
# ============================================================
# เปรียบเทียบ diffusion กับ refinement alternatives
# รันบน 3 representative datasets: Weather, ETTh1, Exchange
# ============================================================
# 
# ก่อนรัน: copy ไฟล์เหล่านี้ไปที่ xFMixAR/
#   cp code_mods/refinement_ablation.py  xFMixAR/models_diffusion/
#   cp code_mods/exp_refinement.py       xFMixAR/exp/
#   cp code_mods/main_refinement.py      xFMixAR/
# ============================================================

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/../dataset_config.sh"

GPU_ID=0
XFMIXAR_DIR="../xFMixAR"
RESULTS_DIR="../results/refinement_ablation"
PRETRAIN_EPOCHS=10
TRAIN_EPOCHS=100
LR=0.0001
SEED=2021

mkdir -p "$RESULTS_DIR"

REFINEMENT_MODELS=("MLPRefinement" "MCDropout" "QuantileRegression")

cd "$XFMIXAR_DIR"

echo "============================================================"
echo " Refinement Ablation: 3 models × 3 datasets = 9 runs"
echo "============================================================"

RUN_COUNT=0
TOTAL=9

for MODEL in "${REFINEMENT_MODELS[@]}"; do
    for ds_config in "${ABLATION_DATASETS[@]}"; do
        parse_dataset "$ds_config"
        RUN_COUNT=$((RUN_COUNT + 1))
        
        SETTING="${MODEL}_${DS_NAME}"
        LOG_FILE="$SCRIPT_DIR/$RESULTS_DIR/${SETTING}.log"
        
        echo ""
        echo "[$RUN_COUNT/$TOTAL] $MODEL on $DS_NAME"
        
        CUDA_VISIBLE_DEVICES=$GPU_ID python main_refinement.py \
            --dataset_name "$DS_NAME" \
            --is_training 1 \
            --model "$MODEL" \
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
            --seed "$SEED" \
            --sample_times 5 \
            2>&1 | tee "$LOG_FILE"
        
        echo "  ✅ $SETTING done"
    done
done

echo ""
echo "============================================================"
echo " ✅ Refinement Ablation complete! ($TOTAL runs)"
echo " Results in: $RESULTS_DIR/"
echo "============================================================"
