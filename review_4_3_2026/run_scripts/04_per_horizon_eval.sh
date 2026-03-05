#!/bin/bash
# ============================================================
# 04: Per-Horizon Error Propagation Analysis
# ============================================================
# รัน test-only เพื่อวัด per-step MSE
# ต้อง train เสร็จก่อน (Day 1-2) ถึงจะมี checkpoint
# ============================================================

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/../dataset_config.sh"

GPU_ID=0
XFMIXAR_DIR="../xFMixAR"
OUTPUT_DIR="../results/per_horizon"

mkdir -p "$OUTPUT_DIR"
cd "$XFMIXAR_DIR"

# Models to evaluate per-horizon
EVAL_MODELS=("DDPM" "DLinear" "PatchTST")

# Representative datasets (3 ตัว)
EVAL_DATASETS=(
    "weather|20|72|720|24|128|3|32|M|custom"
    "ETTh1|7|24|168|24|64|2|64|M|ETTh1"
    "Exchange|7|12|128|24|64|2|64|M|custom"
)

echo "============================================================"
echo " Per-Horizon Error Propagation Analysis"
echo "============================================================"

for ds_config in "${EVAL_DATASETS[@]}"; do
    parse_dataset "$ds_config"
    
    for MODEL in "${EVAL_MODELS[@]}"; do
        echo ""
        echo ">>> $MODEL on $DS_NAME"
        
        CUDA_VISIBLE_DEVICES=$GPU_ID python per_horizon_eval.py \
            --dataset_name "$DS_NAME" \
            --model "$MODEL" \
            --seq_len "$SEQ_LEN" \
            --label_len "$LABEL_LEN" \
            --pred_len "$PRED_LEN" \
            --num_vars "$NUM_VARS" \
            --features "$FEATURES" \
            --batch_size "$BATCH_SIZE" \
            --xlstm_hidden "$XLSTM_HIDDEN" \
            --xlstm_layers "$XLSTM_LAYERS" \
            --sample_times 5 \
            --seed 2021 \
            --output_dir "$SCRIPT_DIR/$OUTPUT_DIR" \
            2>&1 | tee "$SCRIPT_DIR/$OUTPUT_DIR/${MODEL}_${DS_NAME}.log"
        
        echo "  ✅ $MODEL on $DS_NAME done"
    done
done

echo ""
echo "✅ Per-horizon analysis complete! Results in: $OUTPUT_DIR/"
