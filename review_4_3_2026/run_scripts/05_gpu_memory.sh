#!/bin/bash
# ============================================================
# 05: GPU Memory & Runtime Profiling
# ============================================================
# Table 4 ใน paper มี memory แล้วสำหรับ 5 models
# Script นี้เพิ่ม models ที่ยังไม่มี: PatchTST, NBeats, etc.
#
# วิธีการ: รันแค่ 5 epochs แล้ววัด memory + speed
# ============================================================

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/../dataset_config.sh"

GPU_ID=0
XFMIXAR_DIR="../xFMixAR"
OUTPUT_DIR="../results/gpu_memory"
BATCH_SIZE=32      # ใช้ batch_size=32 เหมือน Table 4
SHORT_EPOCHS=5     # แค่ 5 epochs เพื่อวัด

mkdir -p "$OUTPUT_DIR"
cd "$XFMIXAR_DIR"

# Models ที่ต้องวัดเพิ่ม (ตรวจสอบว่า Table 4 มีอะไรแล้ว)
PROFILE_MODELS=("PatchTST" "NBeats" "Autoformer" "Informer" "SSSD" "TimeGrad")

# Datasets เหมือน Table 4: Exchange (7), Weather (21), Traffic (861)
PROFILE_DATASETS=(
    "Exchange|7|12|128|24|64|2|$BATCH_SIZE|M|custom"
    "weather|20|72|720|24|128|3|$BATCH_SIZE|M|custom"
    "traffic|861|48|96|24|256|4|$BATCH_SIZE|M|custom"
)

echo "============================================================"
echo " GPU Memory & Runtime Profiling"
echo "============================================================"

# Python profiling wrapper
cat > /tmp/gpu_profiler.py << 'PROFILER_EOF'
"""Inline GPU memory profiler — measures peak memory during training"""
import sys
import os
import time
import json
import torch

def profile_training(args_list):
    """Run short training and measure GPU memory"""
    # Import and parse args within the xFMixAR context
    sys.argv = ['main_ddpm.py'] + args_list
    
    # Reset GPU stats
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
    
    start_time = time.time()
    
    # Execute training
    exec(open('main_ddpm.py').read())
    
    end_time = time.time()
    
    # Collect stats
    if torch.cuda.is_available():
        peak_memory_gb = torch.cuda.max_memory_allocated() / (1024**3)
    else:
        peak_memory_gb = 0
    
    elapsed_hours = (end_time - start_time) / 3600
    
    return {
        'peak_memory_gb': round(peak_memory_gb, 3),
        'elapsed_hours': round(elapsed_hours, 4),
    }

if __name__ == '__main__':
    print(json.dumps(profile_training(sys.argv[1:])))
PROFILER_EOF

for ds_config in "${PROFILE_DATASETS[@]}"; do
    parse_dataset "$ds_config"
    
    for MODEL in "${PROFILE_MODELS[@]}"; do
        echo ""
        echo ">>> Profiling: $MODEL on $DS_NAME (batch=$BATCH_SIZE, ${SHORT_EPOCHS} epochs)"
        
        LOG_FILE="$SCRIPT_DIR/$OUTPUT_DIR/${MODEL}_${DS_NAME}_profile.log"
        
        # Pre-clear GPU
        python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
        
        # Run short training with profiling
        CUDA_VISIBLE_DEVICES=$GPU_ID python -c "
import sys, os, time, json, torch

# Reset GPU stats
if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    initial_mem = torch.cuda.memory_allocated() / (1024**3)

start_time = time.time()
os.system('''CUDA_VISIBLE_DEVICES=$GPU_ID python main_ddpm.py \
    --dataset_name $DS_NAME \
    --is_training 1 \
    --model $MODEL \
    --seq_len $SEQ_LEN \
    --label_len $LABEL_LEN \
    --pred_len $PRED_LEN \
    --num_vars $NUM_VARS \
    --features $FEATURES \
    --train_epochs $SHORT_EPOCHS \
    --learning_rate 0.001 \
    --batch_size $BATCH_SIZE \
    --stage_mode ONE \
    --seed 2021''')
end_time = time.time()

if torch.cuda.is_available():
    peak_mem = torch.cuda.max_memory_allocated() / (1024**3)
else:
    peak_mem = 0

elapsed = (end_time - start_time) / 3600
print(f'PROFILE_RESULT: model={\"$MODEL\"}, dataset={\"$DS_NAME\"}, peak_memory_gb={peak_mem:.3f}, time_hours={elapsed:.4f}')
" 2>&1 | tee "$LOG_FILE"
        
        echo "  ✅ $MODEL on $DS_NAME profiled"
    done
done

echo ""
echo "============================================================"
echo " ✅ GPU Profiling complete! Logs in: $OUTPUT_DIR/"
echo " ตรวจสอบ PROFILE_RESULT lines ใน log files"
echo "============================================================"
