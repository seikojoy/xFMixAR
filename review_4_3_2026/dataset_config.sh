#!/bin/bash
# ============================================================
# Dataset Configuration for Reviewer 3 Experiments
# ============================================================
# ปรับ PRED_LEN ตาม paper ของคุณ — ตรวจสอบให้ตรงกับ Table 2
# (default 168 ตาม code, แก้ตาม dataset จริงที่คุณใช้)
# ============================================================

# Format: DATASET_NAME|NUM_VARS|PRED_LEN|SEQ_LEN|LABEL_LEN|XLSTM_HIDDEN|XLSTM_LAYERS|BATCH_SIZE|FEATURES|DATA_TYPE
# DATA_TYPE: caiso/custom/ETTh1/ETTm1/wind etc.

DATASETS=(
    "weather|20|72|720|24|128|3|32|M|custom"
    "ETTm1|7|24|96|24|64|2|64|M|ETTm1"
    "wind|7|48|256|24|64|2|64|M|wind"
    "traffic|861|48|96|24|256|4|8|M|custom"
    "ECL|320|24|168|24|128|3|16|M|custom"
    "ETTh1|7|24|168|24|64|2|64|M|ETTh1"
    "Exchange|7|12|128|24|64|2|64|M|custom"
)

# ============================================================
# ค่าจาก TimeDiff SEQUENCE_LENGTHS + num_vars จาก CSV จริง
# caiso:    SKIP (CSV format ไม่ compatible กับ code)
# weather:  seq=720, pred=72,  label=24, num_vars=20 (จาก CSV)
# ETTm1:    seq=96,  pred=24,  label=24, num_vars=7
# wind:     seq=256, pred=48,  label=24, num_vars=7
# traffic:  seq=96,  pred=48,  label=24, num_vars=861
# ECL:      seq=168, pred=24,  label=24, num_vars=320 (จาก CSV: cols 0-319)
# ETTh1:    seq=168, pred=24,  label=24, num_vars=7
# Exchange: seq=128, pred=12,  label=24, num_vars=7
# ============================================================

SEEDS=(2021 2022 2023 2024 2025)

# Representative datasets for refinement ablation (3 datasets เพื่อประหยัดเวลา)
ABLATION_DATASETS=(
    "weather|20|72|720|24|128|3|32|M|custom"
    "ETTh1|7|24|168|24|64|2|64|M|ETTh1"
    "Exchange|7|12|128|24|64|2|64|M|custom"
)

# Baselines to run with multi-seed (2 ตัวตามที่ตกลง)
BASELINES=("DLinear" "PatchTST")

parse_dataset() {
    IFS='|' read -r DS_NAME NUM_VARS PRED_LEN SEQ_LEN LABEL_LEN XLSTM_HIDDEN XLSTM_LAYERS BATCH_SIZE FEATURES DATA_TYPE <<< "$1"
}
