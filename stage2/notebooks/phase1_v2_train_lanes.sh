#!/bin/bash
# Phase 1 v2: the four trainings of notebook section 5 in two parallel lanes on one A100
# (one process used ~48 % of the GPU). Command per training is the notebook's, unchanged.
# Lane 1: E0p_qwen -> E0p_ministral ; lane 2: E1_qwen -> E1_ministral.
set -u
TB=/content/repo/task1_training_baselines
S=/content/drive/MyDrive/CLEF_2026_stage2
OUT=$S/phase1_v2
TIMES=$OUT/env/train_times_lanes.txt
lane() {
  local run=$1 file=$2
  for m in qwen ministral; do
    if [ $m = qwen ]; then name=Qwen/Qwen2.5-3B-Instruct; prec=--no-bf16
    else name=mistralai/Ministral-3-3B-Instruct-2512; prec=--bf16; fi
    d=$OUT/adapters/${run}_$m
    if [ -f "$d/final_adapter/adapter_model.safetensors" ]; then echo "skip $d" >> "$TIMES"; continue; fi
    mkdir -p "$d"
    t0=$(date +%s)
    echo "$(date -u +%FT%TZ) start ${run}_$m" >> "$TIMES"
    (cd "$TB" && python train_qwen_lora.py --train-file "$file" --output-dir "$d" --model-name $name $prec) > "$d/train_log.txt" 2>&1
    rc=$?
    echo "$(date -u +%FT%TZ) end ${run}_$m rc=$rc min=$(( ($(date +%s) - t0) / 60 ))" >> "$TIMES"
  done
}
lane E0p "$S/inputs/public_task1_train.jsonl" &
lane E1 "$S/inputs/public_task1_train_clean.jsonl" &
wait
echo "$(date -u +%FT%TZ) ALL_DONE" >> "$TIMES"
