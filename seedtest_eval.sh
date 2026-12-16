#!/usr/bin/env bash
# Evaluate the five identically-trained depression adapters.
set -u
PVC="${PVC:-/scratch}"
cd "$PVC/psychllm-scale"
for S in 1 2 3 4 5; do
    echo "=== seed $S ==="
    python -m psychllm_eval_v3.run_eval \
        --adapter-dir "$PVC/Lora_seedtest_$S" \
        --instruments phq8 --temperatures 0.7 --n-reps 10 \
        --resume \
        --out "$PVC/runs/seedtest_$S"
done
