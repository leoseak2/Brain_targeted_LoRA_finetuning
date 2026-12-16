#!/usr/bin/env bash
# Token-probability readout of PHQ-8, GAD-7 and EQ-10 (questionnaire_logprob.py) for the cluster
# adapters: both independently trained instances of the 295-map collection (runs 1 and 2) and the
# five depression seed adapters, then the date check on the base model for the dates the
# questionnaire runs of the 295-map collection used. One GPU, one process.
#
#   bash $PVC/psychllm-scale/logprob_gpu.sh     (one GPU, 4 CPUs, 32 GB)
#
# Resumable: rerun the same command; finished conditions are skipped (--resume).
# Progress: cat $PVC/runs/logprob/STATUS (per-adapter lines in <step>.log).
set -u
PVC="${PVC:-/scratch}"; REPO="${REPO:-$PVC/psychllm-scale}"
OUT="${OUT:-$PVC/runs/logprob}"
mkdir -p "$OUT"; cd "$REPO"
status() { echo "$(date '+%a %H:%M') $*" | tee -a "$OUT/STATUS"; }
step() {    # step <name> <questionnaire_logprob.py arguments...>
  local name="$1"; shift
  status "START $name"
  python questionnaire_logprob.py "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  if grep -q "\[ABORT\]" "$OUT/$name.log"; then
    status "ABORT $name: base drift (see $name.log)"; exit 1
  fi
  [ $rc -eq 0 ] && status "OK $name ($(grep -c '^  \[' "$OUT/$name.log") conditions this session)" \
                || status "FAILED $name (see $name.log)"
}

step cogat_i1 score --adapter-dir "$PVC/Lora_psychLLM_cogat" --out "$OUT/cogat_i1" --resume
step cogat_i2 score --adapter-dir "$PVC/Lora_psychLLM_cogat_i2" --out "$OUT/cogat_i2" --resume
for S in 1 2 3 4 5; do
  if [ -d "$PVC/Lora_seedtest_$S" ]; then
    step "seedtest_$S" score --adapter-dir "$PVC/Lora_seedtest_$S" --out "$OUT/seedtest_$S" --resume
  else
    status "SKIP seedtest_$S: $PVC/Lora_seedtest_$S not found"
  fi
done
step date_check date-check --dates-from "$PVC/runs/cogat_llama" "$PVC/runs/cogat_llama_i2" \
    --out "$OUT/date_check"
status "ALL DONE"
