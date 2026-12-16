#!/usr/bin/env bash
# Rotation control for the nine predefined maps, on the cluster (one A100 GPU).
#
# Inputs in spin9_inputs/ (from the workstation run, unchanged):
#   nii/<map>.nii.gz                the nine maps the original adapters were trained on (~/Projects/psycLLM)
#   real1/logprob_items.csv         token-probability scores of the original nine at every checkpoint (runs/logprob/main)
#   real1/<map>_training_log.json   their training logs (fit at every step)
#
# Steps (all resumable; resubmit the same command):
#   1. rotations 0-4 of the nine maps by spin_rotation.py's rule (spin_multi.py);
#   2. REAL2=1: a second, independently trained instance of the nine real maps (train_shard.py, unchanged), the
#      ceiling, trained on the same hardware as the rotated adapters;
#   3. for each rotation in ROTATIONS: the nine rotated maps trained (train_shard_spin.py, unchanged);
#   4. token probabilities at every checkpoint and final adapter (questionnaire_logprob.py, unchanged);
#   5. analyse_spin_multi.py (CPU, seconds), twice: original nine as the reference with the cluster instance as the
#      ceiling, and the other way round.
#
#   env ROTATIONS=0,1,2,3,4 bash $PVC/psychllm-scale/spin9_gpu.sh     (one GPU, 6 CPUs, 48 GB)
#   cat $PVC/runs/spin9/STATUS ; results in $PVC/runs/spin9/results*/
#
# Time: 9 adapters x 5.6 min = ~50 min per adapter set, ~10 min to score each set at every checkpoint; with
# REAL2=1 and five rotations, about 6 h. ROTATIONS is comma-separated.
set -u
PVC="${PVC:-/scratch}"
REPO="$PVC/psychllm-scale"
cd "$REPO" || exit 1
IN="$REPO/spin9_inputs"
NII="$IN/nii"
ROT="$REPO/spin9_multi"
LOG="$PVC/runs/spin9"
SCORES="$PVC/runs/logprob"
CORPUS="$PVC/llm_generated_corpus.json"
CACHE="$PVC/tribe_cache"
ROTATIONS="$(echo "${ROTATIONS:-0,1,2,3,4}" | tr ',' ' ')"
REAL2="${REAL2:-1}"
MAPS="depression anxiety cognition language manipulation memory reward vision combined_domains_map"
mkdir -p "$LOG" "$SCORES"
status() { echo "$(date '+%a %d %b %H:%M') $*" | tee -a "$LOG/STATUS"; }

for m in $MAPS; do [ -f "$NII/$m.nii.gz" ] || { status "STOP: $NII/$m.nii.gz not found"; exit 1; }; done
[ -f "$CORPUS" ] || { status "STOP: $CORPUS not found"; exit 1; }

score() {   # score <label> <adapter dir>
  status "START score $1"
  python questionnaire_logprob.py score --adapter-dir "$2" --checkpoints all --out "$SCORES/$1" --resume \
      > "$LOG/score_$1.log" 2>&1
  local rc=$?
  if grep -q "\[ABORT\]" "$LOG/score_$1.log"; then status "ABORT score $1: base drift"; exit 1; fi
  [ $rc -eq 0 ] && status "OK score $1" || { status "FAILED score $1 (see score_$1.log)"; exit 1; }
}
train() {   # train <label> <output root> [--spin-index IDX]
  local label="$1" root="$2"; shift 2
  local n=$(ls "$root"/adapter_v2_*/final/*/adapter_config.json 2>/dev/null | wc -l)
  [ "$n" -ge 9 ] && return 0
  status "START train $label ($n/9 done)"
  if [ $# -gt 0 ]; then
    python train_shard_spin.py "$@" --variant llama --terms "$ROT/terms.txt" --nii-dir "$NII" --output-root "$root" \
        --corpus "$CORPUS" --cache-folder "$CACHE" --resume >> "$LOG/train_$label.log" 2>&1
  else
    python train_shard.py --variant llama --terms "$ROT/terms.txt" --nii-dir "$NII" --output-root "$root" \
        --corpus "$CORPUS" --cache-folder "$CACHE" --resume >> "$LOG/train_$label.log" 2>&1
  fi
  n=$(ls "$root"/adapter_v2_*/final/*/adapter_config.json 2>/dev/null | wc -l)
  [ "$n" -ge 9 ] || { status "FAILED train $label: $n/9 (see train_$label.log); resubmit to resume"; exit 1; }
  status "OK train $label: $n adapters"
}

# 1. rotations
if [ ! -f "$ROT/rotations.csv" ]; then
  status "START rotations"
  python spin_multi.py --nii-dir "$NII" --maps $MAPS --rotations 0 1 2 3 4 --check-v3 --out "$ROT" \
      > "$LOG/rotations.log" 2>&1 && status "OK rotations" || { status "FAILED rotations (see rotations.log)"; exit 1; }
fi

# 2. second instance of the real maps
if [ "$REAL2" = "1" ]; then
  train real2 "$PVC/Lora_nine_real2"
  [ -f "$SCORES/nine_real2/logprob_items.csv" ] || score nine_real2 "$PVC/Lora_nine_real2"
fi

# 3-4. rotations
RS=(); RA=(); RL=()
for K in $ROTATIONS; do
  train "rot_$K" "$PVC/Lora_nine_spin_r$K" --spin-index "$ROT/rot_$K/spin_index.npy"
  [ -f "$SCORES/nine_spin_r$K/logprob_items.csv" ] || score "nine_spin_r$K" "$PVC/Lora_nine_spin_r$K"
  RS+=("$SCORES/nine_spin_r$K/logprob_items.csv"); RA+=("$PVC/Lora_nine_spin_r$K"); RL+=("rot_$K")
done

# 5. analysis
if [ "$REAL2" = "1" ] || [ -f "$SCORES/nine_real2/logprob_items.csv" ]; then
  python analyse_spin_multi.py --patterns "$ROT/patterns.npz" \
      --real-scores "$IN/real1/logprob_items.csv" --real-adapters "$IN/real1" \
      --real2-scores "$SCORES/nine_real2/logprob_items.csv" --real2-adapters "$PVC/Lora_nine_real2" \
      --rotated-scores "${RS[@]}" --rotated-adapters "${RA[@]}" --rotation-labels "${RL[@]}" \
      --out "$LOG/results" > "$LOG/results.txt" 2>&1 && status "OK analysis: $LOG/results.txt" \
      || status "FAILED analysis (see results.txt)"
  python analyse_spin_multi.py --patterns "$ROT/patterns.npz" \
      --real-scores "$SCORES/nine_real2/logprob_items.csv" --real-adapters "$PVC/Lora_nine_real2" \
      --real2-scores "$IN/real1/logprob_items.csv" --real2-adapters "$IN/real1" \
      --rotated-scores "${RS[@]}" --rotated-adapters "${RA[@]}" --rotation-labels "${RL[@]}" \
      --out "$LOG/results_cluster_ref" > "$LOG/results_cluster_ref.txt" 2>&1 \
      && status "OK analysis, cluster instance as reference: $LOG/results_cluster_ref.txt" \
      || status "FAILED analysis, cluster reference (see results_cluster_ref.txt)"
fi
status "ALL DONE (rotations: $ROTATIONS; real2: $REAL2)"
