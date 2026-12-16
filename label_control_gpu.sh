#!/usr/bin/env bash
# Label-semantics control for Fig. 4: label embeddings on the GPU, then the partial Mantel test.
# Two models (base and instruction-tuned) x two label versions (the Cognitive Atlas term; the word
# NeuroQuery built the map from). The paper reports the base model; see rsa_label_control.py.
#
# Run on a GPU node:   bash label_control_gpu.sh
#
# Minutes of GPU time (about 290 short labels per model) and a few minutes of CPU for the permutations.
# Output: $PVC/runs/rsa_label_control/label_control.csv, label_control.{svg,png}, label_control.log
set -u
PVC="${PVC:-/scratch}"
cd "$PVC/psychllm-scale" || exit 1
OUT="$PVC/runs/rsa_label_control"
NQA="${NQA:-neuroquery_cache/neuroquery_model/vocabulary.csv_voc_mapping_identity.json}"
mkdir -p "$OUT"

for M in meta-llama/Llama-3.2-3B meta-llama/Llama-3.2-3B-Instruct; do
  for L in cogat neuroquery; do
    python rsa_label_control.py embed --terms maps_cogat/final_terms.txt \
      --names-from spin_out/patterns.npz --model "$M" --labels "$L" \
      --nq-aliases "$NQA" --out "$OUT" 2>&1 | tee -a "$OUT/label_control.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "[label] embed failed: $M $L"; exit 1; }
  done
done

python rsa_label_control.py test --run "$PVC/runs/cogat_llama" \
  --patterns spin_out/patterns.npz --out "$OUT" 2>&1 | tee -a "$OUT/label_control.log"
exit "${PIPESTATUS[0]}"
