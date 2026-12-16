#!/usr/bin/env bash
# Rotation control for the 295-map collection, GPU job: train the 295 maps rotated by one common rotation, then
# evaluate them with exactly the settings of the original run (PHQ-8, GAD-7, EQ-10; temperature 0.7;
# 10 administrations; same prompts and scoring).
#
#   env PARALLEL=3 bash $PVC/psychllm-scale/spin_gpu.sh     (one GPU, 6 CPUs, 48 GB)
#
# About 28 h of training (295 adapters at ~5.6 min) and ~23 h of generation with PARALLEL=3.
#
# Resumable: training skips finished adapters (--resume) and generation skips finished transcripts.
# Progress: $PVC/runs/logs_cogat_spin_*/STATUS.txt (evaluation) and $SPIN_OUT/train.log (training).
set -u
PVC="${PVC:-/scratch}"
REPO="$PVC/psychllm-scale"
cd "$REPO"
TERMS="$REPO/maps_cogat/final_terms.txt"
NII="$REPO/maps_cogat/nii"
SPIN_OUT="$REPO/spin_out"
ADAPTERS="$PVC/Lora_psychLLM_cogat_spin"
RUN="$PVC/runs/cogat_spin"

# 1. the rotation (deterministic, so rerunning gives the same index; --check-v3 confirms that the numpy copy of
#    load_target_map matches the training code, which needs the GPU environment)
python spin_rotation.py --nii-dir "$NII" --terms "$TERMS" --out "$SPIN_OUT" --check-v3 \
    || { echo "spin_rotation failed"; exit 1; }

# 2. training, identical to the cogat run apart from the rotation
python train_shard_spin.py --spin-index "$SPIN_OUT/spin_index.npy" \
    --variant llama --terms "$TERMS" --nii-dir "$NII" \
    --output-root "$ADAPTERS" \
    --corpus "$PVC/llm_generated_corpus.json" \
    --cache-folder "$PVC/tribe_cache" --resume 2>&1 | tee -a "$SPIN_OUT/train.log"

n=$(ls "$ADAPTERS"/adapter_v2_*/final/*/adapter_config.json 2>/dev/null | wc -l)
echo "[spin] $n adapters trained"
[ "$n" -ge 295 ] || { echo "[spin] training incomplete; resubmit to resume"; exit 1; }

# 3. evaluation: the same pipeline and settings as the cogat evaluation
env LABEL=cogat_spin TEMPS=0.7 REPS=10 SKIP_TRAIN_WIKITEXT=1 \
    ADAPTER_ROOT="$ADAPTERS" RUN="$RUN" MAPS_DIR="$NII" TERMS_FILE="$TERMS" \
    PARALLEL="${PARALLEL:-1}" bash run_pipeline.sh
