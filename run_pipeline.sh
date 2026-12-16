#!/usr/bin/env bash
# The evaluation pipeline on the cluster, in one pod and in order: generation
# of the questionnaire replies, item-score extraction, and the brain-behaviour
# RSA. Used for the 295-map collection and for the rotated maps; every path is
# overridable through the environment (ADAPTER_ROOT, RUN, MAPS_DIR, TERMS_FILE,
# TEMPS, REPS, INSTRUMENTS, LABEL).
#
# Every stage is resumable. If the pod dies, resubmit the same command: the
# evaluation skips cached transcripts and the analyses are cheap to redo.
#
# Usage, from inside the pod:
#     bash run_pipeline.sh
set -u

PVC="${PVC:-/scratch}"
REPO="$PVC/psychllm-scale"

# Everything below is overridable, so the same pipeline can be pointed at a
# different map set without editing the script.
ADAPTER_ROOT="${ADAPTER_ROOT:-$PVC/Lora_psychLLM_nq}"
RUN="${RUN:-$PVC/runs/nq_llama}"
MAPS_DIR="${MAPS_DIR:-$REPO/maps/nii}"
TERMS_FILE="${TERMS_FILE:-$REPO/maps/final_terms.txt}"
LABEL="${LABEL:-run}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOGDIR="$PVC/runs/logs_${LABEL}_$STAMP"
mkdir -p "$LOGDIR" "$RUN"

# Number of generation processes to run CONCURRENTLY on the one GPU.
# Generation is batch-1 autoregressive decoding, so it is memory-bandwidth
# bound, not compute bound: one process used 6.8 GB of 40 and held the card at
# 39% utilisation. Several processes on disjoint adapter sets fill the idle
# time. Outputs are unchanged: each process owns whole adapters, and seeding is
# per (temperature, replicate) within an adapter, so the transcripts are
# byte-identical to running them one after another.
# Memory: ~7 GB per process, so 4 fits in 40 GB with room to spare.
PARALLEL="${PARALLEL:-1}"

TEMPS="${TEMPS:-0.4 0.7 1.0}"
REPS="${REPS:-50}"
INSTRUMENTS="${INSTRUMENTS:-phq8 gad7 eq10}"

cd "$REPO"

# Refuse to write into a run directory that already holds a DIFFERENT study's
# transcripts. Resuming your own run is fine and expected; silently mixing two
# map sets into one output directory is not recoverable after the fact.
if [ -d "$RUN/transcripts" ] && [ -f "$RUN/.pipeline_label" ]; then
    prev="$(cat "$RUN/.pipeline_label")"
    if [ "$prev" != "$LABEL" ]; then
        echo "REFUSING: $RUN already holds transcripts from label '$prev', but"
        echo "this run is labelled '$LABEL'. Point RUN= somewhere else, or use"
        echo "the same label to resume."
        exit 1
    fi
fi
mkdir -p "$RUN"
echo "$LABEL" > "$RUN/.pipeline_label"

status() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOGDIR/STATUS.txt"; }

# Terms in the file are human-readable and may contain spaces ("decision
# making"), but adapters are named with train_shard.py's safe_name(): every
# non-alphanumeric character becomes an underscore. --maps and --map-names both
# take the ADAPTER names, and each must be a single argument, so build an array
# rather than splitting a string on whitespace.
safe_names () {   # safe_names <terms-file>
    sed 's/[^[:alnum:]]/_/g; s/^_*//; s/_*$//' "$1" | grep -v '^$'
}
mapfile -t SAFE_TERMS < <(safe_names "$TERMS_FILE")
status "${#SAFE_TERMS[@]} adapter names from $TERMS_FILE"

run_stage () {           # run_stage <name> <command...>
    local name="$1"; shift
    local log="$LOGDIR/$name.log"
    status "START  $name"
    if "$@" > "$log" 2>&1; then
        status "OK     $name"
        return 0
    else
        status "FAILED $name  (see $log)"
        return 1
    fi
}

status "pipeline: temps=[$TEMPS] reps=$REPS instruments=[$INSTRUMENTS]"
status "adapters=$ADAPTER_ROOT  maps=$MAPS_DIR  terms=$TERMS_FILE"
status "logs: $LOGDIR"

# ---------------------------------------------------------------- 1. generate
# GPU. 110 adapters x 3 temps x 50 reps x 25 items = 412,500 generations.
# Generation only; item scores are extracted in stage 2.
if [ "$PARALLEL" -le 1 ]; then
    run_stage 01_generate \
        python -m psychllm_eval_v3.run_eval \
            --adapter-dir "$ADAPTER_ROOT" \
            --instruments $INSTRUMENTS \
            --temperatures $TEMPS \
            --n-reps "$REPS" \
            --resume \
            --out "$RUN"
    GEN_OK=$?
else
    status "START  01_generate  ($PARALLEL concurrent processes)"
    # Disjoint adapter sets, round-robin so each worker gets a similar mix.
    pids=""
    for k in $(seq 0 $((PARALLEL - 1))); do
        SHARD=()
        for i in "${!SAFE_TERMS[@]}"; do
            [ $((i % PARALLEL)) -eq "$k" ] && SHARD+=("${SAFE_TERMS[$i]}")
        done
        [ ${#SHARD[@]} -eq 0 ] && continue
        python -m psychllm_eval_v3.run_eval \
            --adapter-dir "$ADAPTER_ROOT" \
            --instruments $INSTRUMENTS \
            --temperatures $TEMPS \
            --n-reps "$REPS" \
            --maps "${SHARD[@]}" \
            --resume \
            --out "$RUN" > "$LOGDIR/01_generate_w${k}.log" 2>&1 &
        pids="$pids $!"
        status "  worker $k: pid $!, ${#SHARD[@]} maps"
        sleep 20          # stagger the model loads off the same NFS mount
    done
    GEN_OK=0
    for p in $pids; do
        wait "$p" || GEN_OK=1
    done
    [ $GEN_OK -eq 0 ] && status "OK     01_generate" \
                      || status "FAILED 01_generate (see 01_generate_w*.log)"
fi

# ---------------------------------------------------- 2. item-score extraction
# CPU. Both scripts read the cached transcripts.
if [ $GEN_OK -eq 0 ]; then
    run_stage 02_quick_number_check \
        python psychllm_eval_v3/quick_number_check.py \
            --run-dir "$RUN" --instruments phq8 gad7

    run_stage 03_eq_quick_check \
        python psychllm_eval_v3/eq_quick_check.py --run-dir "$RUN"

    # ------------------------------------------------------------- 3. analyses
    # rsa_analysis.load_long already accepts quick_number_check's per_response.csv
    # directly: it falls back from `instrument_key` to `instrument` at line 261.
    # PHQ/GAD and EQ therefore keep their OWN files rather than being merged,
    # which is how these analyses have always been run.
    PHQGAD_LONG="$RUN/quick_number_check/per_response.csv"

    # rsa_analysis.py's --map-names DEFAULTS to the original 15-map list
    # (depression, alzheimer, anxiety, ... scrambled). Left alone it would
    # silently analyse only the handful of those that exist in this run, not
    # the 109 maps trained here. Pass the real list explicitly.
    #
    # The scrambled control is deliberately NOT included: rsa_analysis
    # reconstructs "scrambled" from combined_all_map with seed 42, whereas this
    # run's control is scrambled_combined_domains_map, derived from a different
    # source map. Including it would compare a control the script rebuilt
    # against one that was never trained. targets_only is the primary subset
    # regardless.
    status "RSA over ${#SAFE_TERMS[@]} maps"
    EQ_LONG="$(ls "$RUN"/eq_quick_check/*rsa*.csv 2>/dev/null | head -1)"

    for T in $TEMPS; do
        if [ -f "$PHQGAD_LONG" ]; then
            run_stage "05_rsa_phqgad_t${T}" \
                python psychllm_eval_v3/rsa_analysis.py \
                    --long "$PHQGAD_LONG" \
                    --maps-dir "$MAPS_DIR" \
                    --instruments phq8 gad7 \
                    --map-names "${SAFE_TERMS[@]}" \
                    --temperature "$T" \
                    --out "$RUN/rsa_phqgad_t${T}"
        else
            status "SKIP   rsa_phqgad_t${T}: $PHQGAD_LONG missing"
        fi

        if [ -n "$EQ_LONG" ] && [ -f "$EQ_LONG" ]; then
            run_stage "06_rsa_eq_t${T}" \
                python psychllm_eval_v3/rsa_analysis.py \
                    --long "$EQ_LONG" \
                    --maps-dir "$MAPS_DIR" \
                    --instruments eq10 \
                    --map-names "${SAFE_TERMS[@]}" \
                    --temperature "$T" \
                    --out "$RUN/rsa_eq_t${T}"
        else
            status "SKIP   rsa_eq_t${T}: no RSA csv under $RUN/eq_quick_check"
        fi
    done
else
    status "SKIP   scoring and analyses: generation did not finish"
fi

status "pipeline finished"
echo
echo "=== summary ==="
cat "$LOGDIR/STATUS.txt"
echo
echo "adapters (llama):    $(ls $PVC/Lora_psychLLM_nq/adapter_v2_*/final/*/adapter_config.json 2>/dev/null | wc -l)"
echo "transcripts:         $(find $RUN/transcripts -name '*.json' 2>/dev/null | wc -l)"
