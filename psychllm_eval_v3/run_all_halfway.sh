#!/usr/bin/env bash
# Everything after the halfway run, for
#   halfway   /mnt/g/Lora_psychLLM/runs/halfway_2026-08-18
#   final PHQ/GAD  /mnt/g/Lora_psychLLM/runs/2026-07-22
#   final EQ-10    /mnt/g/Lora_psychLLM/runs/2026-08-05
#
# Stages the halfway transcripts with the unadapted-LLM and extracts item
# scores, which rsa_stepwise.py reads (--halfway-long). Run from the
# directory holding stage_with_base.py and the quick-check scripts. Stop at the
# first failure.
set -euo pipefail

HALF=/mnt/g/Lora_psychLLM/runs/halfway_2026-08-18
FIN_NUM=/mnt/g/Lora_psychLLM/runs/2026-07-22          # PHQ-8 + GAD-7 finals
FIN_EQ=/mnt/g/Lora_psychLLM/runs/2026-08-05           # EQ-10 finals
STAGED=/mnt/g/Lora_psychLLM/runs/halfway_2026-08-18_staged

# ---------------------------------------------------------------- 1. staging
# The halfway run has no baseline of its own (the base model does not depend on
# the checkpoint), so symlink one in from each finals run before the quick
# checks, which all look for `base` in the same directory.
python stage_with_base.py \
    --halfway-run "$HALF" \
    --base-from   "$FIN_NUM" "$FIN_EQ" \
    --out "$STAGED" --force

# ------------------------------------------------- 2. the usual quick checks
python quick_number_check.py --run-dir "$STAGED" --instruments phq8 gad7
python eq_quick_check.py     --run-dir "$STAGED" --baseline base

echo
echo "Item scores:"
echo "  $STAGED/quick_number_check/per_response.csv   PHQ-8 and GAD-7"
echo "  $STAGED/eq_quick_check/                       EQ-10"
