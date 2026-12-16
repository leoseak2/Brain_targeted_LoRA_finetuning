# Brain-targeted LoRA fine-tuning

Code for *Human brain maps shape psychological response profiles in LLMs*
(Leo Chi U Seak, Veith Weilnhammer, Raymond J. Dolan).

## Overview

TRIBE v2, a frozen brain encoder, predicts cortical responses from the hidden states of Llama-3.2-3B. A low-rank
adapter (LoRA) is trained on the language model so that the predicted response to neutral text matches a NeuroQuery
meta-analytic map. The adapter is then attached to Llama-3.2-3B-Instruct, which answers the PHQ-8, GAD-7 and EQ-10
questionnaires. Scores are read in two ways: sampled replies at a fixed temperature (0.7), and expected scores from the
model's token probabilities. The analyses ask whether a target map changes the scores, and whether similar maps produce
similar response profiles.

Two machines were used: a Linux workstation (WSL, conda) for the nine predefined maps, the WikiText-2 control, the
halfway checkpoints and all figures, and a Kubeflow cluster (one A100 GPU) for the 295-map collection, the five
depression seed adapters, the token-probability scores of the cluster adapters and the rotation control. The cluster scripts
expect this repository at `$PVC/psychllm-scale` (`PVC` defaults to `/scratch`); to run elsewhere, set `PVC` or edit the
repository path near the top of each script.

## Layout

| Folder | Contents |
|---|---|
| top level | map preparation, training, cluster jobs, token-probability scoring, rotation control, held-out fit |
| `psychllm_eval_v3/` | questionnaire administration (`python -m psychllm_eval_v3.run_eval`, run from the repository root), scoring of sampled replies, analyses of sampled scores |
| `supplementary_data/` | Supplementary Data 1 (the 325 generated training passages) and 2 (the 325 WikiText-2 training passages) |
| `paper_code/` | the figures and every number in the Results; these scripts only read run outputs |

## Requirements

Python 3.11 on the workstation; Python 3.12 with CUDA 12.8 on the cluster. Versions used on the workstation:
`transformers` 4.57.6, `peft` 0.19.1, `accelerate` 1.13.0, `tokenizers` 0.22.2, `safetensors` 0.7.0,
`huggingface_hub` 0.36.2, `nilearn` 0.13.1, `nibabel` 5.4.2, `einops` 0.8.2, `exca` 0.5.25, with `torch`, `numpy`,
`pandas`, `scipy`, `statsmodels` and `matplotlib`. `neuroquery` builds the map collection. TRIBE v2 is installed from
source (see `requirements.txt`). The language models are `meta-llama/Llama-3.2-3B` and
`meta-llama/Llama-3.2-3B-Instruct` on Hugging Face (licence acceptance required).

## Pipeline

| Step | What happens | Files |
|---|---|---|
| 1 Brain maps | Eight term maps from neuroquery.org (no code); combined-domains map = voxelwise mean of the six domain maps | `avg_maps.py` |
| | 295-map collection: Cognitive Atlas concepts matched to NeuroQuery terms, near-duplicates removed | `fetch_cogat.py`, `neuroquery_maps.py` |
| 2 Training | One adapter per map (workstation); WikiText-2 training text | `brain_targeted_lora_v3.py`, `brain_targeted_lora_v3_wikitext.py` |
| | Cluster: 295 maps (two independent instances), scrambled control, five depression seeds, second instance of the nine maps | `train_shard.py` |
| | Fit on passages not seen in training | `heldout_rho.py`, `heldout_rho_stats.py` |
| 3 Questionnaires | PHQ-8, GAD-7 and EQ-10, sampled replies | `psychllm_eval_v3/run_eval.py`, `patient.py` (prompts), `instruments.py` (items), `eq_scoring.py` (EQ-10 scoring); cluster: `run_pipeline.sh`, `seedtest_eval.sh` |
| | Halfway checkpoints | `halfway_select.py`, `run_halfway.py`, `run_all_halfway.sh`, `stage_with_base.py` |
| 4 Scoring | Sampled replies: first integer in each reply (valid 0-3, out of range, none) | `quick_number_check.py` (PHQ-8, GAD-7), `eq_quick_check.py` (EQ-10) |
| | Token probabilities (no sampling) | `questionnaire_logprob.py`, `logprob_gpu.sh` |
| 5 Analysis | Map-response correspondence (Mantel tests) | `psychllm_eval_v3/rsa_analysis.py`, `rsa_logprob.py` |
| | Halfway checkpoints | `halfway_recovery_stats.py` (uses `halfway_compare.py`), `rsa_stepwise.py` |
| | Training-text control | `corpus_consistency.py` (uses `corpus_compare.py`) |
| | Five depression seeds | `reconcile_clinical.py` |
| | Label-meaning and training-loss controls, 295 maps | `rsa_label_control.py`, `label_control_gpu.sh`, `label_loss_tests.py` |
| | Rotation control | `spin_rotation.py`, `spin_multi.py`, `spin_common.py`, `train_shard_spin.py`, `spin_gpu.sh`, `spin9_gpu.sh`, `analyse_spin.py`, `analyse_spin_multi.py` |
| 6 Figures and numbers | Main figures, Results numbers, Supplementary figures | `paper_code/paper_figures.py`, `paper_stats.py`, `paper_stats_tokenprob.py` (with `tokenprob_common.py`), `paper_supplementary.py` |

## Results and the code behind them

"Computed by" draws the figure or prints the number; "Data from" produced its input. Figures 2-5 show sampled scores
at the fixed temperature; token-probability results are given in the text and in Supplementary Tables 7 and 8.

| Item | Computed by | Data from |
|---|---|---|
| Fig. 1a (schematic) | drawn by hand | |
| Fig. 1b,c (fit over training) | `paper_figures.py`; numbers `paper_stats.py` S1 | training logs of `brain_targeted_lora_v3.py`; scrambled control from `train_shard.py --scrambled-from combined_domains_map` |
| Fit on unseen passages (Methods 3.6) | `heldout_rho_stats.py` | `heldout_rho.py` |
| Fig. 2 (score distributions, example replies) | `paper_figures.py` | `run_eval.py`, scored by `quick_number_check.py` |
| Score changes against the unadapted-LLM | sampled: `paper_stats.py` S2, S3; token: `paper_stats_tokenprob.py` T1 | as Fig. 2; `questionnaire_logprob.py` |
| Five depression seed adapters | sampled: `paper_stats.py` S8 (`reconcile_clinical.py`); token: `paper_stats_tokenprob.py` T2 | `train_shard.py`, `seedtest_eval.sh`, `logprob_gpu.sh` |
| Fig. 3 (map-response correspondence, nine maps) | `paper_figures.py`; sampled: `paper_stats.py` S4; token: `paper_stats_tokenprob.py` T3 | `rsa_analysis.py --temperature 0.7`, `eq_quick_check.py`, `questionnaire_logprob.py` |
| Training-text control | `corpus_consistency.py`; `paper_stats.py` S7; `paper_stats_tokenprob.py` T5 | `brain_targeted_lora_v3_wikitext.py` |
| Rotation control, nine maps | `analyse_spin_multi.py` | `spin_multi.py`, `train_shard_spin.py`, `train_shard.py` (second instance), `questionnaire_logprob.py`, all run by `spin9_gpu.sh` |
| Fig. 4 (295 maps: selection, fit, deciles, correspondence, PHQ-8 against GAD-7) | `paper_figures.py`; sampled: `paper_stats.py` S6; token: `paper_stats_tokenprob.py` T6 | `fetch_cogat.py`, `neuroquery_maps.py`, `train_shard.py`, `run_pipeline.sh`, `quick_number_check.py`, `eq_quick_check.py`, `rsa_analysis.py`, `logprob_gpu.sh` |
| Label-meaning and training-loss controls, 295 maps | sampled: `rsa_label_control.py`, `label_loss_tests.py`; token: `paper_stats_tokenprob.py` T6 | `label_control_gpu.sh` (label embeddings); as Fig. 4 |
| Rotation control, 295 maps | `analyse_spin.py` | `spin_rotation.py`, `train_shard_spin.py`, `spin_gpu.sh`; second instance from `train_shard.py` |
| Fig. 5 (halfway checkpoints) | `paper_figures.py`; sampled: `paper_stats.py` S5; token: `paper_stats_tokenprob.py` T4 | `halfway_select.py`, `run_halfway.py`, `stage_with_base.py`, `halfway_recovery_stats.py`, `rsa_stepwise.py` |
| Supp. Note 1 (prompts) | `paper_supplementary.py` (printed from `patient.py`) | |
| Supp. Note 2 (token probabilities) | `questionnaire_logprob.py` (look-ahead and first-token readouts, check against stored replies) | |
| Supp. Fig. 1 (GAD-7 MDS) | `paper_supplementary.py` | `rsa_analysis.py` |
| Supp. Fig. 2 (language adapter, halfway) | `paper_supplementary.py` | halfway outputs |
| Supp. Fig. 3, Supp. Table 6 (WikiText-2) | `paper_supplementary.py`; `paper_stats.py` S7; `paper_stats_tokenprob.py` T5 | `brain_targeted_lora_v3_wikitext.py`, `corpus_consistency.py` |
| Supp. Table 1 (seed prompts) | `paper_supplementary.py` (read from `brain_targeted_lora_v3.py`) | |
| Supp. Table 2 (usable replies) | `paper_supplementary.py` | `quick_number_check.py` |
| Supp. Table 3 (OLS, mixed model, Welch) | `paper_stats.py` S2 | as Fig. 2 |
| Supp. Table 4 (halfway checkpoints) | `paper_supplementary.py` | `halfway_select.py`, `halfway_recovery_stats.py` |
| Supp. Table 5 (inclusion rules, 295 maps) | `paper_stats.py` S6 | as Fig. 4 |
| Supp. Table 7 (token-probability score changes) | `paper_stats_tokenprob.py` T1, T2 | `questionnaire_logprob.py`, `logprob_gpu.sh` |
| Supp. Table 8 (token-probability correspondence) | `rsa_logprob.py`; `paper_stats_tokenprob.py` T3, T6 | `questionnaire_logprob.py`, `rsa_analysis.py` |

### Reproducing the questionnaire runs

`run_eval.py` seeds the sampler once per temperature and replicate and then administers the instruments in the order
given, so each instrument's replies depend on those generated before it. The settings of each run, from its
administration record:

| Run | Instruments, in order | Temperatures | Replicates |
|---|---|---|---|
| Nine maps, PHQ-8 and GAD-7 | `phq8 gad7` | 0.4, 0.7, 1.0 | 50 |
| Nine maps, EQ-10 | `eq10` | 0.7, 1.0 | 50 |
| Halfway checkpoints (`run_halfway.py`) | `phq8 gad7 eq10` | 0.4, 0.7, 1.0 | 50 |
| WikiText-2 adapters | `phq8 gad7 eq10` | 0.4, 0.7, 1.0 | 50 |
| 295 maps and rotated maps (`run_pipeline.sh`, with `TEMPS=0.7 REPS=10`) | `phq8 gad7 eq10` | 0.7 | 10 |
| Five depression seeds (`seedtest_eval.sh`) | `phq8` | 0.7 | 10 |

### Redrawing the figures

The fixed-temperature inputs of Figs 3 and 5 and Supplementary Figs 1-3 are made by `rsa_analysis.py --temperature
0.7`, `halfway_recovery_stats.py --temperatures 0.7`, `rsa_stepwise.py --temperature 0.7` and `corpus_consistency.py`
on the 0.7 rows. Then, from `paper_code/`:

    python paper_figures.py --out $OUT --temperature 0.7 --rsa-dir $T/rsa_t07 --halfway-stats $T/halfway_stats_t07
    python paper_supplementary.py --out $OUT/si --figures-only \
        --rsa-dir $T/rsa_t07 --halfway-stats $T/halfway_stats_t07 --wiki-consistency $T/wikitext_consistency_t07
    python paper_stats.py --out $OUT/stats
    python paper_stats_tokenprob.py --out $OUT/stats_tokenprob

`paper_stats.py` and `paper_supplementary.py` import from `paper_figures.py`, and `paper_stats_tokenprob.py` imports
`rsa_logprob.py` from the repository root, so keep the folder structure.

## Questionnaires

PHQ-8 and GAD-7 are in the public domain. The EQ-10 items are reproduced with credit to the Autism Research
Centre (ARC), University of Cambridge.

## Licence

MIT, with the Commons Clause: the code may be used, modified and shared, but not sold or offered as a paid
product or service. See `LICENSE`. TRIBE v2 and the Llama 3.2 models are covered by their own licences.
