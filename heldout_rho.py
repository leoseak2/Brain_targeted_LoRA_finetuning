#!/usr/bin/env python
"""Target alignment on unseen text, and after transfer to the instruct model.

The reported fit (Fig. 1b,c) is in-sample:
rho is logged on the training passages (Methods 3.6). This script measures rho
for every final adapter on passages it never saw, and with the adapter attached
to Llama-3.2-3B-Instruct, the model that answers the questionnaires.

Nothing is reimplemented. Map loading, feature extraction, the TRIBE batch and
the correlation are imported from brain_targeted_lora_v3, so rho here is the
same quantity as the training log (-masked_correlation_loss), computed with the
model in eval mode and no gradient. (The training loop never calls .train(), so
LoRA dropout was also inactive when the logged rho was computed.)

Passage sets
  train               the 325 training passages (sanity check: must reproduce
                      the logged final rho)
  synthetic_heldout   N new passages from base Llama-3.2-3B with the SAME seed
                      prompts and sampling settings (v3.generate_neutral_corpus),
                      seeded for reproducibility, deduplicated against training.
                      Same distribution, unseen text.
  wikitext_heldout    WikiText-2 passages 325..499 of wikitext2_corpus.json,
                      which no adapter saw (Llama-corpus adapters never saw
                      WikiText; WikiText adapters trained on 0..324). Different
                      genre: a stricter test.

Backbones
  base      Llama-3.2-3B, the model the encoder was trained on (primary)
  instruct  Llama-3.2-3B-Instruct with the same adapter. The encoder was not
            trained on instruct features, so absolute rho is not comparable
            across backbones; the quantity of interest is the gain from the
            adapter within a backbone, delta = rho(adapted) - rho(unadapted).

For each passage the predicted response is correlated with EVERY map in the
spec, so the stats script can also test specificity (does an adapter raise
the fit to its own map more than to the other maps?).

Spec CSV (one row per adapter): label,map,adapter_dir,nii
    adapter_dir = the loadable folder, e.g. .../adapter_v2_depression/final/depression
    map         = target map name (several labels may share a map, e.g. seeds)
    nii         = the target .nii.gz used in training

Usage (GPU; ~6.5 GB for one 3B model in bf16 plus the TRIBE encoder):
    python heldout_rho.py --spec heldout_spec_main.csv \
        --train-corpus llm_generated_corpus.json \
        --wikitext-corpus wikitext2_corpus.json \
        --out /mnt/g/Lora_psychLLM/heldout_rho_main
    python heldout_rho_stats.py --rho /mnt/g/Lora_psychLLM/heldout_rho_main/rho_long.csv \
        --spec heldout_spec_main.csv --out /mnt/g/Lora_psychLLM/heldout_rho_main
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from einops import rearrange

import brain_targeted_lora_v3 as v3


# ---------------------------------------------------------------------------
# Passage sets
# ---------------------------------------------------------------------------

def _key(seg, n=30):
    return tuple(w["text"] for w in seg["words"][:n])


def synthetic_heldout(cfg, base_name, n, seed, cache, train_segments):
    """New passages from the training generator, seeded, deduplicated."""
    cache = Path(cache)
    if cache.exists():
        segs = json.loads(cache.read_text())
        print(f"[synthetic] loaded {len(segs)} cached held-out passages: {cache}")
        return segs
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if cfg.bf16 else torch.float32
    llama = AutoModelForCausalLM.from_pretrained(base_name, torch_dtype=dtype
                                                 ).to(cfg.device).eval()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    gcfg = dataclasses.replace(cfg, n_corpus_segments=n,
                               corpus_cache=str(cache), regenerate_corpus=True)
    segs = v3.generate_neutral_corpus(llama, tok, gcfg)
    seen = {_key(s) for s in train_segments}
    kept = [s for s in segs if _key(s) not in seen]
    print(f"[synthetic] generated {len(segs)}, {len(segs) - len(kept)} "
          f"duplicated a training passage and were dropped")
    cache.write_text(json.dumps(kept))
    del llama
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return kept


# ---------------------------------------------------------------------------
# rho for one model state over one passage set, against every map
# ---------------------------------------------------------------------------

@torch.inference_mode()
def rho_rows(model, tok, tribe, cfg, segments, maps, backbone, set_name,
             adapter_label, target_map):
    names = list(maps)
    rows = []
    for pi, seg in enumerate(segments):
        n_bins = int(seg["duration_sec"] * 2)
        feats = v3.extract_llama_features(model, tok, seg["words"], cfg,
                                          n_bins, tribe)
        batch = v3.build_tribe_batch(seg, tribe, cfg)
        batch.data["text"] = feats
        pred = rearrange(tribe._model(batch), "b v t -> (b t) v").float()
        for m in names:
            pat, mask = maps[m]
            rho = -v3.masked_correlation_loss(pred, pat, mask).item()
            rows.append((backbone, set_name, pi, adapter_label, target_map,
                         m, rho))
    return rows


COLS = ["backbone", "set", "passage", "adapter", "target_map", "map", "rho"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--spec", required=True)
    p.add_argument("--train-corpus", default="llm_generated_corpus.json")
    p.add_argument("--wikitext-corpus", default="wikitext2_corpus.json")
    p.add_argument("--wikitext-start", type=int, default=325,
                   help="first WikiText segment never used in training")
    p.add_argument("--n-synthetic", type=int, default=100)
    p.add_argument("--synthetic-seed", type=int, default=2026)
    p.add_argument("--synthetic-cache", default=None,
                   help="default: <out>/heldout_synthetic_corpus.json")
    p.add_argument("--sets", nargs="+",
                   default=["train", "synthetic_heldout", "wikitext_heldout"])
    p.add_argument("--backbones", nargs="+", default=["base", "instruct"])
    p.add_argument("--base-name", default="meta-llama/Llama-3.2-3B")
    p.add_argument("--instruct-name", default="meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument("--cache-folder", default="./cache")
    p.add_argument("--max-passages", type=int, default=None,
                   help="cap per set (smoke tests only)")
    p.add_argument("--own-map-only", action="store_true",
                   help="correlate adapted predictions with the target map "
                        "only (use for the 295-map collection)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    out = Path(a.out)
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    spec = pd.read_csv(a.spec)
    need = {"label", "map", "adapter_dir", "nii"}
    if not need <= set(spec.columns):
        raise SystemExit(f"spec needs columns {sorted(need)}")
    if spec["label"].duplicated().any():
        raise SystemExit("duplicate labels in spec")
    for d in spec["adapter_dir"]:
        if not (Path(d) / "adapter_config.json").exists():
            raise SystemExit(f"no adapter_config.json in {d}")

    cfg = v3.CFG
    cfg.cache_folder = a.cache_folder

    # ---- passages ----
    train = json.loads(Path(a.train_corpus).read_text())
    sets = {}
    if "train" in a.sets:
        sets["train"] = train
    if "wikitext_heldout" in a.sets:
        wt = json.loads(Path(a.wikitext_corpus).read_text())
        sets["wikitext_heldout"] = wt[a.wikitext_start:]
        if not sets["wikitext_heldout"]:
            raise SystemExit("no WikiText segments after --wikitext-start")
    if "synthetic_heldout" in a.sets:
        sets["synthetic_heldout"] = synthetic_heldout(
            cfg, a.base_name, a.n_synthetic, a.synthetic_seed,
            a.synthetic_cache or out / "heldout_synthetic_corpus.json", train)
    if a.max_passages:
        sets = {k: v[:a.max_passages] for k, v in sets.items()}
    for k, v in sets.items():
        print(f"[passages] {k}: {len(v)}")

    # ---- encoder and maps ----
    tribe = v3.load_tribe(cfg)
    maps = {}
    for m, nii in spec.drop_duplicates("map")[["map", "nii"]].values:
        pat, mask, is_sparse = v3.load_target_map(nii, cfg.sparsity_threshold)
        maps[m] = (pat, mask)
    print(f"[maps] {len(maps)} target maps loaded")

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    names = {"base": a.base_name, "instruct": a.instruct_name}
    dtype = torch.bfloat16 if cfg.bf16 else torch.float32

    for bb in a.backbones:
        tok = AutoTokenizer.from_pretrained(names[bb])
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            names[bb], torch_dtype=dtype, output_hidden_states=True,
        ).to(cfg.device).eval()

        # unadapted: clean weights, before any LoRA layer is injected
        for sname, segs in sets.items():
            f = out / "chunks" / f"{bb}__{sname}__none.csv"
            if f.exists():
                continue
            t0 = time.time()
            rows = rho_rows(model, tok, tribe, cfg, segs, maps, bb, sname,
                            "none", "")
            pd.DataFrame(rows, columns=COLS).to_csv(f, index=False)
            print(f"[{bb}] {sname} unadapted: {len(segs)} passages, "
                  f"{time.time() - t0:.0f} s", flush=True)

        peft, prev = None, None
        for _, r in spec.iterrows():
            lab = r["label"]
            todo = [s for s in sets
                    if not (out / "chunks" / f"{bb}__{s}__{lab}.csv").exists()]
            if not todo:
                continue
            if peft is None:
                peft = PeftModel.from_pretrained(model, r["adapter_dir"],
                                                 adapter_name=lab)
            else:
                peft.load_adapter(r["adapter_dir"], adapter_name=lab)
            peft.set_adapter(lab)
            peft.eval()
            if prev is not None:
                peft.delete_adapter(prev)
            prev = lab
            use = ({r["map"]: maps[r["map"]]} if a.own_map_only else maps)
            for sname in todo:
                t0 = time.time()
                rows = rho_rows(peft, tok, tribe, cfg, sets[sname], use, bb,
                                sname, lab, r["map"])
                pd.DataFrame(rows, columns=COLS).to_csv(
                    out / "chunks" / f"{bb}__{sname}__{lab}.csv", index=False)
                own = np.mean([x[-1] for x in rows if x[5] == r["map"]])
                print(f"[{bb}] {sname} {lab}: mean own-map rho {own:.3f} "
                      f"({time.time() - t0:.0f} s)", flush=True)

        del model, peft
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    long = pd.concat([pd.read_csv(f) for f in sorted((out / "chunks").glob("*.csv"))],
                     ignore_index=True)
    long.to_csv(out / "rho_long.csv", index=False)
    print(f"[done] {len(long)} rows -> {out / 'rho_long.csv'}")


if __name__ == "__main__":
    main()
