"""Sharded driver for brain_targeted_lora_v3 and brain_targeted_lora_v3_wikitext.

Both variants are driven by this one script. That is safe because the two
training scripts are identical everywhere it matters: an AST comparison of every
shared top-level function gives the same hash for load_target_map,
make_scrambled_map, setup_llama, load_tribe, extract_llama_features,
build_tribe_batch, masked_correlation_loss, train_one_adapter,
plot_training_curves, _write_training_log and _strip_punct. They differ in
exactly two functions:

    generate_neutral_corpus   differs (the copy in the wikitext file is unused)
    main                      differs (hardcoded map dict and WSL output path)

So the driver dispatches only on how the corpus is obtained:

    --variant llama      brain_targeted_lora_v3          generate_neutral_corpus
    --variant wikitext   brain_targeted_lora_v3_wikitext load_wikitext_corpus

and replaces main(), which cannot shard and cannot take a map list. Nothing
else about the training is touched, so the two runs differ in the corpus and in
nothing else, which is the entire point of the replication.

Guards, all of which exist because the failure they prevent is silent:

  corpus present      neither corpus rebuilds to the same bytes on a new
                      machine, so a missing cache is a hard stop.
  corpus long enough  train_one_adapter uses n_steps = min(max_steps_per_epoch,
                      len(segments)) and only WARNS when the corpus is short. A
                      300-segment corpus would train 900 steps instead of 975
                      and the run would look entirely normal. Hard stop.
  same map set        both variants must train the same maps or the comparison
                      is confounded. The terms-file SHA-256 is written into the
                      manifest of every run of both variants, so equality is
                      checkable afterwards rather than assumed.
  no scheme drift     the training module's own SHA-256 goes in the manifest, so
                      a later edit to it is detectable.
  bounded VRAM        setup_llama attaches every adapter in target_maps to one
                      PEFT model, so the driver processes --maps-per-model at a
                      time and rebuilds the model between batches.
  resume              --resume skips any map with an existing final/ directory,
                      the scrambled control included.

Usage:
    python train_shard.py --variant llama --terms maps/selected_terms.txt \\
        --nii-dir maps/nii --output-root $PVC/Lora_psychLLM_nq \\
        --corpus $PVC/llm_generated_corpus.json --resume

    python train_shard.py --variant wikitext --terms maps/selected_terms.txt \\
        --nii-dir maps/nii --output-root $PVC/Lora_psychLLM_nq_wikitext \\
        --corpus $PVC/wikitext2_corpus.json --resume
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

VARIANTS = {
    "llama": {
        "module": "brain_targeted_lora_v3",
        "corpus_fn": "generate_neutral_corpus",
        "needs_model_for_corpus": True,
        "default_corpus": "llm_generated_corpus.json",
    },
    "wikitext": {
        "module": "brain_targeted_lora_v3_wikitext",
        "corpus_fn": "load_wikitext_corpus",
        "needs_model_for_corpus": False,
        "default_corpus": "wikitext2_corpus.json",
    },
}


def sha256_file(p: Path, n: int = 16) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:n]


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:
        return "unknown"


def safe_name(term: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in term).strip("_")


def final_dir(out_root: Path, name: str) -> Path:
    """Where train_one_adapter writes the loadable adapter."""
    return Path(out_root) / f"adapter_v2_{name}" / "final" / name


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Train LoRA adapters for many maps, either corpus variant.")
    p.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    p.add_argument("--terms", required=True,
                   help="One term per line; the SAME file for both variants.")
    p.add_argument("--nii-dir", required=True)
    p.add_argument("--output-root", required=True,
                   help="Use a different root per variant so nothing is "
                        "overwritten.")
    p.add_argument("--corpus", default=None,
                   help="Cached corpus JSON. Defaults to the variant's name.")
    p.add_argument("--cache-folder", default="./cache")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--maps-per-model", type=int, default=10)
    p.add_argument("--limit", type=int, default=None,
                   help="Train only the first N maps of this shard. Use 1 for "
                        "the timing probe.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--scrambled-from", default=None,
                   help="Map name to build the scrambled control from, using "
                        "the v3 permutation with seed 42. Trained once, after "
                        "the shard, and on shard 0 only.")
    p.add_argument("--allow-corpus-regen", action="store_true")
    p.add_argument("--allow-short-corpus", action="store_true",
                   help="Permit a corpus shorter than max_steps_per_epoch. This "
                        "silently reduces the step budget; never use it if the "
                        "run must be comparable to another.")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    spec = VARIANTS[args.variant]
    corpus = Path(args.corpus or spec["default_corpus"])
    terms_path = Path(args.terms)
    nii = Path(args.nii_dir)
    out_root = Path(args.output_root)

    # ---------------- resolve the work ----------------
    terms = [l.strip() for l in open(terms_path) if l.strip()]
    shard = terms[args.shard_index::args.shard_count]

    plan, missing = [], []
    for t in shard:
        f = nii / f"{safe_name(t)}.nii.gz"
        (plan if f.exists() else missing).append((safe_name(t), f))
    todo = [(n, f) for n, f in plan
            if not (args.resume and final_dir(out_root, n).exists())]
    if args.limit:
        todo = todo[:args.limit]

    print(f"[variant] {args.variant}  module={spec['module']}  corpus={corpus}")
    print(f"[plan] shard {args.shard_index + 1}/{args.shard_count}: "
          f"{len(shard)} assigned, {len(plan)} with maps, {len(todo)} to train"
          + (f", {len(plan) - len(todo)} already done" if args.resume else ""))
    if missing:
        print(f"[plan] {len(missing)} assigned terms have no .nii.gz, e.g. "
              f"{[n for n, _ in missing[:5]]}")

    # ---------------- corpus guards ----------------
    if not corpus.exists():
        if not args.allow_corpus_regen:
            sys.exit(
                f"[corpus] {corpus} not found.\n"
                f"  Neither corpus rebuilds to the same bytes here: the Llama "
                f"corpus is generated unseeded, and the WikiText corpus needs "
                f"the datasets package plus network access. Copy the cached "
                f"JSON from the workstation. Use --allow-corpus-regen only if you "
                f"accept that these adapters are then not comparable to the "
                f"existing ones.")
        corpus_sha, n_segments = "REGENERATED", None
    else:
        corpus_sha = sha256_file(corpus)
        try:
            n_segments = len(json.loads(corpus.read_text()))
        except Exception as e:
            sys.exit(f"[corpus] {corpus} is not readable JSON: {e}")
        print(f"[corpus] {n_segments} segments, sha256:{corpus_sha}")

    if args.dry_run:
        for n, f in todo[:10]:
            print(f"        {n:40s} {f}")
        if len(todo) > 10:
            print(f"        ... and {len(todo) - 10} more")
        print(f"[dry-run] terms sha256:{sha256_file(terms_path)}; "
              f"no model loaded")
        return

    if not todo and not args.scrambled_from:
        print("[done] nothing to train")
        return

    # ---------------- import the training code ----------------
    import importlib
    v3 = importlib.import_module(spec["module"])
    corpus_fn = getattr(v3, spec["corpus_fn"], None)
    if corpus_fn is None:
        sys.exit(f"[variant] {spec['module']} has no {spec['corpus_fn']}")

    cfg = v3.CFG
    cfg.output_root = str(out_root)
    cfg.corpus_cache = str(corpus)
    cfg.cache_folder = args.cache_folder
    cfg.regenerate_corpus = bool(args.allow_corpus_regen and not corpus.exists())
    out_root.mkdir(parents=True, exist_ok=True)

    if n_segments is not None and n_segments < cfg.max_steps_per_epoch:
        msg = (f"[corpus] {n_segments} segments < max_steps_per_epoch="
               f"{cfg.max_steps_per_epoch}. train_one_adapter would silently "
               f"train {n_segments * cfg.n_epochs} steps instead of "
               f"{cfg.max_steps_per_epoch * cfg.n_epochs}, and the run would "
               f"look normal.")
        if not args.allow_short_corpus:
            sys.exit(msg + " Refusing. --allow-short-corpus to override.")
        print(msg + " Continuing because --allow-short-corpus was given.")

    manifest = {
        "variant": args.variant,
        "module": spec["module"],
        "module_sha256_16": sha256_file(Path(v3.__file__)),
        "corpus": str(corpus), "corpus_sha256_16": corpus_sha,
        "corpus_segments": n_segments,
        "terms_file": str(terms_path),
        "terms_sha256_16": sha256_file(terms_path),
        "n_terms_total": len(terms),
        "git_commit": git_sha(),
        "shard_index": args.shard_index, "shard_count": args.shard_count,
        "llama": cfg.llama_name, "tribe_repo": cfg.tribe_repo,
        "lora": {"r": cfg.lora_rank, "alpha": cfg.lora_alpha,
                 "dropout": cfg.lora_dropout,
                 "targets": list(cfg.lora_targets)},
        "schedule": {"steps_per_epoch": cfg.max_steps_per_epoch,
                     "n_epochs": cfg.n_epochs,
                     "save_every_n_steps": cfg.save_every_n_steps},
        "lr": cfg.lr, "weight_decay": cfg.weight_decay,
        "kl_weight": cfg.kl_weight, "bf16": cfg.bf16,
        "sparsity_threshold": cfg.sparsity_threshold,
        "maps": [], "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    # One manifest per invocation, timestamped. A fixed filename would let a
    # later --resume run with nothing to do overwrite the record of the
    # adapters an earlier run actually produced.
    mpath = (out_root / f"run_manifest_{args.variant}"
                        f"_shard{args.shard_index:03d}"
                        f"_{time.strftime('%Y%m%d_%H%M%S')}"
                        f"_{os.getpid()}.json")

    def flush():
        mpath.write_text(json.dumps(manifest, indent=2))

    tribe = v3.load_tribe(cfg)

    def get_segments(llama, tokenizer):
        return (corpus_fn(cfg) if not spec["needs_model_for_corpus"]
                else corpus_fn(llama, tokenizer, cfg))

    def make_held_out(segments):
        return [s["words"][0]["text"] + " "
                + " ".join(w["text"] for w in s["words"][1:50])
                for s in segments[:50]]

    # ---------------- batches ----------------
    batches = [todo[i:i + args.maps_per_model]
               for i in range(0, len(todo), args.maps_per_model)]

    for bi, batch in enumerate(batches):
        names = [n for n, _ in batch]
        print(f"\n[batch {bi + 1}/{len(batches)}] {len(batch)} maps: "
              f"{names[:4]}{'...' if len(names) > 4 else ''}", flush=True)

        cfg.target_maps = {n: str(f) for n, f in batch}
        llama, ref_llama, tokenizer = v3.setup_llama(cfg)
        segments = get_segments(llama, tokenizer)
        held_out = make_held_out(segments)

        maps, masks = {}, {}
        for n, f in batch:
            pat, mask, is_sparse = v3.load_target_map(str(f),
                                                      cfg.sparsity_threshold)
            maps[n], masks[n] = pat, mask
            manifest["maps"].append({"map": n, "path": str(f),
                                     "is_sparse": bool(is_sparse),
                                     "n_active_vertices": int(mask.sum())})
        flush()

        for n in names:
            adir = out_root / f"adapter_v2_{n}"
            adir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            v3.train_one_adapter(llama, ref_llama, tokenizer, tribe, n,
                                 maps[n], masks[n], segments, held_out,
                                 cfg, adir)
            dt = time.time() - t0
            for m in manifest["maps"]:
                if m["map"] == n and "seconds" not in m:
                    m["seconds"] = round(dt, 1)
            print(f"[timing] {args.variant}/{n}: {dt / 60:.1f} min", flush=True)
            flush()

        # Inter-batch cleanup must never be able to abort a run that has
        # already produced adapters: a multi-day job dying here would waste
        # everything after the last checkpoint for no reason.
        try:
            del llama, ref_llama, maps, masks
            import gc
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"[cleanup] non-fatal: {type(e).__name__}: {e}", flush=True)

    # ---------------- scrambled control ----------------
    # Built once, on shard 0 only, so N workers do not each produce their own
    # control from the same seed and overwrite one another.
    if args.scrambled_from:
        src = safe_name(args.scrambled_from)
        sname = f"scrambled_{src}"
        src_nii = nii / f"{src}.nii.gz"
        if args.shard_index != 0:
            print(f"[scrambled] skipped on shard {args.shard_index} "
                  f"(built on shard 0 only)")
        elif not src_nii.exists():
            print(f"[scrambled] source map {src_nii} not found, skipped")
        elif args.resume and final_dir(out_root, sname).exists():
            print(f"[scrambled] {sname} already trained, skipped")
        else:
            print(f"\n[scrambled] building {sname} from {src} (seed 42)")
            cfg.target_maps = {sname: None}
            llama, ref_llama, tokenizer = v3.setup_llama(cfg)
            segments = get_segments(llama, tokenizer)
            held_out = make_held_out(segments)
            pat, mask, _ = v3.load_target_map(str(src_nii),
                                              cfg.sparsity_threshold)
            spat = v3.make_scrambled_map(pat, mask)
            adir = out_root / f"adapter_v2_{sname}"
            adir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            v3.train_one_adapter(llama, ref_llama, tokenizer, tribe, sname,
                                 spat, mask.clone(), segments, held_out,
                                 cfg, adir)
            dt = time.time() - t0
            manifest["maps"].append({"map": sname, "scrambled_from": src,
                                     "seed": 42, "seconds": round(dt, 1)})
            print(f"[timing] {args.variant}/{sname}: {dt / 60:.1f} min")

    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    done = [m for m in manifest["maps"] if "seconds" in m]
    if done:
        tot = sum(m["seconds"] for m in done)
        manifest["mean_minutes_per_adapter"] = round(tot / len(done) / 60, 2)
        print(f"\n[summary] {len(done)} adapters, "
              f"{manifest['mean_minutes_per_adapter']} min each on average, "
              f"{tot / 3600:.1f} h total")
    flush()
    print(f"[done] manifest: {mpath}")


if __name__ == "__main__":
    main()
