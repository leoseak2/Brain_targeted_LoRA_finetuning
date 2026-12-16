#!/usr/bin/env python
"""Stage a halfway run together with the baseline, so the existing quick checks
run on it unchanged.

The problem
-----------
quick_number_check.py and eq_quick_check.py compare maps
against a baseline condition found in the SAME run directory. run_halfway.py
does not regenerate the baseline (it is the frozen base model and does not
depend on the checkpoint), so the halfway run has no `base` folder and every
one of those scripts silently skips its pairwise tests.

This script builds a staging directory holding the halfway transcripts plus the
baseline transcripts copied from the finals run(s). Nothing is recomputed and no
analysis code changes: you then point the usual scripts at the staging
directory and get exactly the tables you have for the finals.

Why not just merge everything into one folder
---------------------------------------------
Because map_and_step() strips the checkpoint segment from an adapter name, a
halfway checkpoint and its own final both report as map 'X'. Put both in one
directory and every quick check pools them into a single distribution without
saying so. This script therefore refuses to stage any non-baseline condition
that is a final adapter, unless you insist with --allow-finals.

Usage
-----
    python stage_with_base.py \
        --halfway-run /mnt/g/Lora_psychLLM/runs/halfway_2026-08-18 \
        --base-from   /mnt/g/Lora_psychLLM/runs/2026-07-22_phqgad \
                      /mnt/g/Lora_psychLLM/runs/2026-08-01_eq10 \
        --out /mnt/g/Lora_psychLLM/runs/halfway_2026-08-18_staged

Then, exactly as for the finals:

    python quick_number_check.py --run-dir <staged> --instruments phq8 gad7
    python eq_quick_check.py     --run-dir <staged>

Files are symlinked by default (nothing is duplicated on disk); --copy if the
staging directory has to survive the originals or live on another filesystem.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

# Same parsing as quick_number_check / eq_quick_check, so a condition is
# classified here exactly as those scripts will classify it.
CHECKPOINT_RE = re.compile(r"^(?:checkpoint|ckpt|step|epoch)[-_]?(\d+)$", re.I)
CONTAINER_RE = re.compile(
    r"^(?:checkpoints?|ckpts?|steps|epochs|final|finals|final_model|final_adapter)$",
    re.I)


def map_and_step(name: str):
    step, parts = None, []
    for p in name.split("/"):
        m = CHECKPOINT_RE.match(p)
        if m:
            step = int(m.group(1))
            continue
        if CONTAINER_RE.match(p):
            continue
        parts.append(p)
    return ("/".join(parts) if parts else name), step


def transcripts_dir(run_dir: Path) -> Path:
    d = run_dir / "transcripts"
    return d if d.is_dir() else run_dir


def scan(run_dir: Path, instruments, want_base_only: bool, baseline: str):
    """-> {condition_dir_name: [(path, adapter, instrument, temp, rep, step)]}"""
    tdir = transcripts_dir(Path(run_dir).expanduser())
    if not tdir.is_dir():
        sys.exit(f"No transcripts found under {run_dir}")
    found = defaultdict(list)
    for path in sorted(tdir.rglob("*.json")):
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except Exception:                                      # noqa: BLE001
            continue
        inst = d.get("instrument_key")
        if instruments and inst not in instruments:
            continue
        adapter = d.get("adapter", path.parent.name)
        mp, step = map_and_step(adapter)
        is_base = (mp == baseline or adapter == baseline)
        if want_base_only and not is_base:
            continue
        if not want_base_only and is_base:
            continue          # the halfway run's own base, if any, handled apart
        found[path.parent.name].append(
            (path, adapter, inst, float(d.get("temperature", 0.0)),
             int(d.get("rep", 0)), step, mp))
    return found, tdir


def link(src: Path, dst: Path, how: str):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if how == "copy":
        shutil.copy2(src, dst)
    elif how == "hardlink":
        os.link(src, dst)
    else:
        dst.symlink_to(src.resolve())


def summarise(entries):
    insts = sorted({e[2] for e in entries})
    temps = sorted({e[3] for e in entries})
    reps = sorted({e[4] for e in entries})
    steps = sorted({e[5] for e in entries if e[5] is not None})
    return insts, temps, reps, steps


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--halfway-run", required=True, nargs="+",
                    help="Run directory (or several) written by run_halfway.py.")
    ap.add_argument("--base-from", required=True, nargs="+",
                    help="Finals run directory (or several) holding the "
                         "baseline condition. Give one per instrument group "
                         "when the finals were administered in separate runs.")
    ap.add_argument("--out", required=True, help="Staging directory to create.")
    ap.add_argument("--instruments", nargs="*",
                    default=["phq8", "gad7", "eq10"],
                    help="Instruments to stage (default: phq8 gad7 eq10).")
    ap.add_argument("--baseline", default="base",
                    help="Name of the no-adapter condition (default: base).")
    ap.add_argument("--copy", action="store_true",
                    help="Copy files instead of symlinking them.")
    ap.add_argument("--hardlink", action="store_true",
                    help="Hardlink instead of symlinking (same filesystem only).")
    ap.add_argument("--allow-finals", action="store_true",
                    help="Permit staging final adapters alongside checkpoints. "
                         "They would be POOLED under one map name by every "
                         "quick check. Almost never what you want.")
    ap.add_argument("--force", action="store_true",
                    help="Overwrite an existing staging directory.")
    args = ap.parse_args(argv)

    how = "copy" if args.copy else "hardlink" if args.hardlink else "symlink"
    out = Path(args.out).expanduser()
    if out.exists() and any(out.iterdir()) and not args.force:
        sys.exit(f"{out} exists and is not empty. Use --force to overwrite, or "
                 f"pick a new --out.")
    staged_t = out / "transcripts"

    print("=" * 78)
    print("STAGING  halfway conditions + baseline")
    print(f"  instruments : {' '.join(args.instruments)}   link mode: {how}")
    print("=" * 78)

    # ---- halfway side ----------------------------------------------------
    n_files = 0
    all_half = {}
    for rd in args.halfway_run:
        found, tdir = scan(Path(rd), args.instruments, False, args.baseline)
        print(f"\n[halfway] {tdir}")
        if not found:
            print("  nothing matched.")
        for cond, entries in sorted(found.items()):
            insts, temps, reps, steps = summarise(entries)
            adapters = sorted({e[1] for e in entries})
            finals = [e for e in entries if e[5] is None]
            tag = ""
            if finals:
                tag = "  <-- FINAL adapter (no step)"
            print(f"  {cond:<52} {len(entries):>4} files  "
                  f"{' '.join(insts)}  T={[f'{t:g}' for t in temps]}  "
                  f"reps {min(reps)}..{max(reps)}"
                  + (f"  step {steps[0]}" if steps else "") + tag)
            if finals and not args.allow_finals:
                sys.exit(
                    f"\nRefusing to stage '{cond}': it has no checkpoint step, "
                    f"so it is a final adapter. In one directory it would be "
                    f"pooled with the halfway checkpoint of the same map "
                    f"(adapters {adapters}) by every quick check, invisibly. "
                    f"Stage the halfway run only, or pass --allow-finals if "
                    f"you truly want them merged.")
            all_half[cond] = entries
            n_files += len(entries)

    if not all_half:
        sys.exit("No halfway conditions to stage.")

    # ---- baseline side ---------------------------------------------------
    base_entries, base_seen = [], set()
    print()
    for rd in args.base_from:
        found, tdir = scan(Path(rd), args.instruments, True, args.baseline)
        entries = [e for lst in found.values() for e in lst]
        if not entries:
            print(f"[base]    {tdir}   no '{args.baseline}' condition here")
            continue
        insts, temps, reps, _ = summarise(entries)
        print(f"[base]    {tdir}   {len(entries)} files  {' '.join(insts)}  "
              f"T={[f'{t:g}' for t in temps]}  reps {min(reps)}..{max(reps)}")
        kept = 0
        for e in entries:
            key = (e[2], e[3], e[4])           # instrument, temperature, rep
            if key in base_seen:
                continue                        # first directory listed wins
            base_seen.add(key)
            base_entries.append(e)
            kept += 1
        if kept != len(entries):
            print(f"          {len(entries) - kept} duplicate cell(s) already "
                  f"taken from an earlier directory; skipped.")
    if not base_entries:
        sys.exit(f"No '{args.baseline}' transcripts for {args.instruments} in "
                 f"{args.base_from}. Without a baseline the quick checks cannot "
                 f"run their pairwise tests.")

    # ---- comparability between the two sides -----------------------------
    half_entries = [e for lst in all_half.values() for e in lst]
    problems = []
    for inst in args.instruments:
        h = [e for e in half_entries if e[2] == inst]
        b = [e for e in base_entries if e[2] == inst]
        if h and not b:
            problems.append(f"{inst}: halfway has it, no baseline anywhere -> "
                            f"no pairwise test for {inst}")
        if b and not h:
            problems.append(f"{inst}: baseline has it, halfway does not")
        if h and b:
            th, tb = sorted({e[3] for e in h}), sorted({e[3] for e in b})
            if th != tb:
                problems.append(f"{inst}: temperatures differ, halfway "
                                f"{[f'{t:g}' for t in th]} vs baseline "
                                f"{[f'{t:g}' for t in tb]}")
            nh = len({(e[3], e[4]) for e in h}) / max(len(th), 1)
            nb = len({(e[3], e[4]) for e in b}) / max(len(tb), 1)
            if abs(nh - nb) > 0.5:
                problems.append(f"{inst}: {nh:.0f} halfway administrations per "
                                f"temperature vs {nb:.0f} baseline ones "
                                f"(unequal n is allowed, just be aware)")

    # ---- write -----------------------------------------------------------
    if out.exists() and args.force:
        shutil.rmtree(out)
    staged_t.mkdir(parents=True, exist_ok=True)
    for cond, entries in all_half.items():
        for e in entries:
            link(e[0], staged_t / cond / e[0].name, how)
    for e in base_entries:
        link(e[0], staged_t / args.baseline / e[0].name, how)

    n_total = n_files + len(base_entries)
    print("\n" + "-" * 78)
    print(f"staged {n_total:,} transcripts into {staged_t}")
    print(f"  {len(all_half)} halfway condition(s) + '{args.baseline}' "
          f"({len(base_entries)} files)")
    for p in problems:
        print(f"  WARNING: {p}")
    if not problems:
        print("  halfway and baseline line up on instruments, temperatures "
              "and administration counts.")

    (out / "staging_manifest.json").write_text(json.dumps({
        "halfway_run": [str(x) for x in args.halfway_run],
        "base_from": [str(x) for x in args.base_from],
        "baseline": args.baseline,
        "instruments": args.instruments,
        "link_mode": how,
        "n_transcripts": n_total,
        "conditions": sorted(all_half) + [args.baseline],
        "warnings": problems,
    }, indent=2), encoding="utf-8")

    insts = sorted({e[2] for e in half_entries})
    print("\nNow run the usual checks against the staging directory:")
    num = [i for i in insts if i != "eq10"]
    if num:
        print(f"  python quick_number_check.py --run-dir {out} "
              f"--instruments {' '.join(num)}")
    if "eq10" in insts:
        print(f"  python eq_quick_check.py --run-dir {out} "
              f"--baseline {args.baseline}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
