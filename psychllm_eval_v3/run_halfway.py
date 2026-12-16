#!/usr/bin/env python
"""Administer PHQ-8, GAD-7 and EQ-10 to the halfway checkpoints selected by
halfway_select.py, into a run directory of their own.

Why this is a wrapper and not a copy of the administration loop
---------------------------------------------------------------
The point of the exercise is that the halfway checkpoints are measured exactly
as the finals were. So this script does not reimplement anything: it imports
psychllm_eval_v3.run_eval and calls its main() with the flags you would type by
hand, having replaced ONE function -- discover_adapters -- with a stub that
returns the selected checkpoints instead of walking the adapter tree. Prompts,
item order, seeding (seed + rep per (temperature, replicate) cell), transcript
naming and caching are the harness's own, untouched.

Two consequences worth stating plainly:

  * Every generation setting must match the finals run, or the comparison is
    confounded. The defaults below are run_eval's own defaults; if the finals
    run used anything else, pass it here too. The settings actually used are
    printed before any GPU work starts.

  * The halfway run must go in its OWN --out directory. quick_number_check and
    rsa_analysis strip the checkpoint segment from an adapter name, so a
    halfway checkpoint and its final both report as map 'X'. In one directory
    they would be pooled silently. This script refuses to write into a
    directory that already holds transcripts from other adapters unless you
    pass --allow-mixed.

The baseline
------------
The no-adapter baseline is the frozen base model: it does not depend on the
checkpoint, so by default it is NOT regenerated here -- halfway_compare.py
reads it from the finals run. Pass --include-base if you would rather have an
independent copy in this run (it costs one extra condition and, with matched
seeds and settings, should reproduce the finals run's baseline).

Usage
-----
    python run_halfway.py \
        --selection /mnt/g/Lora_psychLLM/runs/halfway_selection/halfway_selection.json \
        --out /mnt/g/Lora_psychLLM/runs/halfway_2026-08-18 \
        --final-run /mnt/g/Lora_psychLLM/runs/2026-07-22 \
        --n-reps 50 --temperatures 0.4 0.7 1.0 \
        --instruments phq8 gad7 eq10

    # then, item-score extraction exactly as for the finals run:
    python quick_number_check.py --run-dir /mnt/g/Lora_psychLLM/runs/halfway_2026-08-18 \
        --instruments phq8 gad7 eq10

Add --dry-run first (no GPU, mock patient) to see the condition list and the
cell count without generating anything.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
from pathlib import Path


def import_pkg(pkg: str, mod: str, project_dir: str):
    try:
        return importlib.import_module(f"{pkg}.{mod}")
    except ImportError as e:
        err = e
        root = Path(project_dir).expanduser().resolve()
        for cand in (root, root.parent):
            if (cand / pkg / "__init__.py").exists():
                sys.path.insert(0, str(cand))
                try:
                    return importlib.import_module(f"{pkg}.{mod}")
                except ImportError as e2:
                    err = e2
                    break
        sys.exit(f"Cannot import {pkg}.{mod}: {err}\n"
                 f"Run from the project directory or pass --project-dir "
                 f"(tried {root} and {root.parent}).")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selection", required=True,
                    help="halfway_selection.json written by halfway_select.py.")
    ap.add_argument("--out", required=True,
                    help="Run directory for the halfway transcripts. Must not "
                         "be the finals run directory.")
    ap.add_argument("--maps", nargs="*", default=None,
                    help="Subset of the selected maps (leaf name, exact, "
                         "case-insensitive). Default: all in the manifest.")
    ap.add_argument("--instruments", nargs="*", default=["phq8", "gad7", "eq10"],
                    help="Default: phq8 gad7 eq10.")
    ap.add_argument("--temperatures", nargs="*", type=float,
                    default=[0.4, 0.7, 1.0])
    ap.add_argument("--n-reps", type=int, default=50)
    ap.add_argument("--include-base", action="store_true",
                    help="Also administer the no-adapter baseline in this run.")
    # --- generation settings: MUST match the finals run ---
    ap.add_argument("--base-model", default="meta-llama/Llama-3.2-3B-Instruct")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--self-report", action="store_true")
    ap.add_argument("--multi-turn", action="store_true")
    # --- workflow ---
    ap.add_argument("--resume", action="store_true",
                    help="Reuse transcripts already on disk in --out.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Mock patient, no GPU: checks the plumbing and the "
                         "cell count.")
    ap.add_argument("--allow-mixed", action="store_true",
                    help="Permit writing into a directory that already holds "
                         "transcripts from other adapters (NOT recommended: "
                         "the analysis scripts would pool them).")
    ap.add_argument("--final-run", nargs="*", default=None,
                    help="Finals run directory, or several when instruments "
                         "were administered in separate runs. Used only for "
                         "safety checks (no overwrite, settings comparison).")
    ap.add_argument("--quick-check", action="store_true",
                    help="Run quick_number_check.py on --out afterwards.")
    ap.add_argument("--quick-check-script", default=None,
                    help="Path to quick_number_check.py (default: beside this "
                         "script, then the current directory).")
    ap.add_argument("--package", default="psychllm_eval_v3")
    ap.add_argument("--project-dir", default="/home/lseak/Projects/psycLLM")
    return ap.parse_args(argv)


def load_selection(path: Path, maps):
    man = json.loads(path.read_text(encoding="utf-8"))
    sel = man.get("selections", [])
    if not sel:
        sys.exit(f"{path} contains no selections.")
    if maps:
        want = {m.lower() for m in maps}
        available = sorted({s["leaf"] for s in sel})
        unknown = [m for m in maps if m.lower() not in available]
        if unknown:
            sys.exit(f"--maps: not in the manifest {unknown}.\n"
                     f"Available: {available}")
        sel = [s for s in sel if s["leaf"] in want]
    return man, sel


def check_out_dir(out: Path, expected_dirs: set[str], allow_mixed: bool,
                  final_runs):
    for fr in (final_runs or []):
        if out.expanduser().resolve() == Path(fr).expanduser().resolve():
            sys.exit(f"--out is a finals run directory ({fr}). Use a separate "
                     "directory: the analysis scripts strip the checkpoint "
                     "segment from adapter names, so halfway and final rows "
                     "would be pooled into one map.")
    tdir = out / "transcripts"
    if not tdir.is_dir():
        return
    present = {d.name for d in tdir.iterdir() if d.is_dir()}
    stray = sorted(present - expected_dirs)
    if stray and not allow_mixed:
        sys.exit(
            f"{tdir} already holds transcripts for adapters that are not in "
            f"this selection:\n  " + "\n  ".join(stray[:12]) +
            ("\n  ..." if len(stray) > 12 else "") +
            "\n\nThat directory would mix halfway and other conditions, and "
            "quick_number_check / rsa_analysis would pool them under the same "
            "map name. Use a fresh --out, or pass --allow-mixed if you are "
            "certain.")


def compare_with_final(final_run: str, temps, n_reps, base_model):
    """Warn (never abort) if a finals run recorded different settings."""
    p = Path(final_run).expanduser() / "administer_manifest.json"
    if not p.exists():
        print(f"[check] no administer_manifest.json in {final_run}; cannot "
              f"verify that the finals run used the same temperatures / reps. "
              f"Confirm by hand.")
        return
    try:
        man = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:                                     # noqa: BLE001
        print(f"[check] could not read {p}: {e}")
        return
    for label, mine, theirs in (
        ("temperatures", list(temps), man.get("temperatures")),
        ("n_reps", n_reps, man.get("n_reps")),
        ("base_model", base_model, man.get("base_model")),
    ):
        if theirs is None:
            continue
        if isinstance(theirs, list):
            differs = [float(x) for x in theirs] != [float(x) for x in mine]
        else:
            differs = theirs != mine
        if differs:
            print(f"[check] WARNING: finals run used {label}={theirs}, this run "
                  f"uses {mine}. Fix this before spending GPU time, or the "
                  f"halfway and final numbers are not comparable.")
    print(f"[check] finals run manifest: temperatures={man.get('temperatures')}, "
          f"n_reps={man.get('n_reps')}, base_model={man.get('base_model')}")


def main(argv=None):
    args = parse_args(argv)
    sel_path = Path(args.selection).expanduser()
    if not sel_path.exists():
        sys.exit(f"Selection manifest not found: {sel_path}")
    manifest, selections = load_selection(sel_path, args.maps)

    pkg = args.package
    patient = import_pkg(pkg, "patient", args.project_dir)
    run_eval = import_pkg(pkg, "run_eval", args.project_dir)
    Adapter = patient.Adapter

    # ---- rebuild the Adapter objects, verifying every path ---------------
    adapters, missing = [], []
    for s in selections:
        p = Path(s["adapter_path"])
        if not (p / "adapter_config.json").exists():
            missing.append(str(p))
            continue
        adapters.append(Adapter(name=s["adapter_name"], path=p,
                                map_name=s["map"], step=int(s["step"]),
                                is_final=False))
    if missing:
        sys.exit("These adapter directories have no adapter_config.json:\n  "
                 + "\n  ".join(missing))
    if not adapters:
        sys.exit("No usable adapters in the selection.")

    out = Path(args.out).expanduser()
    # Anything in the manifest is legitimate here, not just this --maps subset:
    # topping up one map in an existing halfway run must not trip the guard.
    expected = {s["adapter_name"].replace("/", "__")
                for s in manifest.get("selections", [])}
    expected |= {a.name.replace("/", "__") for a in adapters}
    expected.add(patient.BASE_CONDITION)
    check_out_dir(out, expected, args.allow_mixed, args.final_run)
    for fr in (args.final_run or []):
        print(f"[check] {fr}")
        compare_with_final(fr, args.temperatures, args.n_reps, args.base_model)

    # ---- report before anything expensive happens ------------------------
    n_cells = (len(adapters) + (1 if args.include_base else 0)) \
        * len(args.temperatures) * args.n_reps * len(args.instruments)
    print("=" * 78)
    print("HALFWAY-CHECKPOINT ADMINISTRATION")
    print(f"  selection    : {sel_path}")
    print(f"  fraction     : {manifest.get('fraction')} of the loss reduction")
    print(f"  out          : {out}")
    print(f"  instruments  : {' '.join(args.instruments)}")
    print(f"  temperatures : {args.temperatures}   reps: {args.n_reps}")
    base_note = ("included" if args.include_base else
                 "not run here (taken from the finals run at comparison time)")
    print(f"  baseline     : {base_note}")
    print("  generation   : "
          f"max_new_tokens={args.max_new_tokens}, "
          f"repetition_penalty={args.repetition_penalty}, seed={args.seed}, "
          f"self_report={args.self_report}, multi_turn={args.multi_turn}")
    print("                 ^ these MUST match the finals run.")
    print(f"  conditions   : {len(adapters)} checkpoint(s)"
          + (" + base" if args.include_base else ""))
    for a, s in zip(adapters, selections):
        print(f"     {s['leaf']:<24} step {a.step:<7} "
              f"progress {s.get('progress', float('nan')):.3f}   {a.name}")
    print(f"  administrations: {n_cells:,}")
    print("=" * 78)

    # ---- swap in the fixed adapter list ---------------------------------
    def _fixed_discover(adapter_root, checkpoints="all", stride=1):
        print(f"[administer] using {len(adapters)} halfway checkpoint(s) from "
              f"{sel_path.name} (adapter tree not walked)")
        return list(adapters)

    run_eval.discover_adapters = _fixed_discover

    argv2 = [
        "--adapter-dir", manifest.get("adapter_root", "."),
        "--base-model", args.base_model,
        "--instruments", *args.instruments,
        "--temperatures", *[f"{t:g}" for t in args.temperatures],
        "--n-reps", str(args.n_reps),
        "--out", str(out),
        "--max-new-tokens", str(args.max_new_tokens),
        "--repetition-penalty", str(args.repetition_penalty),
        "--seed", str(args.seed),
    ]
    if not args.include_base:
        argv2.append("--no-base")
    if args.self_report:
        argv2.append("--self-report")
    if args.multi_turn:
        argv2.append("--multi-turn")
    if args.resume:
        argv2.append("--resume")
    if args.dry_run:
        # run_eval's dry-run path fabricates conditions by name and never calls
        # discover_adapters, so hand it these names to keep the cell count right.
        argv2 += ["--dry-run", "--mock-adapters", *[a.name for a in adapters]]

    print("[run_eval] " + " ".join(argv2) + "\n")
    run_eval.main(argv2)

    # ---- item-score extraction -----------------------------------------
    if args.quick_check:
        cand = [Path(args.quick_check_script).expanduser()] if args.quick_check_script \
            else [Path(__file__).with_name("quick_number_check.py"),
                  Path.cwd() / "quick_number_check.py"]
        qnc = next((c for c in cand if c.exists()), None)
        if qnc is None:
            print(f"[quick-check] quick_number_check.py not found "
                  f"({[str(c) for c in cand]}); run it by hand.")
        else:
            spec = importlib.util.spec_from_file_location("quick_number_check", qnc)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            print("\n" + "=" * 78)
            m.main(["--run-dir", str(out), "--instruments", *args.instruments])

    print("\nNext:")
    print(f"  python quick_number_check.py --run-dir {out} "
          f"--instruments {' '.join(args.instruments)}")
    print(f"  python halfway_compare.py --final-run <finals run> "
          f"--halfway-run {out} --selection {sel_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
