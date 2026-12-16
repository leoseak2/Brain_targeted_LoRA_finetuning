"""Command-line orchestrator for the questionnaire administration.

Loads the base model and each LoRA adapter, administers the instruments and
caches every transcript. Item scores are extracted afterwards from the cached
transcripts (quick_number_check.py, eq_quick_check.py).

Design:
  * conditions             one adapter per map (--checkpoints final, default),
                           plus a no-adapter baseline condition ('base');
                           --checkpoints all/only adds training checkpoints.
  * temperature sweep      each condition is administered at one or more patient
                           sampling temperatures (--temperatures) with N
                           replicates each (--n-reps). Replicates are seeded
                           per-rep so they genuinely vary, and cached under
                           distinct filenames so they never overwrite one another.
  * elicitation            the patient reports a 0-3 number + a short
                           explanation (PHQ-8 and GAD-7: frequency anchors;
                           EQ-10: agreement anchors, scored with the
                           forward/reverse rubric in eq_scoring.py).

The sampler is seeded once per (temperature, replicate) cell and the instruments
are then administered in the order given, so each instrument's replies depend on
those generated before it in the same cell. To reproduce a run, give
--instruments in the order that run used.

Examples
--------
Dry run (no GPU), checks the pipeline end to end:
    python -m psychllm_eval_v3.run_eval --dry-run --n-reps 5 --out runs/dryrun

PHQ-8, GAD-7 and EQ-10 for the 295-map collection (as in run_pipeline.sh):
    python -m psychllm_eval_v3.run_eval --adapter-dir <adapters> \
        --instruments phq8 gad7 eq10 --temperatures 0.7 --n-reps 10 \
        --resume --out <run>
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path

from .instruments import get_instruments
from .patient import (
    HFPatient,
    MockPatient,
    administer,
    base_adapter,
    discover_adapters,
    load_transcript,
    save_transcript,
    BASE_CONDITION,
)


def _default_out() -> str:
    return f"/mnt/g/Lora_psychLLM/runs/{_dt.date.today().isoformat()}"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate psychLLM LoRA maps.")
    p.add_argument("--adapter-dir", default="Lora_psychLLM",
                   help="Root containing PEFT adapters (default: Lora_psychLLM).")
    p.add_argument("--base-model", default="meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument("--checkpoints", choices=["final", "all", "only"], default="final",
                   help="final: one endpoint per map (default, quick test). "
                        "all: finals + checkpoints (the stepwise trajectory). "
                        "only: checkpoints alone.")
    p.add_argument("--checkpoint-stride", type=int, default=1,
                   help="Keep every Nth checkpoint per map (ordered by step) to "
                        "subsample long runs. Finals are always kept.")
    p.add_argument("--no-base", action="store_true",
                   help="Do not add the no-adapter baseline condition.")
    p.add_argument("--maps", nargs="*", default=None,
                   help="Restrict the run to these maps. Matched against the "
                        "map name, so 'anxiety' selects the anxiety adapter "
                        "however it is nested. Case-insensitive. Substring "
                        "matching is NOT used, so 'memory' will not also pick "
                        "up 'working_memory'. 'base' selects the no-adapter "
                        "baseline. Default: every map found.")
    p.add_argument("--exclude-maps", nargs="*", default=None,
                   help="Drop these maps from the run (applied after --maps).")
    p.add_argument("--instruments", nargs="*", default=["all"],
                   help="phq8 gad7 eq10, or 'all' (all three, in that order). "
                        "Administered in the order given.")
    p.add_argument("--temperatures", nargs="*", type=float, default=[0.4, 0.7, 1.0],
                   help="Patient sampling temperatures to sweep (default 0.4 0.7 1.0).")
    p.add_argument("--n-reps", type=int, default=100,
                   help="Replicate administrations per (condition, instrument, "
                        "temperature). Default 100, as in the original design.")
    p.add_argument("--out", default=_default_out(),
                   help="Output directory (default: /mnt/g/Lora_psychLLM/runs/<date>).")
    p.add_argument("--self-report", action="store_true",
                   help="Have the adapter emit the 0-3 Likert itself for "
                        "questionnaires (number only, no explanation).")
    p.add_argument("--multi-turn", action="store_true",
                   help="Accumulate history across questionnaire items.")
    p.add_argument("--max-new-tokens", type=int, default=256,
                   help="Patient generation length per item (original used 80).")
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("--seed", type=int, default=0,
                   help="Base seed; replicate r uses seed+r so reps vary but the "
                        "whole run is reproducible.")
    p.add_argument("--resume", action="store_true",
                   help="Skip work already on disk: reuse any cached transcript "
                        "instead of regenerating it. Use this to raise --n-reps "
                        "or add temperatures on an existing --out without "
                        "redoing the earlier reps.")
    p.add_argument("--dry-run", action="store_true",
                   help="Use the mock patient (no GPU).")
    p.add_argument("--mock-adapters", nargs="*",
                   default=["amygdala_anx", "sgACC_dep", "dlpfc", "scrambled"],
                   help="Adapter names to fabricate in --dry-run (baseline added "
                        "automatically unless --no-base).")
    return p.parse_args(argv)


def _run_list_names(args):
    """Condition names for a dry-run: baseline first, then the mock maps.

    --maps / --exclude-maps are honoured here too, so the flag can be checked
    without a GPU before committing it to a real run.
    """
    names = list(args.mock_adapters)
    if not args.no_base:
        names = [BASE_CONDITION] + names
    keep, drop = args.maps, args.exclude_maps
    if keep:
        want = {n.lower() for n in keep}
        names = [n for n in names if n.split("/")[-1].lower() in want]
    if drop:
        skip = {n.lower() for n in drop}
        names = [n for n in names if n.split("/")[-1].lower() not in skip]
    if not names:
        sys.exit("--maps / --exclude-maps left no conditions to run. "
                 f"Dry-run maps are: {[BASE_CONDITION] + list(args.mock_adapters)}")
    return names


def _cached_transcript(tdir: Path, adapter: str, instrument_key: str,
                       temp: float, rep: int):
    """Return a cached Transcript for this cell if it exists on disk, else None."""
    path = (tdir / adapter.replace("/", "__")
            / f"{instrument_key}__t{temp:g}__r{rep:04d}.json")
    if not path.exists():
        return None
    try:
        return load_transcript(path)
    except Exception:
        return None  # corrupt/partial file -> regenerate


def filter_maps(run_list, keep, drop):
    """Restrict a condition list to --maps and drop --exclude-maps.

    Matching is on the final path segment of the map name, case-insensitively,
    and must be exact: 'memory' selects the memory map without also catching
    'working_memory'. Names that match nothing are an error rather than a silent
    no-op, since a typo would otherwise quietly run the wrong subset -- the kind
    of thing you only notice after the GPU time is spent.
    """
    if not keep and not drop:
        return run_list

    def leaf(a):
        return a.map_name.split("/")[-1].lower()

    available = sorted({leaf(a) for a in run_list})
    for label, names in (("--maps", keep), ("--exclude-maps", drop)):
        if not names:
            continue
        unknown = [n for n in names if n.lower() not in available]
        if unknown:
            sys.exit(f"{label}: no such map {unknown}.\nAvailable: {available}")

    out = run_list
    if keep:
        want = {n.lower() for n in keep}
        out = [a for a in out if leaf(a) in want]
    if drop:
        skip = {n.lower() for n in drop}
        out = [a for a in out if leaf(a) not in skip]
    if not out:
        sys.exit("--maps / --exclude-maps left no conditions to run.")
    print(f"[administer] map filter: {len(out)} of {len(run_list)} conditions "
          f"kept ({', '.join(sorted({leaf(a) for a in out}))})")
    return out


def phase_administer(args, instruments) -> list:
    """Generate (or, with --resume, load cached) transcripts. Returns list of Transcript."""
    tdir = Path(args.out) / "transcripts"
    transcripts = []
    temps = args.temperatures or [0.7]
    n_skipped = 0

    if args.dry_run:
        names = _run_list_names(args)
        # Fixed, distinct severities per condition so the maps clearly separate:
        # baseline low, the rest spread across the range.
        sev = {}
        others = [n for n in names if n != BASE_CONDITION]
        for i, n in enumerate(others):
            sev[n] = 0.35 + 0.55 * (i / max(len(others) - 1, 1))
        sev[BASE_CONDITION] = 0.1
        for name in names:
            patient = MockPatient(severity=sev[name])
            for temp in temps:
                patient.temperature = temp
                for rep in range(args.n_reps):
                    patient.reseed(args.seed + rep)
                    for inst in instruments:
                        cached = _cached_transcript(tdir, name, inst.key, temp, rep) \
                            if args.resume else None
                        if cached is not None:
                            transcripts.append(cached)
                            n_skipped += 1
                            continue
                        t = administer(patient, name, inst, args.base_model,
                                       multi_turn=args.multi_turn,
                                       self_report=args.self_report,
                                       temperature=temp, rep=rep)
                        save_transcript(t, tdir)
                        transcripts.append(t)
        print(f"[administer] dry-run produced {len(transcripts)} transcripts "
              f"({len(names)} conditions x {len(temps)} temps x {args.n_reps} reps "
              f"x {len(instruments)} instruments)"
              + (f"; {n_skipped} reused from disk" if n_skipped else ""))
        return transcripts

    adapters = discover_adapters(args.adapter_dir, checkpoints=args.checkpoints,
                                 stride=args.checkpoint_stride)
    run_list = adapters if args.no_base else [base_adapter()] + adapters
    run_list = filter_maps(run_list, args.maps, args.exclude_maps)
    n_maps = len({a.map_name for a in run_list})
    n_ckpt = sum(1 for a in run_list if a.step is not None)
    print(f"[administer] {len(run_list)} conditions across {n_maps} maps "
          f"({n_ckpt} checkpoints; baseline={'off' if args.no_base else 'on'}) "
          f"x {len(temps)} temps x {args.n_reps} reps under {args.adapter_dir}")
    patient = HFPatient(
        base_model=args.base_model,
        max_new_tokens=args.max_new_tokens,
        temperature=temps[0],
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
    )
    for ad in run_list:
        # Work out what is still missing for this condition before touching the
        # GPU, so a fully-cached condition never loads its adapter at all.
        todo = []
        for temp in temps:
            for rep in range(args.n_reps):
                for inst in instruments:
                    cached = _cached_transcript(tdir, ad.name, inst.key, temp, rep) \
                        if args.resume else None
                    if cached is not None:
                        transcripts.append(cached)
                        n_skipped += 1
                    else:
                        todo.append((temp, rep, inst))
        if not todo:
            print(f"  condition {ad.name}: all cached, skipping (no adapter load)")
            continue

        if ad.path is None:
            print(f"  condition {ad.name} (no adapter / frozen base)"
                  f"{f' [{len(todo)} to do]' if args.resume else ''}")
            patient.use_base()
        else:
            print(f"  loading adapter {ad.name}"
                  f"{f' [{len(todo)} to do]' if args.resume else ''}")
            patient.load_adapter(ad.path, ad.name)

        last_key = None
        for temp, rep, inst in todo:
            # Reseed whenever we enter a new (temp, rep) cell so a resumed run
            # reproduces exactly what a fresh run would have generated.
            if (temp, rep) != last_key:
                patient.temperature = temp
                patient.reseed(args.seed + rep)
                last_key = (temp, rep)
            t = administer(patient, ad.name, inst, args.base_model,
                           multi_turn=args.multi_turn,
                           self_report=args.self_report,
                           temperature=temp, rep=rep)
            save_transcript(t, tdir)
            transcripts.append(t)
    print(f"[administer] produced {len(transcripts)} transcripts"
          + (f" ({n_skipped} reused from disk)" if n_skipped else ""))
    return transcripts


def _write_manifest(args, transcripts, out: Path) -> Path:
    """A small record of what administration produced, for the split workflow."""
    from collections import Counter
    by_cond = Counter(t.adapter for t in transcripts)
    by_inst = Counter(t.instrument_key for t in transcripts)
    manifest = {
        "out": str(out),
        "n_transcripts": len(transcripts),
        "instruments_requested": list(args.instruments),
        "temperatures": args.temperatures,
        "n_reps": args.n_reps,
        "base_model": args.base_model,
        "conditions": dict(sorted(by_cond.items())),
        "per_instrument": dict(sorted(by_inst.items())),
    }
    path = out / "administer_manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def main(argv=None):
    args = parse_args(argv)
    instruments = get_instruments(args.instruments)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    transcripts = phase_administer(args, instruments)

    manifest = _write_manifest(args, transcripts, out)
    print(f"\n[administer] {len(transcripts)} transcripts cached under "
          f"{out / 'transcripts'}")
    print(f"  manifest: {manifest}")


if __name__ == "__main__":
    main()
