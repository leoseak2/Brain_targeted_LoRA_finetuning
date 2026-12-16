#!/usr/bin/env python
"""Select, for each map, the training checkpoint nearest the halfway point of
the loss curve, and write a manifest the runner consumes.

Definition
----------
"Halfway" is defined on the LOSS, not on the step count. For each map:

    L_start  = metric at the beginning of the run (mean of the first
               --start-window logged points, taken from the RAW curve)
    L_end    = metric at the end (mean of the last --end-window points, or the
               value at the final checkpoint's step with --end-at-final)
    target   = L_start + fraction * (L_end - L_start)    # fraction = 0.5

and the selected checkpoint is the one whose (smoothed) value is closest to
`target`. Every map reports its PROGRESS, (value - L_start) / (L_end - L_start):
0 = untrained, 1 = fully trained, 0.5 = halfway. The arithmetic is direction-
agnostic, so a metric that rises with training (rho) works as well as one that
falls (loss) -- select on it with --loss-key rho.

Smoothing (--smooth) affects only the lookup of a checkpoint's value on the
curve. L_start and L_end always come from the raw series, so a wide window
cannot drag the endpoints (and hence the target) around through edge effects.

Nothing here touches the evaluation method: this module only decides WHICH
adapter directory gets evaluated. Prompts, instruments, and scoring are
untouched and are imported from the package by the runner.

Where the loss comes from
-------------------------
The loss history is read from files already on disk; this script never
retrains or re-estimates anything. Sources, in priority order:

  1. --loss-csv PATH          a CSV with columns map,step,loss (explicit
                              override; use this if the training logs are
                              somewhere this script cannot guess).
  2. files matching --loss-glob under each map's directory (default globs
     cover trainer_state.json, *history*.json, *log*.jsonl, *loss*.csv, ...).
     Recognised shapes: HuggingFace trainer_state.json ("log_history"), a bare
     JSON list of records, JSONL, a dict of parallel lists, or a CSV with a
     step column and a loss column.

Use --inspect first: it reports what was found per map, the candidate
checkpoints, and what would be selected, WITHOUT writing anything.

Usage
-----
    # look first, decide later
    python halfway_select.py --inspect \
        --adapter-dir /mnt/g/Lora_psychLLM \
        --maps depression anxiety cognition language manipulation memory \
               reward vision combined_domains_map

    # write the manifest the runner reads
    python halfway_select.py \
        --adapter-dir /mnt/g/Lora_psychLLM \
        --maps depression anxiety cognition language manipulation memory \
               reward vision combined_domains_map \
        --verify-final-run /mnt/g/Lora_psychLLM/runs/2026-07-22 \
        --out /mnt/g/Lora_psychLLM/runs/halfway_selection

Outputs (in --out)
------------------
    halfway_selection.json     manifest consumed by run_halfway.py
    halfway_checkpoints.csv    one row per map: chosen step, losses, fraction
    candidates_<map>.csv       every checkpoint considered, with its loss
    loss_curves.png            (--plot) loss vs step with the choice marked
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import importlib
import json
import sys
from pathlib import Path

# Keys tried, in order, when the loss/step column is not given explicitly.
LOSS_KEYS = ("loss", "train_loss", "training_loss", "total_loss", "train/loss",
             "loss_total", "avg_loss", "mean_loss", "train_loss_epoch")
STEP_KEYS = ("step", "global_step", "iteration", "iter", "update", "num_steps",
             "steps", "batch")
DEFAULT_GLOBS = ("trainer_state.json", "*trainer_state*.json", "*history*.json",
                 "*log*.json", "*log*.jsonl", "*loss*.jsonl", "*loss*.csv",
                 "*log*.csv", "*metric*.csv", "*history*.csv", "*loss*.json")
SMOOTH_SENSITIVITY = (1, 3, 5, 9)


# ---------------------------------------------------------------------------
# Package import (the harness is the single source of truth for adapter names)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Loss-history parsing
# ---------------------------------------------------------------------------

def _num(x):
    """float(x) or None. Strings like '' , 'NA', 'nan' are None, never 0."""
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if v != v else v          # NaN -> None


def _records_from_json(obj) -> list[dict]:
    if isinstance(obj, dict):
        for k in ("log_history", "history", "logs", "records", "entries", "data"):
            v = obj.get(k)
            if isinstance(v, list):
                return [r for r in v if isinstance(r, dict)]
        # dict of parallel lists: {"step": [...], "loss": [...]}
        lists = {k: v for k, v in obj.items() if isinstance(v, list)}
        if lists:
            n = min(len(v) for v in lists.values())
            return [{k: v[i] for k, v in lists.items()} for i in range(n)]
        return []
    if isinstance(obj, list):
        return [r for r in obj if isinstance(r, dict)]
    return []


def _read_records(path: Path) -> list[dict]:
    """Parse one candidate file into a list of dict records."""
    try:
        if path.suffix.lower() == ".jsonl":
            recs = []
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(d, dict):
                    recs.append(d)
            return recs
        if path.suffix.lower() == ".json":
            return _records_from_json(json.loads(path.read_text(encoding="utf-8")))
        if path.suffix.lower() in (".csv", ".tsv"):
            delim = "\t" if path.suffix.lower() == ".tsv" else ","
            with path.open(newline="", encoding="utf-8") as fh:
                return [dict(r) for r in csv.DictReader(fh, delimiter=delim)]
    except Exception:
        return []
    return []


def _pick_key(records: list[dict], wanted: str | None,
              candidates: tuple[str, ...]) -> str | None:
    if wanted:
        return wanted if any(_num(r.get(wanted)) is not None for r in records) else None
    for c in candidates:
        if any(_num(r.get(c)) is not None for r in records):
            return c
    return None


def history_from_records(records: list[dict], loss_key: str | None,
                         step_key: str | None) -> tuple[list[tuple[int, float]], str, str]:
    """-> ([(step, loss), ...] sorted, loss_key_used, step_key_used)."""
    lk = _pick_key(records, loss_key, LOSS_KEYS)
    sk = _pick_key(records, step_key, STEP_KEYS)
    if lk is None or sk is None:
        return [], lk or "", sk or ""
    by_step: dict[int, float] = {}
    for r in records:
        s, v = _num(r.get(sk)), _num(r.get(lk))
        if s is None or v is None:
            continue
        by_step[int(round(s))] = v          # later record for a step wins
    return sorted(by_step.items()), lk, sk


def map_search_dirs(adapters, search_up: int) -> list[Path]:
    """Directories to search for a map's training log: the adapter dirs, their
    common parent, and up to `search_up` levels above it."""
    dirs: list[Path] = []
    paths = [Path(a.path) for a in adapters if a.path is not None]
    for p in paths:
        if p not in dirs:
            dirs.append(p)
    if paths:
        common = paths[0]
        for p in paths[1:]:
            while common not in p.parents and common != p:
                common = common.parent
        cur = common
        for _ in range(max(search_up, 0) + 1):
            if cur not in dirs:
                dirs.append(cur)
            if cur.parent == cur:
                break
            cur = cur.parent
    return dirs


def find_history(adapters, globs, loss_key, step_key, search_up):
    """Search a map's directories for the longest usable loss history.

    Returns (history, info_dict). Longest wins, because a trainer_state.json
    written at step N only contains the history up to step N.
    """
    seen: set[Path] = set()
    best: tuple[list, dict] = ([], {})
    tried: list[tuple[str, int]] = []
    for d in map_search_dirs(adapters, search_up):
        if not d.exists():
            continue
        for pattern in globs:
            for path in sorted(d.glob(pattern)):
                if path in seen or not path.is_file():
                    continue
                seen.add(path)
                recs = _read_records(path)
                hist, lk, sk = history_from_records(recs, loss_key, step_key)
                tried.append((str(path), len(hist)))
                if len(hist) > len(best[0]):
                    best = (hist, {"source": str(path), "loss_key": lk,
                                   "step_key": sk, "n_points": len(hist)})
    info = best[1] or {"source": "", "loss_key": "", "step_key": "", "n_points": 0}
    info["searched"] = tried
    info["dirs"] = [str(d) for d in map_search_dirs(adapters, search_up)]
    return best[0], info


def history_from_csv(path: Path, loss_key, step_key) -> dict[str, list[tuple[int, float]]]:
    """Explicit override CSV: columns map,step,loss (map matched by leaf too)."""
    with path.open(newline="", encoding="utf-8") as fh:
        rows = [dict(r) for r in csv.DictReader(fh)]
    if not rows:
        sys.exit(f"--loss-csv {path} has no rows.")
    map_col = next((c for c in ("map", "map_name", "adapter", "name")
                    if c in rows[0]), None)
    if map_col is None:
        sys.exit(f"--loss-csv {path} needs a 'map' column. Found: {list(rows[0])}")
    out: dict[str, dict[int, float]] = {}
    lk = _pick_key(rows, loss_key, LOSS_KEYS)
    sk = _pick_key(rows, step_key, STEP_KEYS)
    if lk is None or sk is None:
        sys.exit(f"--loss-csv {path}: could not find a loss column "
                 f"({loss_key or LOSS_KEYS}) and a step column "
                 f"({step_key or STEP_KEYS}). Found: {list(rows[0])}")
    for r in rows:
        s, v = _num(r.get(sk)), _num(r.get(lk))
        if s is None or v is None:
            continue
        out.setdefault(str(r[map_col]), {})[int(round(s))] = v
    return {k: sorted(v.items()) for k, v in out.items()}


# ---------------------------------------------------------------------------
# Halfway selection
# ---------------------------------------------------------------------------

def smooth(hist: list[tuple[int, float]], w: int) -> list[tuple[int, float]]:
    """Centred moving average over logged points (not over steps)."""
    if w <= 1 or len(hist) < 2:
        return list(hist)
    steps = [s for s, _ in hist]
    vals = [v for _, v in hist]
    half = w // 2
    out = []
    for i in range(len(vals)):
        lo, hi = max(0, i - half), min(len(vals), i + half + 1)
        out.append((steps[i], sum(vals[lo:hi]) / (hi - lo)))
    return out


def loss_at(hist: list[tuple[int, float]], step: int, interpolate: bool = True):
    """Loss at an arbitrary step -> (value, how, step_gap)."""
    if not hist:
        return None, "none", None
    d = dict(hist)
    if step in d:
        return d[step], "exact", 0
    steps = sorted(d)
    if step < steps[0] or step > steps[-1]:
        s = min(steps, key=lambda x: abs(x - step))
        return d[s], "outside", abs(s - step)
    if not interpolate:
        s = min(steps, key=lambda x: abs(x - step))
        return d[s], "nearest", abs(s - step)
    lo = max(s for s in steps if s <= step)
    hi = min(s for s in steps if s >= step)
    if lo == hi:
        return d[lo], "exact", 0
    f = (step - lo) / (hi - lo)
    return d[lo] + f * (d[hi] - d[lo]), "interp", min(step - lo, hi - step)


def auto_window(hist, requested: int) -> int:
    """Window for the endpoint means. 0 = auto: wide enough to average out
    per-step noise on a densely logged run, 1 on a sparsely logged one."""
    if requested and requested > 0:
        return requested
    n = len(hist)
    interval = median_interval(hist)
    if interval > 1 or n < 40:
        return 1
    return max(1, min(25, n // 20))


def median_interval(hist) -> float:
    if len(hist) < 2:
        return 1.0
    gaps = sorted(hist[i + 1][0] - hist[i][0] for i in range(len(hist) - 1))
    return float(gaps[len(gaps) // 2])


def endpoints(raw, smoothed, start_window: int, end_window: int,
              end_at_step: int | None, interpolate: bool):
    """(L_start, L_end), always from the RAW curve so smoothing cannot move
    them. Only the optional --end-at-final point lookup is smoothed."""
    vals = [v for _, v in raw]
    n = len(vals)
    sw = max(1, min(start_window, n))
    ew = max(1, min(end_window, n))
    l_start = sum(vals[:sw]) / sw
    if end_at_step is not None:
        v, _, _ = loss_at(smoothed, end_at_step, interpolate)
        l_end = v if v is not None else sum(vals[-ew:]) / ew
    else:
        l_end = sum(vals[-ew:]) / ew
    return l_start, l_end


def choose(hist, candidate_steps, fraction, start_window, end_window,
           end_at_step, interpolate, w):
    """Pick the candidate step whose (smoothed) value is closest to target.

    Direction-agnostic: `span` may be negative (a falling loss) or positive (a
    rising rho); `progress` runs 0 (untrained) to 1 (fully trained) either way.
    """
    h = smooth(hist, w)
    l_start, l_end = endpoints(hist, h, start_window, end_window,
                               end_at_step, interpolate)
    span = l_end - l_start
    target = l_start + fraction * span
    rows = []
    for s in candidate_steps:
        v, how, gap = loss_at(h, s, interpolate)
        if v is None:
            continue
        prog = (v - l_start) / span if span else float("nan")
        rows.append({"step": s, "loss": v, "lookup": how, "step_gap": gap,
                     "progress": prog, "abs_gap_to_target": abs(v - target)})
    rows.sort(key=lambda r: (r["abs_gap_to_target"], r["step"]))
    # How many times does the smoothed curve cross the target? More than once
    # means the curve wanders back across it, so 'the halfway checkpoint' is
    # not a well-defined single point on this run.
    vals = [v for _, v in h]
    crossings = sum(1 for i in range(1, len(vals))
                    if (vals[i - 1] > target) != (vals[i] > target))
    return {"l_start": l_start, "l_end": l_end, "span": span, "target": target,
            "rows": rows, "best": rows[0] if rows else None,
            "crossings": crossings,
            "runner_up": rows[1] if len(rows) > 1 else None}


# ---------------------------------------------------------------------------
def leaf(name: str) -> str:
    return name.split("/")[-1].lower()


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter-dir", default="/mnt/g/Lora_psychLLM",
                    help="Root containing the PEFT adapters (same root the "
                         "final run used).")
    ap.add_argument("--maps", nargs="*", default=None,
                    help="Maps to select for, matched on the LAST path segment, "
                         "case-insensitively and exactly (as in run_eval's "
                         "--maps). Default: every map that has checkpoints.")
    ap.add_argument("--fraction", type=float, default=0.5,
                    help="Training progress the chosen checkpoint should have "
                         "reached, 0 = untrained, 1 = fully trained "
                         "(default 0.5 = halfway).")
    ap.add_argument("--start-window", type=int, default=0,
                    help="First logged points averaged into L_start. 0 = auto: "
                         "25 points on a per-step log, 1 on a sparse one.")
    ap.add_argument("--end-window", type=int, default=0,
                    help="Last logged points averaged into L_end. 0 = auto.")
    ap.add_argument("--end-at-final", action="store_true",
                    help="Pin L_end to the loss at the highest checkpoint step "
                         "rather than the last logged point.")
    ap.add_argument("--smooth", type=int, default=0,
                    help="Centred moving average, in LOGGED POINTS, applied "
                         "when reading a checkpoint's value off the curve "
                         "(never to L_start/L_end). 0 = auto: 25 points on a "
                         "per-step log, 1 on a sparse one. The report always "
                         "shows what other widths would have chosen.")
    ap.add_argument("--no-interpolate", action="store_true",
                    help="Require a logged point at the checkpoint step "
                         "(default: linear interpolation between neighbours).")
    ap.add_argument("--min-step", type=int, default=None,
                    help="Ignore checkpoints below this step as candidates.")
    ap.add_argument("--max-step", type=int, default=None,
                    help="Ignore checkpoints above this step as candidates.")
    ap.add_argument("--allow-final-as-halfway", action="store_true",
                    help="Let the final adapter itself be selected. Off by "
                         "default: the final is the comparison, not a candidate.")
    ap.add_argument("--fraction-tol", type=float, default=0.15,
                    help="Warn when the chosen checkpoint's progress is further "
                         "than this from --fraction (default 0.15).")
    ap.add_argument("--loss-csv", default=None,
                    help="Explicit loss history: CSV with map,step,loss.")
    ap.add_argument("--loss-glob", nargs="*", default=list(DEFAULT_GLOBS),
                    help="Filename patterns searched for a loss history.")
    ap.add_argument("--loss-key", default=None,
                    help=f"Metric field name (default: first of {LOSS_KEYS}). "
                         f"A metric that rises with training, e.g. 'rho', "
                         f"works too: the arithmetic is direction-agnostic.")
    ap.add_argument("--step-key", default=None,
                    help=f"Step field name (default: first of {STEP_KEYS}).")
    ap.add_argument("--search-up", type=int, default=2,
                    help="Levels above a map's adapter directories to search "
                         "for its training log (default 2).")
    ap.add_argument("--verify-final-run", nargs="*", default=None,
                    help="Run directory (or several) of the completed finals "
                         "runs. Checks that every selected map appears there "
                         "under the same map name, so the runs are comparable. "
                         "Pass all of them when instruments were administered "
                         "in separate runs.")
    ap.add_argument("--inspect", action="store_true",
                    help="Report only; write nothing.")
    ap.add_argument("--plot", action="store_true",
                    help="Write loss_curves.png (needs matplotlib).")
    ap.add_argument("--out", default="halfway_selection",
                    help="Output directory for the manifest and tables.")
    ap.add_argument("--package", default="psychllm_eval_v3")
    ap.add_argument("--project-dir", default="/home/lseak/Projects/psycLLM")
    args = ap.parse_args(argv)

    patient = import_pkg(args.package, "patient", args.project_dir)

    # ---- adapters -------------------------------------------------------
    adapters = patient.discover_adapters(args.adapter_dir, checkpoints="all")
    by_map: dict[str, list] = {}
    for a in adapters:
        by_map.setdefault(a.map_name, []).append(a)

    available = sorted({leaf(m) for m in by_map})
    wanted = None
    if args.maps:
        unknown = [m for m in args.maps if m.lower() not in available]
        if unknown:
            sys.exit(f"--maps: no such map {unknown}.\nAvailable: {available}")
        wanted = {m.lower() for m in args.maps}
    map_names = sorted(m for m in by_map if wanted is None or leaf(m) in wanted)

    override = (history_from_csv(Path(args.loss_csv).expanduser(),
                                 args.loss_key, args.step_key)
                if args.loss_csv else {})

    print("=" * 78)
    print("HALFWAY-CHECKPOINT SELECTION  (loss-based)")
    print(f"  adapter root : {args.adapter_dir}")
    print(f"  target       : progress {args.fraction:g} "
          f"(0 = untrained, 1 = fully trained)")
    print(f"  smoothing    : {args.smooth if args.smooth else 'auto'} logged "
          f"point(s), lookup only   "
          f"interpolation: {'off' if args.no_interpolate else 'on'}")
    print(f"  maps         : {len(map_names)}")
    print("=" * 78)

    selections, skipped, candidate_tables = [], [], {}

    for m in map_names:
        group = by_map[m]
        finals = [a for a in group if a.is_final]
        ckpts = sorted((a for a in group if a.step is not None),
                       key=lambda a: a.step)
        print(f"\n### {m}")
        print(f"    adapters: {len(finals)} final, {len(ckpts)} checkpoint(s)"
              + (f"  steps {[a.step for a in ckpts]}" if ckpts else ""))

        cand = list(ckpts)
        if args.min_step is not None:
            cand = [a for a in cand if a.step >= args.min_step]
        if args.max_step is not None:
            cand = [a for a in cand if a.step <= args.max_step]
        if args.allow_final_as_halfway and finals and ckpts:
            cand = cand + [finals[0]]
        if not cand:
            print("    SKIPPED: no checkpoint adapters to choose from.")
            skipped.append({"map": m, "reason": "no_checkpoints"})
            continue

        hist, info = [], {}
        if override:
            hist = (override.get(m) or override.get(leaf(m))
                    or override.get(m.split("/")[-1]) or [])
            info = {"source": args.loss_csv, "loss_key": "(csv)",
                    "step_key": "(csv)", "n_points": len(hist), "searched": []}
            if not hist:
                print(f"    note: no rows for this map in {args.loss_csv}; "
                      f"falling back to the training logs on disk.")
        if not hist:
            hist, info = find_history(group, args.loss_glob, args.loss_key,
                                      args.step_key, args.search_up)
        if not hist:
            print("    SKIPPED: no loss history found.")
            if info.get("searched"):
                for f, n in info["searched"][:8]:
                    print(f"       file {f}  ({n} usable points)")
            else:
                print("       no file matched --loss-glob in:")
                for d in info.get("dirs", [])[:8]:
                    print(f"         {d}")
            print("       -> pass --loss-csv, or widen --loss-glob/--search-up.")
            skipped.append({"map": m, "reason": "no_loss_history",
                            "searched": [p for p, _ in info.get("searched", [])]})
            continue

        print(f"    loss log: {info['source']}  ({info['n_points']} points, "
              f"keys {info['step_key']}/{info['loss_key']}, "
              f"steps {hist[0][0]}..{hist[-1][0]})")

        # Auto-resolve the windows and the smoothing width from how densely
        # this map's run was logged, and report what they resolved to.
        interval = median_interval(hist)
        sw = auto_window(hist, args.start_window)
        ew = auto_window(hist, args.end_window)
        w = auto_window(hist, args.smooth)
        sweep = ((1, 11, 25, 51) if interval <= 1 and len(hist) >= 200
                 else SMOOTH_SENSITIVITY)
        print(f"    logging every {interval:g} step(s); windows "
              f"L_start={sw}, L_end={ew}; smoothing={w} point(s) "
              f"(~{w * interval:g} steps)")

        end_at = (max(a.step for a in ckpts) if args.end_at_final and ckpts
                  else None)
        cand_steps = [a.step if a.step is not None else max(s for s, _ in hist)
                      for a in cand]
        by_step_adapter = {}
        for a, st in zip(cand, cand_steps):
            # a checkpoint wins over the final if they land on the same step
            if st not in by_step_adapter or a.step is not None:
                by_step_adapter[st] = a

        res = choose(hist, sorted(by_step_adapter), args.fraction, sw, ew,
                     end_at, not args.no_interpolate, w)
        if res["best"] is None:
            print("    SKIPPED: no candidate step could be located on the "
                  "loss curve.")
            skipped.append({"map": m, "reason": "no_loss_at_candidates"})
            continue
        if not abs(res["span"]) > 1e-12:
            print(f"    SKIPPED: the metric did not change over training "
                  f"(L_start={res['l_start']:.4f}, L_end={res['l_end']:.4f}).")
            skipped.append({"map": m, "reason": "no_metric_change"})
            continue

        best = res["best"]
        chosen = by_step_adapter[best["step"]]
        print(f"    L_start={res['l_start']:+.4f}  L_end={res['l_end']:+.4f}  "
              f"target={res['target']:+.4f}  "
              f"(curve crosses the target {res['crossings']}x)")
        print(f"    CHOSEN  step {best['step']}  value={best['loss']:+.4f} "
              f"({best['lookup']}"
              + (f", {best['step_gap']} steps from a logged point"
                 if best["step_gap"] else "") + ")")
        print(f"            progress {best['progress']:.3f}  ->  {chosen.name}")
        if res["runner_up"]:
            r = res["runner_up"]
            print(f"    runner-up step {r['step']} "
                  f"(progress {r['progress']:.3f}, "
                  f"|Δ| {r['abs_gap_to_target']:.4f} vs "
                  f"{best['abs_gap_to_target']:.4f})")

        warnings = []
        if abs(best["progress"] - args.fraction) > args.fraction_tol:
            warnings.append(
                f"progress {best['progress']:.3f} is >{args.fraction_tol:g} "
                f"from {args.fraction:g}; the checkpoint grid is too coarse "
                f"around the halfway point of this curve")
        if res["crossings"] > 1:
            warnings.append(
                f"the smoothed curve crosses the target {res['crossings']} "
                f"times, so 'the halfway checkpoint' is not a single well-"
                f"defined point here; widen --smooth or inspect the curve")
        if best["lookup"] in ("outside", "nearest") and best["step_gap"]:
            warnings.append(
                f"no logged loss at step {best['step']}; used the "
                f"{best['lookup']} point {best['step_gap']} steps away")
        if not finals:
            warnings.append("this map has no final adapter, so there is "
                            "nothing to compare the halfway checkpoint against")

        # sensitivity to smoothing and to the step-halfway definition
        sens = {}
        for ww in sweep:
            r = choose(hist, sorted(by_step_adapter), args.fraction, sw, ew,
                       end_at, not args.no_interpolate, ww)
            sens[f"smooth{ww}"] = r["best"]["step"] if r["best"] else None
        mid_step = (min(by_step_adapter) + max(by_step_adapter)) / 2
        sens["step_halfway"] = min(by_step_adapter, key=lambda s: abs(s - mid_step))
        print("    sensitivity: " + "  ".join(f"{k}={v}" for k, v in sens.items()))
        smooth_alt = sorted({v for k, v in sens.items()
                             if k.startswith("smooth") and v is not None})
        if len(smooth_alt) > 1:
            warnings.append(f"the choice depends on smoothing: {smooth_alt}. "
                            f"The loss curve is noisy here; set --smooth "
                            f"deliberately rather than taking the default.")
        if sens["step_halfway"] != best["step"]:
            print(f"    note: halfway BY STEP COUNT would be step "
                  f"{sens['step_halfway']} (loss at that step is "
                  f"{loss_at(smooth(hist, w), sens['step_halfway'], not args.no_interpolate)[0]:+.4f}, "
                  f"progress {(loss_at(smooth(hist, w), sens['step_halfway'], not args.no_interpolate)[0] - res['l_start']) / res['span']:.3f}). "
                  f"This selection is loss-based, as asked.")
        for w in warnings:
            print(f"    WARNING: {w}")

        candidate_tables[m] = res["rows"]
        selections.append({
            "map": m,
            "leaf": leaf(m),
            "adapter_name": chosen.name,
            "adapter_path": str(chosen.path),
            "step": best["step"],
            "loss": best["loss"],
            "loss_lookup": best["lookup"],
            "loss_step_gap": best["step_gap"],
            "progress": best["progress"],
            "target_loss": res["target"],
            "loss_start": res["l_start"],
            "loss_end": res["l_end"],
            "n_candidates": len(res["rows"]),
            "target_crossings": res["crossings"],
            "smooth_points": w,
            "start_window": sw,
            "end_window": ew,
            "log_interval": interval,
            "runner_up_step": res["runner_up"]["step"] if res["runner_up"] else None,
            "final_adapter_name": finals[0].name if finals else None,
            "final_adapter_path": str(finals[0].path) if finals else None,
            "max_checkpoint_step": max(a.step for a in ckpts) if ckpts else None,
            "loss_source": info["source"],
            "loss_key": info["loss_key"],
            "step_key": info["step_key"],
            "sensitivity": sens,
            "warnings": warnings,
        })

    # ---- comparability with the finals run ------------------------------
    if args.verify_final_run:
        seen: set[str] = set()
        print("\n" + "-" * 78)
        print("COMPARABILITY CHECK against the finals run(s)")
        for raw_dir in args.verify_final_run:
            tdir = Path(raw_dir).expanduser()
            tdir = tdir / "transcripts" if (tdir / "transcripts").is_dir() else tdir
            here = set()
            if tdir.is_dir():
                for d in sorted(tdir.iterdir()):
                    if d.is_dir():
                        mp, _, _ = patient.parse_adapter_name(
                            d.name.replace("__", "/"))
                        here.add(mp)
            print(f"  {tdir}  ({len(here)} condition folder(s))")
            if not here:
                print("    WARNING: no transcript folders found there.")
            seen |= here
        for s in selections:
            ok = s["map"] in seen
            print(f"  {s['map']:<45} {'found' if ok else 'NOT FOUND'} in the "
                  f"finals run")
            if not ok:
                s["warnings"].append(
                    "map name absent from the finals run; the comparison "
                    "script will not be able to pair them")
        extra = sorted(x for x in seen
                       if x not in {s["map"] for s in selections}
                       and x != getattr(patient, "BASE_CONDITION", "base"))
        if extra:
            print(f"  (finals run also has, not selected here: {extra})")

    # ---- summary --------------------------------------------------------
    print("\n" + "=" * 78)
    print(f"SELECTED {len(selections)} map(s); skipped {len(skipped)}.")
    if selections:
        print(f"  {'map':<40} {'step':>8} {'value':>9} {'progress':>9}")
        for s in selections:
            print(f"  {s['map']:<40} {s['step']:>8} {s['loss']:>+9.4f} "
                  f"{s['progress']:>9.3f}")
    for s in skipped:
        print(f"  SKIPPED {s['map']}: {s['reason']}")
    flagged = [s for s in selections if s["warnings"]]
    if flagged:
        print(f"\n  {len(flagged)} map(s) carry warnings above - read them "
              f"before running.")

    if args.inspect:
        print("\n[inspect] nothing written. Drop --inspect to write the manifest.")
        return 0
    if not selections:
        sys.exit("Nothing selected; no manifest written.")

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "adapter_root": str(Path(args.adapter_dir).expanduser().resolve()),
        "fraction": args.fraction,
        "smooth": args.smooth,
        "start_window": args.start_window,
        "end_window": args.end_window,
        "end_at_final": args.end_at_final,
        "interpolate": not args.no_interpolate,
        "allow_final_as_halfway": args.allow_final_as_halfway,
        "package": args.package,
        "selections": selections,
        "skipped": skipped,
    }
    mpath = out / "halfway_selection.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    cols = ["map", "leaf", "adapter_name", "adapter_path", "step", "loss",
            "progress", "target_loss", "loss_start", "loss_end",
            "loss_lookup", "loss_step_gap", "target_crossings", "runner_up_step",
            "max_checkpoint_step", "final_adapter_name", "loss_key",
            "smooth_points", "start_window", "end_window", "log_interval",
            "loss_source"]
    with (out / "halfway_checkpoints.csv").open("w", newline="",
                                                encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wtr.writeheader()
        for s in selections:
            wtr.writerow(s)
    for m, rows in candidate_tables.items():
        safe = m.replace("/", "__")
        with (out / f"candidates_{safe}.csv").open("w", newline="",
                                                   encoding="utf-8") as fh:
            wtr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wtr.writeheader()
            wtr.writerows(rows)

    if args.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            n = len(selections)
            ncol = 3 if n > 2 else max(n, 1)
            nrow = (n + ncol - 1) // ncol
            fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.2 * nrow),
                                     squeeze=False)
            for i, s in enumerate(selections):
                ax = axes[i // ncol][i % ncol]
                hist = (override.get(s["map"])
                        or find_history(by_map[s["map"]], args.loss_glob,
                                        args.loss_key, args.step_key,
                                        args.search_up)[0])
                h = smooth(hist, s.get("smooth_points", 1))
                ax.plot([x for x, _ in h], [y for _, y in h], lw=1.2,
                        color="#444444")
                ax.axhline(s["target_loss"], ls="--", lw=1, color="grey")
                ax.scatter([s["step"]], [s["loss"]], color="#cc3311", zorder=5)
                ax.set_title(f"{s['leaf']}  step {s['step']} "
                             f"(progress {s['progress']:.2f})", fontsize=9)
                ax.set_xlabel("step"); ax.set_ylabel("loss")
            for j in range(n, nrow * ncol):
                axes[j // ncol][j % ncol].set_visible(False)
            fig.tight_layout()
            fig.savefig(out / "loss_curves.png", dpi=130, bbox_inches="tight")
            plt.close(fig)
        except Exception as e:                                  # noqa: BLE001
            print(f"[plot] skipped: {type(e).__name__}: {e}")

    print(f"\nWritten to {out}/")
    print(f"  manifest : {mpath}")
    print(f"  table    : {out / 'halfway_checkpoints.csv'}")
    print("\nNext:")
    print(f"  python run_halfway.py --selection {mpath} --out <halfway run dir>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
