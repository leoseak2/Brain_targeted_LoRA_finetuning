#!/usr/bin/env python
"""Does the halfway checkpoint already carry the effect the final adapter shows?

Compares two runs -- the finals run you have, and the halfway-
checkpoint run produced by run_halfway.py -- on PHQ-8, GAD-7 and EQ-10.

Method
------
Extraction is not reimplemented here: quick_number_check.py is imported and its
`load_rows` / `bh` are called, so a response scores exactly as it does in the
run you have already looked at (first integer in the reply; a reply with no
integer is null, an out-of-range integer is OOR, and neither is silently turned
into a 0).

EQ-10 replies are converted from the agreement level (0-3) to EQ points (0-2)
with the package's own published rubric (eq_scoring.eq_points, forward items 1 2 4 6 9
/ reverse 3 5 7 8 10), and are handled exactly as eq_quick_check.py handles
them, so the numbers here and in eq_stats_vs_base.csv are the same quantity:
an unreadable reply scores 0 points, and an administration missing any item is
dropped rather than contributing a partial total. --eq-mode valid switches to
the alternative (nulls excluded, mean over the readable items rescaled), which
is gentler on a degenerate checkpoint but no longer matches your finals tables.

The unit of analysis is the ADMINISTRATION, not the item: each transcript is
collapsed to its mean item score first. Item replies within an administration
are not independent (ICC ~ 0.5 in this harness), so treating them as such would
shrink the standard errors roughly two-fold. Mean x n_items recovers the
familiar total scale.

For every (instrument, temperature, map):

    effect_final    = mean(final adapter)    - mean(base)
    effect_halfway  = mean(halfway ckpt)     - mean(base)
    recovery        = effect_halfway / effect_final

with Hedges' g and Cliff's delta for each effect, Mann-Whitney p (BH-corrected
across maps within instrument x temperature), a bootstrap CI on the recovery
ratio, and a direct halfway-vs-final test. Across maps, the correlation and the
through-origin slope of effect_halfway on effect_final answer the question at
the level that matters for the RSA: is the halfway checkpoint a scaled-down
version of the final pattern, or a different pattern?

Usage
-----
    python halfway_compare.py \
        --final-run    /mnt/g/Lora_psychLLM/runs/2026-07-22_phqgad \
                       /mnt/g/Lora_psychLLM/runs/2026-08-01_eq10 \
        --halfway-run  /mnt/g/Lora_psychLLM/runs/halfway_2026-08-18 \
        --selection    /mnt/g/Lora_psychLLM/runs/halfway_selection/halfway_selection.json \
        --instruments phq8 gad7 eq10 \
        --out /mnt/g/Lora_psychLLM/runs/halfway_2026-08-18/compare

Outputs (in --out)
------------------
    per_administration.csv   one row per transcript: mean item score, nulls
    cell_summary.csv         n / mean / sd / null rate per run x map x inst x T
    effects.csv              each run's effect vs base, with g, delta, p, p_BH
    recovery.csv             effect_halfway / effect_final, bootstrap CI
    coupling.csv             across-map correlation and slope, per inst x T
    item_profiles.csv        per-item means and the profile correlation
    effect_final_vs_halfway.png, recovery_by_map.png
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy import stats as sps
except Exception:                                              # noqa: BLE001
    sps = None


# ---------------------------------------------------------------------------
# Imports of the code that must not be duplicated
# ---------------------------------------------------------------------------

def load_qnc(explicit: str | None):
    cands = [Path(explicit).expanduser()] if explicit else [
        Path(__file__).with_name("quick_number_check.py"),
        Path.cwd() / "quick_number_check.py",
    ]
    path = next((c for c in cands if c.exists()), None)
    if path is None:
        sys.exit("quick_number_check.py not found "
                 f"({[str(c) for c in cands]}). Pass --quick-number-check PATH. "
                 "It is imported so extraction is identical to your other runs.")
    spec = importlib.util.spec_from_file_location("quick_number_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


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
# Effect sizes
# ---------------------------------------------------------------------------

def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return float("nan")
    sp2 = ((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2)
    if sp2 <= 0:
        return float("nan")
    d = (a.mean() - b.mean()) / np.sqrt(sp2)
    df = n1 + n2 - 2
    return d * (1.0 - 3.0 / (4.0 * df - 1.0))          # Hedges' correction


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return float("nan")
    diff = a[:, None] - b[None, :]
    return float((np.sign(diff)).sum() / (len(a) * len(b)))


def mwu_p(a, b) -> float:
    if sps is None or len(a) < 1 or len(b) < 1:
        return float("nan")
    try:
        return float(sps.mannwhitneyu(a, b, alternative="two-sided")[1])
    except Exception:                                          # noqa: BLE001
        return float("nan")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_run(qnc, run_dirs, instruments, mode, lo, hi, label) -> pd.DataFrame:
    """Load one side of the comparison from one or more run directories.

    Instruments are often administered in separate runs, so a side may be
    spread over several folders. Rows carry `source_run` so provenance survives
    into per_administration.csv, and a cell that appears in more than one
    folder is kept ONCE (first folder listed wins) rather than silently
    contributing twice to the same mean.
    """
    frames = []
    for run_dir in run_dirs:
        tdir = qnc.find_transcripts(Path(run_dir).expanduser())
        df, skipped = qnc.load_rows(tdir, list(instruments), mode, lo, hi)
        if df.empty:
            print(f"[load] {label:<8} {'':>8}  no {instruments} rows under {tdir}")
            continue
        df["source_run"] = str(run_dir)
        found = sorted(set(df["instrument"]))
        print(f"[load] {label:<8} {len(df):>8,} item replies from {tdir} "
              f"({skipped} partial files skipped)  instruments: "
              f"{' '.join(found)}")
        frames.append(df)
    if not frames:
        sys.exit(f"No item replies for {instruments} in any {label} run "
                 f"directory: {list(run_dirs)}")
    out = pd.concat(frames, ignore_index=True)
    out["run"] = label

    keys = ["map", "step", "instrument", "temperature", "rep", "item"]
    dup = out.duplicated(subset=keys, keep="first")
    if dup.any():
        offenders = (out[out.duplicated(subset=keys, keep=False)]
                     .groupby(["instrument", "source_run"]).size())
        print(f"[load] {label}: {int(dup.sum()):,} duplicated item replies "
              f"across the folders given; keeping the first folder listed. "
              f"Overlap by instrument and folder:")
        for (inst, src), n in offenders.items():
            print(f"          {inst:<8} {n:>7,}  {src}")
        print("       If those folders are different administrations of the "
              "same cells, pass only one of them: pooling them here would "
              "mix runs inside a single mean.")
        out = out[~dup].copy()

    # which folder each instrument actually came from, for the record
    prov = (out.groupby(["instrument", "source_run"])["rep"].size()
               .reset_index(name="n_rows"))
    for _, r in prov.iterrows():
        print(f"[load] {label:<8} {r['instrument']:<8} <- {r['source_run']}")
    return out


def to_unit_scores(df: pd.DataFrame, instruments_map) -> pd.DataFrame:
    """Add `unit_score`: 0-3 Likert for PHQ/GAD, 0-2 EQ points for EQ-10.

    Nulls and out-of-range values stay NaN in unit_score and are counted
    separately -- they are never folded into a 0.
    """
    from_pkg_eq_points = instruments_map["_eq_points"]
    eq_mode = instruments_map.get("_eq_mode", "complete")
    out = []
    for key, g in df.groupby("instrument", sort=False):
        g = g.copy()
        g["readable"] = g["kind"] == "score"
        if key == "eq10":
            inst = instruments_map["eq10"]
            g["unit_score"] = np.nan
            g.loc[g["readable"], "unit_score"] = [
                from_pkg_eq_points(int(it), int(v), inst.reverse_items)
                for it, v in zip(g.loc[g["readable"], "item"],
                                 g.loc[g["readable"], "value"])
            ]
            if eq_mode == "complete":
                # eq_quick_check's rubric: an unreadable reply scores 0 points
                # either way. Awarding a reverse item full marks for noise would
                # manufacture empathy; the administration is dropped below in
                # any case, so this only affects the counts.
                g["unit_score"] = g["unit_score"].fillna(0.0)
        else:
            g["unit_score"] = g["score"]
        out.append(g)
    return pd.concat(out, ignore_index=True)


def per_administration(df: pd.DataFrame, instruments_map) -> pd.DataFrame:
    """Collapse each transcript to its mean item score (the independent unit)."""
    keys = ["run", "map", "step", "instrument", "temperature", "rep"]
    df = df.copy()
    if "source_run" not in df.columns:
        df["source_run"] = ""
    df["step"] = df["step"].astype("float")           # NaN for finals / base
    eq_mode = instruments_map.get("_eq_mode", "complete")
    rows = []
    for k, g in df.groupby(keys, dropna=False):
        rec = dict(zip(keys, k))
        inst_key = rec["instrument"]
        n_items = instruments_map[inst_key].n_items
        readable = g["readable"]
        valid = g["unit_score"].notna()
        complete = bool(readable.sum() == n_items == len(g))
        if inst_key == "eq10" and eq_mode == "complete":
            # One EQ total per administration, and only from a complete one:
            # a partial total is not comparable to a full one. This is what
            # eq_quick_check.py reports.
            mean_item = float(g["unit_score"].sum()) / n_items if complete else np.nan
        else:
            mean_item = (float(g.loc[valid, "unit_score"].mean())
                         if valid.any() else np.nan)
        rec.update({
            "source_run": "; ".join(sorted(set(g["source_run"].astype(str)))),
            "n_items_seen": len(g),
            "n_items_expected": n_items,
            "n_valid": int(valid.sum()),
            "n_readable": int(readable.sum()),
            "complete": complete,
            "n_null": int((g["kind"] == "null").sum()),
            "n_oor": int((g["kind"] == "oor").sum()),
            "mean_item": mean_item,
            "total_complete": (float(g.loc[readable, "unit_score"].sum())
                               if complete else np.nan),
            "max_item_score": instruments_map[inst_key].max_item_score,
        })
        rec["total_scaled"] = rec["mean_item"] * n_items
        rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def cell_values(adm: pd.DataFrame, run, mp, inst, temp) -> np.ndarray:
    sel = adm[(adm["run"] == run) & (adm["map"] == mp)
              & (adm["instrument"] == inst)
              & (np.isclose(adm["temperature"], temp))]
    return sel["mean_item"].dropna().to_numpy(float)


def bootstrap_recovery(a_half, a_final, b_half, b_final, n_boot, rng,
                       shared_base: bool):
    """Percentile CIs for effect_half, effect_final and their ratio.

    When both effects are measured against the SAME baseline sample, that
    sample is resampled once per draw, so the shared baseline noise cancels in
    the ratio exactly as it does in the point estimate.
    """
    if min(len(a_half), len(a_final), len(b_half), len(b_final)) < 2:
        return {}
    ef, eh, ratio = [], [], []
    for _ in range(n_boot):
        h = rng.choice(a_half, len(a_half), replace=True)
        f = rng.choice(a_final, len(a_final), replace=True)
        if shared_base:
            bb = rng.choice(b_final, len(b_final), replace=True)
            bh_ = bf_ = bb.mean()
        else:
            bh_ = rng.choice(b_half, len(b_half), replace=True).mean()
            bf_ = rng.choice(b_final, len(b_final), replace=True).mean()
        e_f, e_h = f.mean() - bf_, h.mean() - bh_
        ef.append(e_f); eh.append(e_h)
        ratio.append(e_h / e_f if e_f != 0 else np.nan)
    ef, eh, ratio = np.array(ef), np.array(eh), np.array(ratio)
    r = ratio[np.isfinite(ratio)]
    return {
        "eff_final_lo": float(np.percentile(ef, 2.5)),
        "eff_final_hi": float(np.percentile(ef, 97.5)),
        "eff_half_lo": float(np.percentile(eh, 2.5)),
        "eff_half_hi": float(np.percentile(eh, 97.5)),
        "recovery_lo": float(np.percentile(r, 2.5)) if len(r) else np.nan,
        "recovery_hi": float(np.percentile(r, 97.5)) if len(r) else np.nan,
        "p_same_sign": float(np.mean(np.sign(eh) == np.sign(ef))),
        "final_effect_excludes_zero": bool(
            np.percentile(ef, 2.5) > 0 or np.percentile(ef, 97.5) < 0),
        "half_effect_excludes_zero": bool(
            np.percentile(eh, 2.5) > 0 or np.percentile(eh, 97.5) < 0),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final-run", required=True, nargs="+",
                    help="Run directory (or several) of the completed finals "
                         "runs. Give one per folder when instruments were "
                         "administered in separate runs; they are merged, and "
                         "a cell present in two folders is taken from the "
                         "first listed.")
    ap.add_argument("--halfway-run", required=True, nargs="+",
                    help="Run directory (or several) written by run_halfway.py.")
    ap.add_argument("--selection", default=None,
                    help="halfway_selection.json, for cross-checking the steps "
                         "that were actually administered.")
    ap.add_argument("--instruments", nargs="*", default=["phq8", "gad7", "eq10"])
    ap.add_argument("--baseline", default="base",
                    help="Map name of the no-adapter condition (default base).")
    ap.add_argument("--exclude-maps", nargs="*", default=None,
                    help="Drop these maps (leaf name, case-insensitive). Use "
                         "for a map whose replies degenerated on one "
                         "instrument: run that instrument separately with the "
                         "map excluded, rather than letting a mostly-unusable "
                         "condition into the aggregates.")
    ap.add_argument("--base-mode", choices=["own", "final", "halfway"],
                    default="own",
                    help="Which run's baseline each effect is measured against. "
                         "'own' uses each run's own base and falls back to the "
                         "other run's when a run has none (the default, since "
                         "run_halfway does not regenerate the baseline).")
    ap.add_argument("--temperatures", nargs="*", type=float, default=None,
                    help="Restrict to these temperatures (default: all shared).")
    ap.add_argument("--mode", choices=["first", "first_in_range"], default="first",
                    help="Extraction mode; must match the mode you used for the "
                         "finals run (quick_number_check default is 'first').")
    ap.add_argument("--min-score", type=int, default=0)
    ap.add_argument("--max-score", type=int, default=3)
    ap.add_argument("--eq-mode", choices=["complete", "valid"], default="complete",
                    help="EQ-10 handling. 'complete' (default) matches "
                         "eq_quick_check.py: unreadable replies score 0 points "
                         "and only administrations with all 10 items usable "
                         "contribute a total. 'valid' averages the readable "
                         "items instead.")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-admins", type=int, default=10,
                    help="Warn when a cell has fewer administrations than this.")
    ap.add_argument("--out", default=None,
                    help="Output directory (default: <halfway-run>/compare).")
    ap.add_argument("--quick-number-check", default=None,
                    help="Path to quick_number_check.py.")
    ap.add_argument("--package", default="psychllm_eval_v3")
    ap.add_argument("--project-dir", default="/home/lseak/Projects/psycLLM")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)

    qnc, qnc_path = load_qnc(args.quick_number_check)
    instruments_mod = import_pkg(args.package, "instruments", args.project_dir)
    eq_scoring = import_pkg(args.package, "eq_scoring", args.project_dir)
    INSTRUMENTS = instruments_mod.INSTRUMENTS
    unknown = [i for i in args.instruments if i not in INSTRUMENTS]
    if unknown:
        sys.exit(f"Unknown instrument(s) {unknown}. "
                 f"Available: {sorted(INSTRUMENTS)}")
    imap = {k: INSTRUMENTS[k] for k in args.instruments}
    imap["_eq_points"] = eq_scoring.eq_points
    imap["_eq_mode"] = args.eq_mode

    final_dirs = [Path(d).expanduser() for d in args.final_run]
    half_dirs = [Path(d).expanduser() for d in args.halfway_run]
    overlap = ({d.resolve() for d in final_dirs}
               & {d.resolve() for d in half_dirs})
    if overlap:
        sys.exit(f"The same directory was given as both a finals run and a "
                 f"halfway run: {sorted(str(d) for d in overlap)}. Each side "
                 f"must be its own set of folders.")
    out = Path(args.out).expanduser() if args.out else (half_dirs[0] / "compare")
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("HALFWAY vs FINAL  (administration-level)")
    print(f"  extraction : {qnc_path}  mode={args.mode} "
          f"range=[{args.min_score},{args.max_score}]")
    if "eq10" in args.instruments:
        print(f"  eq-10      : --eq-mode {args.eq_mode}"
              + ("  (matches eq_quick_check.py)" if args.eq_mode == "complete"
                 else "  (does NOT match eq_quick_check.py)"))
    for i, d in enumerate(final_dirs):
        print(f"  final run  : {d}" if i == 0 else f"               {d}")
    for i, d in enumerate(half_dirs):
        print(f"  halfway run: {d}" if i == 0 else f"               {d}")
    print("=" * 78)

    raw = pd.concat([
        load_run(qnc, final_dirs, args.instruments, args.mode,
                 args.min_score, args.max_score, "final"),
        load_run(qnc, half_dirs, args.instruments, args.mode,
                 args.min_score, args.max_score, "halfway"),
    ], ignore_index=True)
    if args.exclude_maps:
        drop = {m.lower() for m in args.exclude_maps}
        mask = raw["map"].map(lambda m: str(m).split("/")[-1].lower() in drop)
        if mask.any():
            print(f"[load] excluding {sorted(set(raw.loc[mask, 'map']))} "
                  f"({int(mask.sum()):,} item replies) at your request")
        else:
            print(f"[load] --exclude-maps {args.exclude_maps} matched nothing")
        raw = raw[~mask].copy()
    raw = to_unit_scores(raw, imap)
    adm = per_administration(raw, imap)

    # ---- structural checks ----------------------------------------------
    print("\n-- checks " + "-" * 67)
    problems = []
    fin_maps = sorted(set(adm[(adm["run"] == "final")
                              & (adm["map"] != args.baseline)]["map"]))
    half_maps = sorted(set(adm[(adm["run"] == "halfway")
                               & (adm["map"] != args.baseline)]["map"]))
    only_final = [m for m in fin_maps if m not in half_maps]
    only_half = [m for m in half_maps if m not in fin_maps]
    if only_half:
        problems.append(f"maps present only in the halfway run: {only_half}")
    if only_final:
        print(f"  note: finals-run maps not in the halfway run (ignored): "
              f"{only_final}")
    maps = [m for m in fin_maps if m in half_maps]
    print(f"  paired maps : {len(maps)}")
    for inst in args.instruments:
        for run in ("final", "halfway"):
            if adm[(adm["run"] == run) & (adm["instrument"] == inst)].empty:
                problems.append(f"no {inst} transcripts in the {run} run; that "
                                f"instrument is dropped from the comparison")

    stepful = adm[(adm["run"] == "final") & (adm["map"] != args.baseline)
                  & adm["step"].notna()]
    if not stepful.empty:
        problems.append(
            "the finals run contains checkpoint rows (non-empty step) for "
            f"{sorted(set(stepful['map']))}: those are not final adapters, so "
            "the 'final' side of this comparison is not the endpoint")
    stepless = adm[(adm["run"] == "halfway") & (adm["map"] != args.baseline)
                   & adm["step"].isna()]
    if not stepless.empty:
        problems.append(
            "the halfway run contains rows with no step for "
            f"{sorted(set(stepless['map']))}: a final adapter may have been "
            "administered instead of a checkpoint")

    multi = (adm[adm["step"].notna()]
             .groupby(["run", "map", "instrument", "temperature"])["step"]
             .nunique())
    for k, n in multi[multi > 1].items():
        problems.append(f"{k[0]}/{k[1]} {k[2]} T={k[3]:g} contains {n} different "
                        f"checkpoint steps; they would be pooled into one cell")

    sel_path = Path(args.selection).expanduser() if args.selection else None
    if sel_path is not None and not sel_path.exists():
        print(f"  manifest    : {sel_path} not found; skipping the step "
              f"cross-check. Everything else is unaffected.")
        sel_path = None
    if sel_path is not None:
        man = json.loads(sel_path.read_text(encoding="utf-8"))
        want = {s["map"]: int(s["step"]) for s in man.get("selections", [])}
        got = (adm[(adm["run"] == "halfway") & adm["step"].notna()]
               .groupby("map")["step"].apply(lambda s: sorted(set(s.astype(int)))))
        for m, steps in got.items():
            if m in want and steps != [want[m]]:
                problems.append(f"{m}: manifest says step {want[m]}, "
                                f"transcripts have {steps}")
        print(f"  manifest    : {len(want)} selection(s); steps "
              + ", ".join(f"{k.split('/')[-1]}={v}" for k, v in
                          sorted(want.items())))

    # baseline availability
    have_base = {r: not adm[(adm["run"] == r)
                            & (adm["map"] == args.baseline)].empty
                 for r in ("final", "halfway")}
    print(f"  baseline    : final={'yes' if have_base['final'] else 'no'}, "
          f"halfway={'yes' if have_base['halfway'] else 'no'}")
    if not any(have_base.values()):
        sys.exit(f"Neither run contains the '{args.baseline}' condition; "
                 f"effects cannot be computed. Re-run with --baseline <name>.")
    if have_base["final"] and have_base["halfway"]:
        # With matched settings and seeds the two baselines are the same frozen
        # model and should agree to within sampling noise, so the gap is
        # tested against its own standard error rather than a fixed cutoff.
        for inst in args.instruments:
            for t in sorted(set(adm["temperature"])):
                bf = cell_values(adm, "final", args.baseline, inst, t)
                bh_ = cell_values(adm, "halfway", args.baseline, inst, t)
                if len(bf) > 1 and len(bh_) > 1:
                    d = bh_.mean() - bf.mean()
                    se = float(np.sqrt(bf.var(ddof=1) / len(bf)
                                       + bh_.var(ddof=1) / len(bh_)))
                    z = d / se if se > 0 else np.inf if d else 0.0
                    if abs(z) > 3:
                        problems.append(
                            f"the two runs' baselines disagree for {inst} "
                            f"T={t:g}: {d:+.3f} mean item score (z={z:+.1f}). "
                            f"The no-adapter condition should be identical; "
                            f"check that generation settings and seeds match.")

    temps = sorted(set(adm["temperature"]))
    if args.temperatures:
        temps = [t for t in temps
                 if any(np.isclose(t, x) for x in args.temperatures)]
    print(f"  temperatures: {[f'{t:g}' for t in temps]}")

    # cell sizes
    cells = (adm.groupby(["run", "map", "instrument", "temperature"])
                .agg(n_admin=("mean_item", "size"),
                     n_usable=("mean_item", lambda s: int(s.notna().sum())),
                     mean_item=("mean_item", "mean"),
                     sd_item=("mean_item", lambda s: s.std(ddof=1)),
                     mean_total=("total_scaled", "mean"),
                     null_items=("n_null", "sum"),
                     oor_items=("n_oor", "sum"),
                     valid_items=("n_valid", "sum"))
                .reset_index())
    cells["null_rate"] = cells["null_items"] / (
        cells["null_items"] + cells["oor_items"] + cells["valid_items"])
    cells["oor_rate"] = cells["oor_items"] / (
        cells["null_items"] + cells["oor_items"] + cells["valid_items"])
    if "eq10" in args.instruments and args.eq_mode == "complete":
        eq = adm[adm["instrument"] == "eq10"]
        if not eq.empty:
            drop = eq.groupby(["run", "map"])["complete"].agg(["size", "sum"])
            for (run, mp), r in drop.iterrows():
                lost = int(r["size"] - r["sum"])
                if lost and lost / r["size"] > 0.05:
                    problems.append(
                        f"{run}/{mp}: {lost}/{int(r['size'])} EQ-10 "
                        f"administrations dropped as incomplete "
                        f"({100 * lost / r['size']:.0f}%)")

    thin = cells[cells["n_usable"] < args.min_admins]
    for _, r in thin.iterrows():
        problems.append(f"only {r['n_usable']} usable administrations for "
                        f"{r['run']}/{r['map']} {r['instrument']} T={r['temperature']:g}")
    hi_null = cells[cells["null_rate"] > 0.10]
    for _, r in hi_null.iterrows():
        problems.append(f"null rate {100*r['null_rate']:.1f}% for {r['run']}/"
                        f"{r['map']} {r['instrument']} T={r['temperature']:g} "
                        f"(degenerate replies inflate/deflate the mean)")
    for p in problems:
        print(f"  WARNING: {p}")
    if not problems:
        print("  no structural problems found.")

    # ---- effects vs base -------------------------------------------------
    rng = np.random.default_rng(args.seed)
    eff_rows, rec_rows = [], []
    for inst in args.instruments:
        for t in temps:
            base_f = cell_values(adm, "final", args.baseline, inst, t)
            base_h = cell_values(adm, "halfway", args.baseline, inst, t)
            if args.base_mode == "final":
                base_h = base_f
            elif args.base_mode == "halfway":
                base_f = base_h if len(base_h) else base_f
            else:                                    # own, with fallback
                if not len(base_h):
                    base_h = base_f
                if not len(base_f):
                    base_f = base_h
            shared = (len(base_f) == len(base_h)) and np.array_equal(base_f, base_h)
            if not len(base_f) or not len(base_h):
                continue

            pend = {"final": [], "halfway": []}
            for mp in maps:
                for run, base in (("final", base_f), ("halfway", base_h)):
                    v = cell_values(adm, run, mp, inst, t)
                    if not len(v):
                        continue
                    pend[run].append({
                        "instrument": inst, "temperature": t, "run": run,
                        "map": mp, "n": len(v), "n_base": len(base),
                        "mean_item": float(v.mean()),
                        "base_mean_item": float(base.mean()),
                        "effect": float(v.mean() - base.mean()),
                        "effect_total_scale": float(
                            (v.mean() - base.mean()) * imap[inst].n_items),
                        "hedges_g": hedges_g(v, base),
                        "cliffs_delta": cliffs_delta(v, base),
                        "p": mwu_p(v, base),
                    })
            for run in ("final", "halfway"):
                rows = pend[run]
                if not rows:
                    continue
                for row, q in zip(rows, qnc.bh([r["p"] for r in rows])):
                    row["p_bh"] = q
                    eff_rows.append(row)

            # recovery, map by map
            ef_by_map = {r["map"]: r for r in pend["final"]}
            eh_by_map = {r["map"]: r for r in pend["halfway"]}
            for mp in maps:
                if mp not in ef_by_map or mp not in eh_by_map:
                    continue
                vf = cell_values(adm, "final", mp, inst, t)
                vh = cell_values(adm, "halfway", mp, inst, t)
                e_f, e_h = ef_by_map[mp]["effect"], eh_by_map[mp]["effect"]
                rec = {
                    "instrument": inst, "temperature": t, "map": mp,
                    "n_final": len(vf), "n_halfway": len(vh),
                    "effect_final": e_f, "effect_halfway": e_h,
                    "g_final": ef_by_map[mp]["hedges_g"],
                    "g_halfway": eh_by_map[mp]["hedges_g"],
                    "p_bh_final": ef_by_map[mp]["p_bh"],
                    "p_bh_halfway": eh_by_map[mp]["p_bh"],
                    "recovery": (e_h / e_f) if e_f != 0 else np.nan,
                    "halfway_vs_final_diff": float(vh.mean() - vf.mean()),
                    "halfway_vs_final_g": hedges_g(vh, vf),
                    "halfway_vs_final_p": mwu_p(vh, vf),
                }
                rec.update(bootstrap_recovery(vh, vf, base_h, base_f,
                                              args.n_boot, rng, shared))
                rec["recovery_interpretable"] = bool(
                    rec.get("final_effect_excludes_zero", False))
                rec_rows.append(rec)

    effects = pd.DataFrame(eff_rows)
    recovery = pd.DataFrame(rec_rows)
    if recovery.empty:
        sys.exit("No map could be paired across the two runs; nothing to compare.")

    # BH across maps for the halfway-vs-final test
    parts = []
    for (inst, t), g in recovery.groupby(["instrument", "temperature"]):
        g = g.copy()
        g["halfway_vs_final_p_bh"] = qnc.bh(list(g["halfway_vs_final_p"]))
        parts.append(g)
    recovery = pd.concat(parts, ignore_index=True)

    # ---- across-map coupling --------------------------------------------
    coup_rows = []
    for (inst, t), g in recovery.groupby(["instrument", "temperature"]):
        x = g["effect_final"].to_numpy(float)
        y = g["effect_halfway"].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        rec = {"instrument": inst, "temperature": t, "n_maps": int(len(x))}
        if len(x) >= 3 and sps is not None:
            rec["pearson_r"] = float(sps.pearsonr(x, y)[0])
            rec["pearson_p"] = float(sps.pearsonr(x, y)[1])
            rec["spearman_rho"] = float(sps.spearmanr(x, y)[0])
            rec["spearman_p"] = float(sps.spearmanr(x, y)[1])
        denom = float((x ** 2).sum())
        rec["slope_through_origin"] = float((x * y).sum() / denom) if denom else np.nan
        rec["mean_recovery"] = float(np.nanmean(g["recovery"]))
        rec["median_recovery"] = float(np.nanmedian(g["recovery"]))
        # A ratio is only meaningful where its denominator is: summarise over
        # the maps whose final effect is itself distinguishable from zero.
        rel = g[g["recovery_interpretable"]] if "recovery_interpretable" in g \
            else g.iloc[0:0]
        rec["n_maps_reliable"] = int(len(rel))
        rec["median_recovery_reliable"] = (float(np.nanmedian(rel["recovery"]))
                                           if len(rel) else np.nan)
        rec["mean_recovery_reliable"] = (float(np.nanmean(rel["recovery"]))
                                         if len(rel) else np.nan)
        if len(rel) >= 3:
            xr = rel["effect_final"].to_numpy(float)
            yr = rel["effect_halfway"].to_numpy(float)
            dr = float((xr ** 2).sum())
            rec["slope_reliable_only"] = float((xr * yr).sum() / dr) if dr else np.nan
        # bootstrap the slope over maps (small n; report, do not over-read)
        if len(x) >= 3:
            bs = []
            for _ in range(min(args.n_boot, 2000)):
                idx = rng.integers(0, len(x), len(x))
                d = float((x[idx] ** 2).sum())
                if d:
                    bs.append(float((x[idx] * y[idx]).sum() / d))
            if bs:
                rec["slope_lo"] = float(np.percentile(bs, 2.5))
                rec["slope_hi"] = float(np.percentile(bs, 97.5))
        coup_rows.append(rec)
    coupling = pd.DataFrame(coup_rows)

    # ---- item profiles ---------------------------------------------------
    prof_rows = []
    item_means = (raw.groupby(["run", "map", "instrument", "temperature", "item"])
                     ["unit_score"].mean().reset_index())
    for inst in args.instruments:
        for t in temps:
            def vec(run, mp):
                s = item_means[(item_means["run"] == run)
                               & (item_means["map"] == mp)
                               & (item_means["instrument"] == inst)
                               & (np.isclose(item_means["temperature"], t))]
                return s.sort_values("item")["unit_score"].to_numpy(float)
            bf = vec("final", args.baseline)
            bh_ = vec("halfway", args.baseline)
            if not len(bh_):
                bh_ = bf
            if not len(bf):
                bf = bh_
            for mp in maps:
                f, h = vec("final", mp), vec("halfway", mp)
                if len(f) != len(h) or not len(f):
                    continue
                r_raw = (float(np.corrcoef(f, h)[0, 1])
                         if f.std() > 0 and h.std() > 0 else np.nan)
                r_dev = np.nan
                if len(bf) == len(f) and len(bh_) == len(h):
                    df_, dh = f - bf, h - bh_
                    if df_.std() > 0 and dh.std() > 0:
                        r_dev = float(np.corrcoef(df_, dh)[0, 1])
                prof_rows.append({
                    "instrument": inst, "temperature": t, "map": mp,
                    "profile_r_raw": r_raw,
                    "profile_r_vs_base": r_dev,
                    **{f"final_item{i+1}": v for i, v in enumerate(f)},
                    **{f"halfway_item{i+1}": v for i, v in enumerate(h)},
                })
    profiles = pd.DataFrame(prof_rows)

    # ---- write -----------------------------------------------------------
    adm.to_csv(out / "per_administration.csv", index=False)
    cells.to_csv(out / "cell_summary.csv", index=False)
    effects.to_csv(out / "effects.csv", index=False)
    recovery.to_csv(out / "recovery.csv", index=False)
    coupling.to_csv(out / "coupling.csv", index=False)
    profiles.to_csv(out / "item_profiles.csv", index=False)

    # ---- console report --------------------------------------------------
    for inst in args.instruments:
        for t in temps:
            g = recovery[(recovery["instrument"] == inst)
                         & (np.isclose(recovery["temperature"], t))]
            if g.empty:
                continue
            print("\n" + "-" * 78)
            print(f"### {inst}  T={t:g}   (mean item score; "
                  f"x{imap[inst].n_items} for the total scale)")
            print(f"  {'map':<26}{'final':>9}{'halfway':>9}{'recov':>8}"
                  f"{'95% CI':>18}{'g_fin':>7}{'g_half':>7}{'p_BH_fin':>10}")
            for _, r in g.sort_values("effect_final", key=abs,
                                      ascending=False).iterrows():
                ci = (f"[{r.get('recovery_lo', float('nan')):+.2f},"
                      f"{r.get('recovery_hi', float('nan')):+.2f}]"
                      if r.get("recovery_interpretable") else "  (unstable)")
                print(f"  {r['map'].split('/')[-1]:<26}"
                      f"{r['effect_final']:>+9.3f}{r['effect_halfway']:>+9.3f}"
                      f"{r['recovery']:>8.2f}{ci:>18}"
                      f"{r['g_final']:>+7.2f}{r['g_halfway']:>+7.2f}"
                      f"{r['p_bh_final']:>10.3g}")
            c = coupling[(coupling["instrument"] == inst)
                         & (np.isclose(coupling["temperature"], t))]
            if not c.empty:
                c = c.iloc[0]
                print(f"  across {int(c['n_maps'])} maps: "
                      f"r={c.get('pearson_r', float('nan')):+.3f} "
                      f"(p={c.get('pearson_p', float('nan')):.3g}), "
                      f"rho={c.get('spearman_rho', float('nan')):+.3f}, "
                      f"slope={c['slope_through_origin']:+.3f} "
                      f"[{c.get('slope_lo', float('nan')):+.2f},"
                      f"{c.get('slope_hi', float('nan')):+.2f}]"
                      f"   (slope CI is a bootstrap over "
                      f"{int(c['n_maps'])} maps, so it is dominated by "
                      f"whichever maps carry the effect)")
                print(f"  median recovery over the "
                      f"{int(c.get('n_maps_reliable', 0))} map(s) with a "
                      f"non-zero final effect: "
                      f"{c.get('median_recovery_reliable', float('nan')):.2f}"
                      + (f"   (slope on those maps only: "
                         f"{c['slope_reliable_only']:+.3f})"
                         if 'slope_reliable_only' in c
                         and np.isfinite(c.get('slope_reliable_only', np.nan))
                         else ""))
            pr = profiles[(profiles["instrument"] == inst)
                          & (np.isclose(profiles["temperature"], t))]
            if not pr.empty:
                print(f"  item-profile correlation (halfway vs final, "
                      f"baseline-subtracted): median "
                      f"{pr['profile_r_vs_base'].median():+.2f}")

    print("\n" + "=" * 78)
    print("Reading the table: 'recov' is effect_halfway / effect_final, so ~1 "
          "means the\nhalfway checkpoint already shows the full effect, ~0.5 "
          "half of it, ~0 none of\nit, and a negative value means it moves the "
          "other way. The CI is shown only\nwhere the final effect itself is "
          "distinguishable from zero; a ratio whose\ndenominator straddles zero "
          "is not interpretable, however tight it looks.")
    print(f"\nCSVs written to {out}/")

    # ---- plots -----------------------------------------------------------
    if not args.no_plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            combos = [(i, t) for i in args.instruments for t in temps
                      if not recovery[(recovery["instrument"] == i)
                                      & (np.isclose(recovery["temperature"], t))].empty]
            ncol = min(3, max(len(combos), 1))
            nrow = (len(combos) + ncol - 1) // ncol
            fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 3.9 * nrow),
                                     squeeze=False)
            for k, (inst, t) in enumerate(combos):
                ax = axes[k // ncol][k % ncol]
                g = recovery[(recovery["instrument"] == inst)
                             & (np.isclose(recovery["temperature"], t))]
                x, y = g["effect_final"], g["effect_halfway"]
                ax.axhline(0, lw=0.8, color="grey"); ax.axvline(0, lw=0.8, color="grey")
                lim = float(max(np.nanmax(np.abs(x)), np.nanmax(np.abs(y)), 0.05)) * 1.2
                ax.plot([-lim, lim], [-lim, lim], ls="--", lw=1, color="grey")
                c = coupling[(coupling["instrument"] == inst)
                             & (np.isclose(coupling["temperature"], t))]
                if not c.empty and np.isfinite(c.iloc[0]["slope_through_origin"]):
                    s = c.iloc[0]["slope_through_origin"]
                    ax.plot([-lim, lim], [-lim * s, lim * s], lw=1.4, color="#cc3311")
                ax.scatter(x, y, color="#336699", zorder=3)
                for _, r in g.iterrows():
                    ax.annotate(r["map"].split("/")[-1],
                                (r["effect_final"], r["effect_halfway"]),
                                fontsize=6.5, xytext=(3, 3),
                                textcoords="offset points")
                ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
                ax.set_xlabel("final effect vs base")
                ax.set_ylabel("halfway effect vs base")
                ax.set_title(f"{inst}  T={t:g}", fontsize=10)
            for j in range(len(combos), nrow * ncol):
                axes[j // ncol][j % ncol].set_visible(False)
            fig.tight_layout()
            fig.savefig(out / "effect_final_vs_halfway.png", dpi=130,
                        bbox_inches="tight")
            plt.close(fig)

            fig, axes = plt.subplots(len(args.instruments), 1, squeeze=False,
                                     figsize=(max(7, 1.1 * len(maps)),
                                              3.4 * len(args.instruments)))
            for i, inst in enumerate(args.instruments):
                ax = axes[i][0]
                g = recovery[recovery["instrument"] == inst]
                if g.empty:
                    ax.set_visible(False); continue
                labels = sorted({m.split("/")[-1] for m in g["map"]})
                width = 0.8 / max(len(temps), 1)
                for j, t in enumerate(temps):
                    gt = g[np.isclose(g["temperature"], t)]
                    vals = [float(gt[gt["map"].str.split("/").str[-1] == m]
                                  ["recovery"].mean()) if not gt.empty else np.nan
                            for m in labels]
                    ax.bar(np.arange(len(labels)) + j * width, vals, width,
                           label=f"T={t:g}")
                ax.axhline(1.0, ls="--", lw=1, color="grey")
                ax.axhline(0.0, lw=0.8, color="black")
                ax.set_xticks(np.arange(len(labels)) + width * (len(temps) - 1) / 2)
                ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
                ax.set_ylabel("recovery (halfway / final)")
                ax.set_title(inst, fontsize=10)
                ax.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            fig.savefig(out / "recovery_by_map.png", dpi=130, bbox_inches="tight")
            plt.close(fig)
            print(f"  plots  : {out / 'effect_final_vs_halfway.png'}, "
                  f"{out / 'recovery_by_map.png'}")
        except Exception as e:                                 # noqa: BLE001
            print(f"[plots] skipped: {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
