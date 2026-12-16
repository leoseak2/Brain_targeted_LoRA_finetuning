#!/usr/bin/env python
"""Item scores from cached questionnaire transcripts.

Reads the transcripts of a run and extracts a score from each item reply by
taking the first integer it finds. These are the item scores used in every
analysis of sampled replies.

Two things are kept strictly separate for every item reply:
  * a SCORE   -> the reply contained a number (0..max), e.g. a genuine 0
  * NULL      -> the reply contained no number at all (extraction failed)
  * OOR       -> a number was found but it is out of the 0..max range
These are never merged: a "0" is a real low rating, a "null" is a non-response.

It then runs, per (instrument, temperature):
  1. does the SCORE differ across maps?   Kruskal-Wallis + one-way ANOVA on the
     in-range scores, a chi-square on the 0/1/2/3 category mix, and pairwise
     vs the baseline map (Mann-Whitney U, BH-corrected).
  2. does the NULL rate differ across maps?  chi-square on produced-a-number vs
     not, and pairwise vs baseline (Fisher exact, BH-corrected).

Usage
-----
    python quick_number_check.py --run-dir /mnt/g/Lora_psychLLM/runs/2026-07-22
    python quick_number_check.py --run-dir <dir> --instruments phq8 \
        --show-samples 3 --mode first_in_range
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy import stats as st
except Exception:
    st = None

# ---------------------------------------------------------------------------
# Map-name parsing (mirrors psychllm_eval.patient.parse_adapter_name so map
# grouping matches the harness; kept inline so this script has no imports).
# ---------------------------------------------------------------------------
CHECKPOINT_RE = re.compile(r"^(?:checkpoint|ckpt|step|epoch)[-_]?(\d+)$", re.I)
CONTAINER_RE = re.compile(
    r"^(?:checkpoints?|ckpts?|steps|epochs|final|finals|final_model|final_adapter)$",
    re.I)


def map_and_step(name: str) -> tuple[str, int | None]:
    step, parts = None, []
    for p in name.split("/"):
        m = CHECKPOINT_RE.match(p)
        if m:
            step = int(m.group(1)); continue
        if CONTAINER_RE.match(p):
            continue
        parts.append(p)
    return ("/".join(parts) if parts else name), step


# ---------------------------------------------------------------------------
# Number extraction
# ---------------------------------------------------------------------------
INT_RE = re.compile(r"-?\d+")


def extract(text: str, mode: str, lo: int, hi: int):
    """Return (value_or_None, first_literal_int_or_None).

    value: chosen per `mode`. first_literal: the very first integer seen,
    regardless of mode, so we can report how often the two disagree.
    """
    ints = [int(m.group()) for m in INT_RE.finditer(text or "")]
    if not ints:
        return None, None
    first = ints[0]
    if mode == "first_in_range":
        for v in ints:
            if lo <= v <= hi:
                return v, first
        return first, first  # none in range -> first (will be flagged OOR)
    return first, first      # mode == "first"


def classify(v, lo: int, hi: int) -> str:
    if v is None:
        return "null"
    if lo <= v <= hi:
        return "score"
    return "oor"


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
def find_transcripts(run_dir: Path) -> Path:
    if (run_dir / "transcripts").is_dir():
        return run_dir / "transcripts"
    if run_dir.name == "transcripts" and run_dir.is_dir():
        return run_dir
    raise SystemExit(f"No transcripts/ found under {run_dir}")


def load_rows(tdir: Path, instruments: list[str], mode: str,
              lo: int, hi: int) -> tuple[pd.DataFrame, int]:
    rows, skipped = [], 0
    for path in sorted(tdir.rglob("*.json")):
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            skipped += 1  # partial file (run still writing it) -> skip
            continue
        if d.get("instrument_key") not in instruments:
            continue
        mp, step = map_and_step(d.get("adapter", path.parent.name))
        for turn in d.get("turns", []):
            resp = turn.get("response", "")
            v, first = extract(resp, mode, lo, hi)
            rows.append({
                "map": mp,
                "step": step,
                "instrument": d["instrument_key"],
                "temperature": float(d.get("temperature", 0.0)),
                "rep": int(d.get("rep", 0)),
                "item": turn.get("item_index", -1) + 1,
                "value": v,
                "kind": classify(v, lo, hi),
                "score": v if classify(v, lo, hi) == "score" else np.nan,
                "first_literal": first,
                "response": resp.replace("\n", " ").strip()[:160],
            })
    return pd.DataFrame(rows), skipped


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------
def bh(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.array([np.nan if x is None else x for x in pvals], float)
    ok = ~np.isnan(p)
    out = np.full(len(p), np.nan)
    m = ok.sum()
    if m == 0:
        return out.tolist()
    idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx])]
    prev = 1.0
    for rank, i in enumerate(reversed(order), start=1):
        adj = p[i] * m / (m - rank + 1)
        prev = min(prev, adj)
        out[i] = prev
    return out.tolist()


def summarise(df: pd.DataFrame, lo: int, hi: int) -> pd.DataFrame:
    cats = list(range(lo, hi + 1))
    recs = []
    for (inst, temp, mp), g in df.groupby(["instrument", "temperature", "map"]):
        n = len(g)
        n_null = (g["kind"] == "null").sum()
        n_oor = (g["kind"] == "oor").sum()
        valid = g[g["kind"] == "score"]
        rec = {
            "instrument": inst, "temperature": temp, "map": mp,
            "n": n, "n_null": int(n_null), "null_rate": n_null / n if n else np.nan,
            "n_oor": int(n_oor), "oor_rate": n_oor / n if n else np.nan,
            "n_valid": len(valid),
            "mean_score": valid["score"].mean() if len(valid) else np.nan,
            "sd_score": valid["score"].std(ddof=1) if len(valid) > 1 else np.nan,
        }
        for c in cats:
            rec[f"pct_{c}"] = 100.0 * (valid["score"] == c).mean() if len(valid) else np.nan
        recs.append(rec)
    return pd.DataFrame(recs)


def run_tests(df: pd.DataFrame, baseline: str, lo: int, hi: int) -> pd.DataFrame:
    out = []
    for (inst, temp), g in df.groupby(["instrument", "temperature"]):
        maps = sorted(g["map"].unique())
        groups = {m: g[(g["map"] == m) & (g["kind"] == "score")]["score"].values
                  for m in maps}
        nonempty = {m: v for m, v in groups.items() if len(v) > 0}

        # --- Test 1: score differs across maps ---
        if st is not None and len(nonempty) >= 2:
            arrs = list(nonempty.values())
            try:
                h, ph = st.kruskal(*arrs)
            except Exception:
                h, ph = np.nan, np.nan
            try:
                f, pf = st.f_oneway(*arrs)
            except Exception:
                f, pf = np.nan, np.nan
            out.append({"instrument": inst, "temperature": temp,
                        "test": "score_across_maps_kruskal",
                        "stat": h, "p": ph, "n_groups": len(nonempty)})
            out.append({"instrument": inst, "temperature": temp,
                        "test": "score_across_maps_anova",
                        "stat": f, "p": pf, "n_groups": len(nonempty)})

        # --- Test 2: null rate differs across maps ---
        if st is not None and len(maps) >= 2:
            table = np.array([[(g[(g["map"] == m)]["kind"] == "null").sum(),
                               (g[(g["map"] == m)]["kind"] != "null").sum()]
                              for m in maps])
            if (table.sum(0) > 0).all() and table.shape[0] >= 2:
                try:
                    c, pc, _, _ = st.chi2_contingency(table)
                except Exception:
                    c, pc = np.nan, np.nan
                out.append({"instrument": inst, "temperature": temp,
                            "test": "null_across_maps_chi2",
                            "stat": c, "p": pc, "n_groups": len(maps)})

        # --- Pairwise vs baseline ---
        if baseline in nonempty and st is not None:
            base_scores = nonempty[baseline]
            base_null = g[g["map"] == baseline]["kind"]
            others = [m for m in maps if m != baseline]
            ps_score, ps_null, tmp = [], [], []
            for m in others:
                # score: Mann-Whitney U
                v = nonempty.get(m)
                if v is not None and len(v) > 0:
                    try:
                        u, pu = st.mannwhitneyu(v, base_scores, alternative="two-sided")
                    except Exception:
                        u, pu = np.nan, np.nan
                    md = float(np.mean(v)) - float(np.mean(base_scores))
                else:
                    u, pu, md = np.nan, np.nan, np.nan
                # null: Fisher exact 2x2
                mk = g[g["map"] == m]["kind"]
                tbl = [[(mk == "null").sum(), (mk != "null").sum()],
                       [(base_null == "null").sum(), (base_null != "null").sum()]]
                try:
                    _, pf2 = st.fisher_exact(tbl)
                except Exception:
                    pf2 = np.nan
                nd = (mk == "null").mean() - (base_null == "null").mean()
                ps_score.append(pu); ps_null.append(pf2)
                tmp.append((m, md, u, pu, nd, pf2))
            qs_score = bh(ps_score); qs_null = bh(ps_null)
            for (m, md, u, pu, nd, pf2), qs, qn in zip(tmp, qs_score, qs_null):
                out.append({"instrument": inst, "temperature": temp,
                            "test": f"score_vs_{baseline}", "map": m,
                            "mean_diff": md, "stat": u, "p": pu, "p_bh": qs})
                out.append({"instrument": inst, "temperature": temp,
                            "test": f"null_vs_{baseline}", "map": m,
                            "null_diff": nd, "p": pf2, "p_bh": qn})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True,
                    help="Run folder (containing transcripts/) or a transcripts/ dir.")
    ap.add_argument("--instruments", nargs="*", default=["phq8", "gad7"],
                    help="Questionnaire keys to analyse (default phq8 gad7).")
    ap.add_argument("--mode", choices=["first", "first_in_range"], default="first",
                    help="'first': first integer in the reply (as asked). "
                         "'first_in_range': first integer within [min,max].")
    ap.add_argument("--min-score", type=int, default=0)
    ap.add_argument("--max-score", type=int, default=3)
    ap.add_argument("--baseline", default="base",
                    help="Map name to use as the reference in pairwise tests.")
    ap.add_argument("--show-samples", type=int, default=0,
                    help="Print N example replies per map (to eyeball extraction).")
    ap.add_argument("--out", default=None,
                    help="Where to write CSVs (default: <run-dir>/quick_number_check).")
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir).expanduser()
    tdir = find_transcripts(run_dir)
    out_dir = Path(args.out) if args.out else (run_dir / "quick_number_check")
    out_dir.mkdir(parents=True, exist_ok=True)

    df, skipped = load_rows(tdir, args.instruments, args.mode,
                            args.min_score, args.max_score)
    if df.empty:
        raise SystemExit(f"No item replies found for {args.instruments} under {tdir}")

    # Extraction-reliability signal: how often does 'first integer' land outside
    # [min,max]? A high rate means the first-number proxy is unreliable here.
    disagree = ((df["first_literal"].notna()) &
                (~df["first_literal"].between(args.min_score, args.max_score))).mean()

    summ = summarise(df, args.min_score, args.max_score)
    tests = run_tests(df, args.baseline, args.min_score, args.max_score)

    df.to_csv(out_dir / "per_response.csv", index=False)
    summ.to_csv(out_dir / "summary_by_map.csv", index=False)
    tests.to_csv(out_dir / "tests.csv", index=False)

    # ---- console report ----
    print("=" * 74)
    print("QUICK NUMBER-EXTRACTION CHECK")
    print(f"  transcripts : {tdir}")
    print(f"  replies     : {len(df):,}   ({skipped} partial files skipped)")
    print(f"  mode        : {args.mode}   valid range [{args.min_score},{args.max_score}]")
    print(f"  baseline    : {args.baseline}")
    print("  NOTE: first integer "
          f"fell OUTSIDE [{args.min_score},{args.max_score}] "
          f"in {disagree*100:.1f}% of replies "
          + ("(low)." if disagree < 0.05
             else "(HIGH; treat with care)."))
    if st is None:
        print("  WARNING: scipy not installed -> tests skipped, tables only.")
    print("=" * 74)

    for (inst, temp), s in summ.groupby(["instrument", "temperature"]):
        print(f"\n### {inst}  T={temp:g}")
        cols = ["map", "n", "n_valid", "null_rate", "oor_rate", "mean_score",
                "sd_score"] + [f"pct_{c}" for c in range(args.min_score, args.max_score + 1)]
        show = s[cols].copy()
        for c in ["null_rate", "oor_rate"]:
            show[c] = (show[c] * 100).round(1)
        for c in ["mean_score", "sd_score"] + [f"pct_{c}" for c in
                                               range(args.min_score, args.max_score + 1)]:
            show[c] = show[c].round(2)
        print(show.to_string(index=False))
        tt = tests[(tests["instrument"] == inst) & (tests["temperature"] == temp)]
        for _, r in tt[tt["test"].str.contains("across_maps")].iterrows():
            print(f"    [{r['test']}]  stat={r['stat']:.3f}  p={r['p']:.4g}  "
                  f"(groups={int(r['n_groups'])})")
        pw = tt[tt["test"].str.startswith(("score_vs", "null_vs"))]
        if not pw.empty:
            print(f"    pairwise vs {args.baseline} (BH-corrected):")
            for _, r in pw.iterrows():
                if r["test"].startswith("score_vs"):
                    print(f"      {r['map']:<28} score  diff={r.get('mean_diff',float('nan')):+.2f}"
                          f"  p={r['p']:.3g}  p_BH={r['p_bh']:.3g}")
                else:
                    print(f"      {r['map']:<28} null   diff={r.get('null_diff',float('nan'))*100:+.1f}%"
                          f"  p={r['p']:.3g}  p_BH={r['p_bh']:.3g}")

    if args.show_samples > 0:
        print("\n" + "=" * 74 + "\nSAMPLE REPLIES (value = extracted)\n" + "=" * 74)
        for (inst, mp), g in df.groupby(["instrument", "map"]):
            print(f"\n-- {inst} / {mp} --")
            for _, r in g.head(args.show_samples).iterrows():
                print(f"   [{r['kind']:>5} v={r['value']}] {r['response']}")

    print(f"\nCSVs written to {out_dir}/  (per_response, summary_by_map, tests)")


if __name__ == "__main__":
    main()
