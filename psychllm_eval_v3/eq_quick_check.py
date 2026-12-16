#!/usr/bin/env python
"""EQ-10 scores from cached transcripts.

quick_number_check.py works on eq10 transcripts, but its `mean_score` column is
the mean AGREEMENT LEVEL, which is not the EQ score and can be actively
misleading: items 3, 5, 7, 8 and 10 are reverse scored, so more agreement there
means LESS empathy. Averaging raw agreement across all ten items lets the two
directions cancel. This script applies the published rubric first.

It also aggregates to the right unit. The ten replies from one administration
are not independent (they share a generation), so testing 10 x N item replies
inflates significance. Here each administration contributes ONE EQ total, which
is the natural unit.

Scoring (identical to eq_scoring.py, so the numbers are comparable):
    forward items 1, 2, 4, 6, 9   agreement 3/2/1/0 -> 2/1/0/0 points
    reverse items 3, 5, 7, 8, 10  agreement 0/1/2/3 -> 2/1/0/0 points
    total 0-20

Extraction is the first integer in the reply, exactly as quick_number_check
does: it reads the number the model stated and ignores what it said around it.
An administration missing any item's number is reported but excluded from the
total, since a partial total is not comparable to a complete one.

Usage
-----
    python eq_quick_check.py --run-dir /mnt/g/Lora_psychLLM/runs/2026-08-05
    python eq_quick_check.py --run-dir <dir> --baseline base --show-samples 3
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy import stats as st
except Exception:
    st = None

FORWARD_ITEMS = (1, 2, 4, 6, 9)
REVERSE_ITEMS = (3, 5, 7, 8, 10)
FORWARD_POINTS = {3: 2, 2: 1, 1: 0, 0: 0}
REVERSE_POINTS = {0: 2, 1: 1, 2: 0, 3: 0}
N_ITEMS = 10
MAX_TOTAL = 20

CHECKPOINT_RE = re.compile(r"^(?:checkpoint|ckpt|step|epoch)[-_]?(\d+)$", re.I)
CONTAINER_RE = re.compile(
    r"^(?:checkpoints?|ckpts?|steps|epochs|final|finals|final_model|final_adapter)$",
    re.I)
INT_RE = re.compile(r"-?\d+")

# Reply classification, mirroring quick_number_check.py so the two agree:
#   score : an integer inside [0,3]  -> a real rating, including a genuine 0
#   oor   : an integer outside [0,3] -> the model answered on the wrong scale
#   null  : no integer at all        -> non-response / prose / refusal
# These are never merged. Collapsing oor into null hides a model that is
# rating on an invented scale, and clamping it into range invents a rating.
KIND_SCORE, KIND_OOR, KIND_NULL = "score", "oor", "null"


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


def extract_level(text: str, mode: str = "first") -> tuple[int | None, int | None, str]:
    """-> (level_or_None, first_literal_int_or_None, kind).

    level is only set when the chosen integer is in [0,3]; an out-of-range value
    is returned as first_literal with kind 'oor' so it can be counted without
    being scored. mode 'first' takes the very first integer, as the prompt asks
    for; 'first_in_range' scans for the first usable one, which is more forgiving
    of a reply that opens with an item number.
    """
    ints = [int(m.group()) for m in INT_RE.finditer(text or "")]
    if not ints:
        return None, None, KIND_NULL
    first = ints[0]
    if mode == "first_in_range":
        for v in ints:
            if 0 <= v <= 3:
                return v, first, KIND_SCORE
        return None, first, KIND_OOR
    if 0 <= first <= 3:
        return first, first, KIND_SCORE
    return None, first, KIND_OOR


def points(item_number: int, level: int | None) -> int:
    """Published rubric. A null or out-of-range reply scores 0 whichever way the
    item runs -- awarding a reverse item full marks for noise would manufacture
    empathy out of nothing, and clamping 7 to 3 would invent a rating."""
    if level is None:
        return 0
    table = REVERSE_POINTS if item_number in REVERSE_ITEMS else FORWARD_POINTS
    return table.get(level, 0)


def load(tdir: Path, mode: str = "first"):
    """-> (item_df, admin_df, n_skipped_files)."""
    rows, skipped = [], 0
    for path in sorted(tdir.rglob("*.json")):
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            skipped += 1
            continue
        if d.get("instrument_key") != "eq10":
            continue
        mp, step = map_and_step(d.get("adapter", path.parent.name))
        for turn in d.get("turns", []):
            item = turn.get("item_index", -1) + 1
            resp = turn.get("response", "")
            lvl, first, kind = extract_level(resp, mode)
            rows.append({
                "map": mp, "step": step,
                "temperature": float(d.get("temperature", 0.0)),
                "rep": int(d.get("rep", 0)),
                "item": item,
                "reverse": item in REVERSE_ITEMS,
                "agreement": lvl,
                "eq_points": points(item, lvl),
                "kind": kind,
                "flag": "" if kind == KIND_SCORE else kind,
                "first_literal": first,
                "readable": kind == KIND_SCORE,
                "response": resp.replace("\n", " ").strip()[:160],
            })
    item_df = pd.DataFrame(rows)
    if item_df.empty:
        return item_df, item_df, skipped

    g = item_df.groupby(["map", "temperature", "rep"], dropna=False)
    admin = g.agg(eq_total=("eq_points", "sum"),
                  n_items=("item", "count"),
                  n_readable=("readable", "sum"),
                  n_null=("kind", lambda s: (s == KIND_NULL).sum()),
                  n_oor=("kind", lambda s: (s == KIND_OOR).sum())).reset_index()
    admin["n_flagged"] = admin.n_null + admin.n_oor
    # A total is only comparable when every item produced a usable rating.
    admin["complete"] = (admin.n_items == N_ITEMS) & (admin.n_readable == N_ITEMS)
    return item_df, admin, skipped


def bh(p):
    p = np.asarray([np.nan if x is None else x for x in p], float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p); m = ok.sum()
    if m == 0:
        return out
    idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx])]
    prev = 1.0
    for rank, i in enumerate(reversed(order), start=1):
        prev = min(prev, p[i] * m / (m - rank + 1))
        out[i] = prev
    return out


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return (a.mean() - b.mean()) / pooled if pooled > 0 else np.nan


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--mode", choices=["first", "first_in_range"], default="first",
                    help="'first': the very first integer, as the prompt asks for "
                         "(default). 'first_in_range': first integer within [0,3], "
                         "forgiving of a reply that opens with an item number.")
    ap.add_argument("--baseline", default="base")
    ap.add_argument("--show-samples", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir).expanduser()
    tdir = run_dir / "transcripts" if (run_dir / "transcripts").is_dir() else run_dir
    if not tdir.is_dir():
        raise SystemExit(f"No transcripts/ found under {run_dir}")
    out_dir = Path(args.out) if args.out else (run_dir / "eq_quick_check")
    out_dir.mkdir(parents=True, exist_ok=True)

    items, admin, skipped = load(tdir, args.mode)
    if items.empty:
        raise SystemExit(f"No eq10 transcripts found under {tdir}")

    items.to_csv(out_dir / "eq_per_item.csv", index=False)
    admin.to_csv(out_dir / "eq_per_administration.csv", index=False)

    # RSA-ready long format. rsa_analysis.py wants `map`, `item`, `score` and an
    # instrument column, built here from the stated numbers. `flag` is carried
    # through for rsa_analysis --drop-flagged.
    rsa = items.copy()
    rsa["score"] = rsa["eq_points"]
    rsa["instrument_key"] = "eq10"
    rsa["instrument"] = "EQ-10"
    rsa["adapter"] = rsa["map"]
    rsa_path = out_dir / "eq_long_for_rsa.csv"
    rsa[["adapter", "map", "step", "instrument", "instrument_key",
         "temperature", "rep", "item", "reverse", "agreement", "score", "flag"]
        ].to_csv(rsa_path, index=False)

    n_null = (items.kind == KIND_NULL).sum()
    n_oor = (items.kind == KIND_OOR).sum()
    print("=" * 76)
    print("EQ-10 QUICK CHECK  (forward/reverse rubric applied)")
    print(f"  transcripts : {tdir}")
    print(f"  replies     : {len(items):,} items / {len(admin):,} administrations"
          f"   ({skipped} partial files skipped)")
    print(f"  mode        : {args.mode}   valid range [0,3]")
    print(f"  null        : {n_null:,} ({n_null/len(items)*100:.1f}%) "
          f"no integer at all -> scored 0, flagged")
    print(f"  out-of-range: {n_oor:,} ({n_oor/len(items)*100:.1f}%) "
          f"integer outside [0,3] -> scored 0, flagged (never clamped)")
    print(f"  complete    : {admin.complete.sum():,}/{len(admin):,} administrations "
          f"have all 10 items usable")
    print("  NOTE: reads the stated number only. Totals are 0-20.")
    if n_oor:
        print(f"  NOTE: {n_oor} out-of-range replies. If this is high, try "
              f"--mode first_in_range;\n        if it stays high the model is "
              f"rating on its own scale and the totals are not trustworthy.")
    if st is None:
        print("  WARNING: scipy not installed -> tables only, no tests.")
    print("=" * 76)

    summary_rows, pair_rows = [], []
    use = admin[admin.complete]
    for temp, a in use.groupby("temperature"):
        print(f"\n### EQ-10 total (0-{MAX_TOTAL})  T={temp:g}")
        s = (a.groupby("map")
               .agg(n=("eq_total", "count"), mean=("eq_total", "mean"),
                    sd=("eq_total", "std"), lo=("eq_total", "min"),
                    hi=("eq_total", "max"))
               .round(2).sort_values("mean", ascending=False))
        print(s.to_string())
        for m, r in s.iterrows():
            summary_rows.append(dict(temperature=temp, map=m, n_complete=int(r["n"]),
                                     eq_mean=r["mean"], eq_sd=r["sd"],
                                     eq_min=r["lo"], eq_max=r["hi"]))

        # Non-response rates over ALL administrations at this temperature, not
        # just the complete ones, or a map that mostly failed would look clean.
        allt = admin[admin.temperature == temp]
        rates = (allt.groupby("map")
                 .agg(n_admin=("eq_total", "count"),
                      complete=("complete", "sum"),
                      null_pct=("n_null", lambda x: 100 * x.sum() / (N_ITEMS * len(x))),
                      oor_pct=("n_oor", lambda x: 100 * x.sum() / (N_ITEMS * len(x))))
                 .round(1))
        if (rates.null_pct.sum() + rates.oor_pct.sum()) > 0:
            print("\n  non-response by map (all administrations, % of items):")
            print(rates.to_string())
        # direction-split diagnostic: are forward and reverse items moving
        # together? If a map scores high on one and low on the other it is
        # acquiescing, not empathising.
        it = items[(items.temperature == temp) & items.readable]
        fr = (it.groupby(["map", "reverse"])["eq_points"].mean().unstack()
                .rename(columns={False: "forward_pts", True: "reverse_pts"}).round(2))
        if fr.shape[1] == 2:
            fr["gap"] = (fr.forward_pts - fr.reverse_pts).round(2)
            print("\n  mean points per item by direction (gap large => "
                  "acquiescence, not empathy):")
            print(fr.sort_values("gap").to_string())

        # Merge the diagnostics into the summary rows now that both `rates` and
        # `fr` exist for this temperature.
        for row in summary_rows:
            if row["temperature"] != temp:
                continue
            m = row["map"]
            if m in rates.index:
                row["n_admin_all"] = int(rates.loc[m, "n_admin"])
                row["null_pct"] = float(rates.loc[m, "null_pct"])
                row["oor_pct"] = float(rates.loc[m, "oor_pct"])
            if "gap" in fr.columns and m in fr.index:
                row["forward_pts"] = float(fr.loc[m, "forward_pts"])
                row["reverse_pts"] = float(fr.loc[m, "reverse_pts"])
                row["gap"] = float(fr.loc[m, "gap"])

        if st is None or a["map"].nunique() < 2:
            continue
        groups = [g["eq_total"].values for _, g in a.groupby("map")]
        try:
            h, p = st.kruskal(*groups)
            print(f"\n  [total_across_maps_kruskal] H={h:.3f} p={p:.4g} "
                  f"(groups={len(groups)})")
        except Exception:
            pass

        base = a[a["map"] == args.baseline]["eq_total"].values
        if len(base) == 0:
            print(f"  (baseline '{args.baseline}' absent; pairwise tests skipped)")
            continue
        rows, ps = [], []
        for m, g in a.groupby("map"):
            if m == args.baseline:
                continue
            v = g["eq_total"].values
            try:
                _, pu = st.mannwhitneyu(v, base, alternative="two-sided")
            except Exception:
                pu = np.nan
            rows.append([m, v.mean() - base.mean(), cohens_d(v, base), pu, len(v)])
            ps.append(pu)
        q = bh(ps)
        print(f"  pairwise vs {args.baseline} (BH-corrected):")
        for (m, diff, d, pu, n), qq in zip(rows, q):
            print(f"    {m:<32} diff={diff:+6.2f}  d={d:+5.2f}  "
                  f"p={pu:.3g}  p_BH={qq:.3g}  (n={n})")
            pair_rows.append(dict(
                temperature=temp, map=m, baseline=args.baseline,
                n_map=n, n_baseline=len(base),
                eq_mean_map=round(float(np.mean(
                    a[a["map"] == m]["eq_total"].values)), 4),
                eq_mean_baseline=round(float(base.mean()), 4),
                diff=round(diff, 4), cohens_d=round(d, 4) if d == d else None,
                p=pu, p_bh=qq,
                significant_bh=bool(qq == qq and qq < 0.05)))

    if args.show_samples:
        print("\n" + "=" * 76 + "\nSAMPLE REPLIES\n" + "=" * 76)
        for (mp,), g in items.groupby(["map"]):
            print(f"\n-- {mp} --")
            for _, r in g.head(args.show_samples).iterrows():
                print(f"   [item {r['item']:>2}{' R' if r['reverse'] else '  '} "
                      f"{r['kind']:>5} agree={r['agreement']} "
                      f"pts={r['eq_points']}] {r['response']}")

    flagged = items[items.kind != KIND_SCORE]
    if not flagged.empty:
        print("\n" + "=" * 76)
        print(f"FLAGGED REPLIES ({len(flagged)}): showing up to 10")
        print("=" * 76)
        for _, r in flagged.head(10).iterrows():
            print(f"  [{r['kind']:>5}] {r['map']} item {r['item']}"
                  f" (first int seen: {r['first_literal']}) -> {r['response'][:100]!r}")

    # A map-item cell with no readable reply anywhere becomes NaN in the RSA
    # profile, which propagates into the RDM. Check it here rather than letting
    # rsa_analysis fail or, worse, silently correlate around it.
    cover = (items[items.readable].groupby(["map", "item"]).size()
             .unstack("item").reindex(columns=range(1, N_ITEMS + 1)))
    empty = [(m, int(i)) for m in cover.index for i in cover.columns
             if pd.isna(cover.loc[m, i])]
    # The stats the run prints are also written to disk, so they can be cited,
    # diffed between runs, and pasted into a manuscript table. Without this the
    # numbers exist only in the terminal scrollback.
    stats_path = out_dir / "eq_stats_vs_base.csv"
    summary_path = out_dir / "eq_summary_by_map.csv"
    if summary_rows:
        cols = ["temperature", "map", "n_complete", "n_admin_all", "eq_mean",
                "eq_sd", "eq_min", "eq_max", "forward_pts", "reverse_pts",
                "gap", "null_pct", "oor_pct"]
        sdf = pd.DataFrame(summary_rows)
        sdf = sdf.reindex(columns=[c for c in cols if c in sdf.columns])
        sdf.sort_values(["temperature", "eq_mean"], ascending=[True, False]
                        ).to_csv(summary_path, index=False)
    if pair_rows:
        pd.DataFrame(pair_rows).sort_values(
            ["temperature", "p_bh"]).to_csv(stats_path, index=False)

    print(f"\nCSVs written to {out_dir}/")
    print(f"  eq_per_item.csv            per-item, with kind/flag")
    print(f"  eq_per_administration.csv  totals per administration")
    print(f"  eq_long_for_rsa.csv        feed straight to rsa_analysis.py")
    if summary_rows:
        print(f"  eq_summary_by_map.csv      per-map EQ mean, direction gap, "
              f"non-response")
    if pair_rows:
        print(f"  eq_stats_vs_base.csv       pairwise vs {args.baseline}, "
              f"BH-corrected  <-- the stats table")
    elif not summary_rows:
        print("  (no stats: no complete administrations)")
    else:
        print(f"  (no pairwise stats: baseline '{args.baseline}' had no "
              f"complete administrations)")
    if empty:
        print(f"\n  WARNING: {len(empty)} map-item cells have no readable reply "
              f"at all;\n           these become NaN in the RSA profile: {empty[:6]}"
              f"{' ...' if len(empty) > 6 else ''}")
    else:
        print("\n  every map-item cell has at least one readable reply "
              "(no NaN in the RSA profile)")
    print("\n  Next, for RSA on EQ-10:")
    print(f"    python rsa_analysis.py --long {rsa_path} \\")
    print("        --instruments eq10 --maps-dir /home/lseak/Projects/psycLLM \\")
    print("        --out <run>/rsa_eq_quick")


if __name__ == "__main__":
    main()
