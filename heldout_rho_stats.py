#!/usr/bin/env python
"""Statistics for heldout_rho.py.

Per adapter, per backbone, per passage set (passages are the units):
    rho_adapted     mean over passages of rho(adapter, own map)
    rho_unadapted   same passages, no adapter, own map
    delta           rho_adapted - rho_unadapted
    p_wilcoxon      paired Wilcoxon over passages, delta != 0
    frac_up         fraction of passages with a positive per-passage delta

Across adapters (maps are the units; replicate seeds excluded by --primary):
    median rho_adapted / rho_unadapted / delta, n adapters with delta > 0,
    Wilcoxon signed-rank on the deltas, and Spearman correlation between
    in-sample and held-out rho across adapters.

Specificity (needs the full adapter x map matrix):
    spec(a) = delta(a, own map) - mean over other maps m of delta(a, m)
    where delta(a, m) = rho(a, m) - rho(unadapted, m). Tested with a Wilcoxon
    over adapters and a permutation test that reassigns targets among
    adapters (10,000 random permutations of the adapter -> map assignment).

Transfer: delta on instruct per adapter, the same summaries, and the
Spearman correlation between base and instruct deltas across adapters.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def per_adapter(long: pd.DataFrame) -> pd.DataFrame:
    un = long[long["adapter"] == "none"][["backbone", "set", "passage", "map", "rho"]]
    un = un.rename(columns={"rho": "rho_un"})
    ad = long[(long["adapter"] != "none") & (long["map"] == long["target_map"])]
    m = ad.merge(un, on=["backbone", "set", "passage", "map"], how="left")
    if m["rho_un"].isna().any():
        raise SystemExit("unadapted rho missing for some passages")
    m["d"] = m["rho"] - m["rho_un"]
    rows = []
    for (bb, s, lab, tm), g in m.groupby(["backbone", "set", "adapter", "target_map"]):
        d = g["d"].to_numpy()
        p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        rows.append({"backbone": bb, "set": s, "adapter": lab, "map": tm,
                     "n_passages": len(g), "rho_adapted": g["rho"].mean(),
                     "rho_unadapted": g["rho_un"].mean(), "delta": d.mean(),
                     "p_wilcoxon": p, "frac_up": float(np.mean(d > 0))})
    return pd.DataFrame(rows)


def specificity(long: pd.DataFrame, primary: set, n_perm=10000, seed=0):
    un = (long[long["adapter"] == "none"].groupby(["backbone", "set", "map"])
          ["rho"].mean())
    ad = (long[long["adapter"].isin(primary)]
          .groupby(["backbone", "set", "adapter", "target_map", "map"])["rho"].mean())
    rows, summ = [], []
    rng = np.random.default_rng(seed)
    for (bb, s), g in ad.groupby(level=[0, 1]):
        g = g.droplevel([0, 1]).reset_index()
        maps_avail = sorted(g["map"].unique())
        if len(maps_avail) < 3:
            continue  # own-map-only run: no matrix
        g["d"] = g["rho"] - g["map"].map(un.loc[(bb, s)])
        D = g.pivot_table(index=["adapter", "target_map"], columns="map", values="d")
        targets = D.index.get_level_values("target_map").to_numpy()
        cols = list(D.columns)
        M = D.to_numpy()
        own_idx = np.array([cols.index(t) for t in targets])

        def score(idx):
            own = M[np.arange(len(M)), idx]
            other = np.array([np.delete(M[i], idx[i]).mean() for i in range(len(M))])
            return own - other

        sp = score(own_idx)
        for (lab, tm), v in zip(D.index, sp):
            rows.append({"backbone": bb, "set": s, "adapter": lab, "map": tm,
                         "specificity": v})
        obs = sp.mean()
        null = np.array([score(rng.permutation(own_idx)).mean()
                         for _ in range(n_perm)])
        summ.append({"backbone": bb, "set": s, "n_adapters": len(sp),
                     "mean_specificity": obs,
                     "n_positive": int((sp > 0).sum()),
                     "p_wilcoxon": stats.wilcoxon(sp).pvalue,
                     "p_perm_targets": (1 + np.sum(null >= obs)) / (1 + n_perm)})
    return pd.DataFrame(rows), pd.DataFrame(summ)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rho", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--primary", nargs="*", default=None,
                   help="labels for across-adapter tests; default: one label "
                        "per map (the first in the spec), so seeds of the same "
                        "map are not double-counted")
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    long = pd.read_csv(a.rho, keep_default_na=False, na_values=[""])
    long["target_map"] = long["target_map"].astype(str)
    spec = pd.read_csv(a.spec)
    primary = set(a.primary or spec.drop_duplicates("map")["label"])

    pa = per_adapter(long)
    pa.to_csv(out / "heldout_rho_per_adapter.csv", index=False)

    # across adapters
    rows = []
    pp = pa[pa["adapter"].isin(primary)]
    train = pp[pp["set"] == "train"].set_index(["backbone", "adapter"])["rho_adapted"]
    base_d = pp[pp["backbone"] == "base"].set_index(["set", "adapter"])["delta"]
    for (bb, s), g in pp.groupby(["backbone", "set"]):
        r = {"backbone": bb, "set": s, "n_adapters": len(g),
             "median_rho_adapted": g["rho_adapted"].median(),
             "median_rho_unadapted": g["rho_unadapted"].median(),
             "median_delta": g["delta"].median(),
             "min_delta": g["delta"].min(),
             "n_delta_positive": int((g["delta"] > 0).sum()),
             "n_adapters_p_lt_05": int(((g["delta"] > 0) & (g["p_wilcoxon"] < .05)).sum()),
             "p_wilcoxon_over_adapters": stats.wilcoxon(g["delta"]).pvalue}
        if s != "train" and (bb, g["adapter"].iloc[0]) in train.index:
            x = train.loc[bb].reindex(g["adapter"]).to_numpy()
            r["spearman_vs_train_rho"], r["p_spearman_vs_train"] = stats.spearmanr(
                x, g["rho_adapted"])
        if bb == "instruct":
            x = base_d.loc[s].reindex(g["adapter"]).to_numpy()
            r["spearman_delta_vs_base"], r["p_spearman_delta_vs_base"] = \
                stats.spearmanr(x, g["delta"])
        rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "heldout_rho_summary.csv", index=False)

    sp, sps = specificity(long, primary, a.n_perm)
    sp.to_csv(out / "heldout_rho_specificity_per_adapter.csv", index=False)
    sps.to_csv(out / "heldout_rho_specificity_summary.csv", index=False)

    f = lambda v: f"{v:.4g}"
    print("=== per adapter ===")
    print(pa.to_string(index=False, float_format=f))
    print("\n=== across adapters ===")
    print(summ.to_string(index=False, float_format=f))
    if len(sps):
        print("\n=== specificity (own-map gain minus other-map gain) ===")
        print(sps.to_string(index=False, float_format=f))
    print(f"\n[done] {out}")


if __name__ == "__main__":
    main()
