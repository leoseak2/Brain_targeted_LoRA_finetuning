#!/usr/bin/env python
"""One test of cross-corpus consistency across every map, instrument and
temperature at once.

The RDM Mantel asks whether the *relational structure* over maps replicates,
separately per instrument, at n <= 9. This asks the complementary question with
far more units: does each map move the score in the same DIRECTION under both
corpora? One binary outcome per (map, instrument, temperature) cell.

Effects are taken against `base`, which is the unadapted model and therefore the
one condition that is genuinely identical in both runs. The scrambled controls
are NOT comparable (the Llama run scrambles combined_all_map_wo_Degenerative,
the WikiText run scrambles combined_domains_map) and are excluded. A
`--centre map-mean` alternative expresses each effect relative to the mean of
the other maps within the same corpus, which is robust to any global level
shift between corpora; run it as a sensitivity check.

The cells are NOT independent: one map contributes up to nine of them, and the
cells of one instrument x temperature share a baseline. A plain binomial over
cells would badly overstate the evidence. The map is the exchangeable unit, so:

  PRIMARY     cluster bootstrap resampling MAPS, for the agreement rate and CI.
  NULL        permutation shuffling the wikitext signs across maps WITHIN each
              cell, which preserves each cell's sign imbalance. Testing against
              0.5 would be wrong for the same reason it was wrong in the
              halfway analysis.
  PARAMETRIC  crossed random effects, agree ~ 1 + (1|map) + (1|cell), reported
              beside the bootstrap rather than instead of it.
  MAGNITUDE   effect_wiki ~ effect_synth with a random intercept per map, plus
              a map-clustered bootstrap of the correlation. Direction agreement
              can be high while magnitudes differ, and vice versa.

A cell whose synthetic effect is indistinguishable from zero has a coin-flip
direction and dilutes the agreement rate, so every statistic is also reported
on the subset of cells with a reliable synthetic effect (|t| >= --t-reliable).

Usage
-----
    python corpus_consistency.py \\
        --synth-long phq8=$FIN_NUM/quick_number_check/per_response.csv \\
                     gad7=$FIN_NUM/quick_number_check/per_response.csv \\
                     eq10=$FIN_EQ/eq_quick_check/eq_long_for_rsa.csv \\
        --wiki-long  phq8=$WIKI/quick_number_check/per_response.csv \\
                     gad7=$WIKI/quick_number_check/per_response.csv \\
                     eq10=$WIKI/eq_quick_check/eq_long_for_rsa.csv \\
        --maps depression anxiety cognition language manipulation memory reward \\
               vision combined_domains_map \\
        --out $WIKI/corpus_consistency
"""

from __future__ import annotations

import argparse
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from corpus_compare import load_rsa, normalise_to_temp_csv, parse_kv


# ---------------------------------------------------------------------------
# Per-cell effects
# ---------------------------------------------------------------------------

def admin_means(rsa, path: Path, instrument: str, known, tmpdir: Path,
                min_usable: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per administration: its mean item score.

    The administration is the independent unit (items within one generation are
    clustered, ICC ~ 0.5), so every effect below is computed on these means.
    """
    df = pd.read_csv(normalise_to_temp_csv(path, instrument, tmpdir),
                     keep_default_na=False, na_values=[""])
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df["map_key"] = df["map"].map(lambda r: rsa.normalise_map_name(r, known))
    df = df[df["map_key"].notna()].copy()

    usable = (df.groupby(["map_key", "temperature"])["score"]
                .apply(lambda s: s.notna().mean()).rename("usable_rate")
                .reset_index())
    ok = df.dropna(subset=["score"])
    adm = (ok.groupby(["map_key", "temperature", "rep"])["score"]
             .mean().rename("mean_item").reset_index())
    return adm, usable


def cell_effects(adm: pd.DataFrame, usable: pd.DataFrame, reference: str,
                 centre: str, min_usable: float) -> pd.DataFrame:
    """Effect per (map, temperature) against the reference or the map mean."""
    rows = []
    for temp, g in adm.groupby("temperature"):
        maps = [m for m in sorted(g["map_key"].unique()) if m != reference]
        if centre == "base":
            ref = g[g["map_key"] == reference]["mean_item"].values
            if len(ref) < 2:
                continue
        for m in maps:
            x = g[g["map_key"] == m]["mean_item"].values
            if len(x) < 2:
                continue
            if centre == "base":
                comp = ref
            else:  # map-mean: every other adapted map in this corpus/cell
                comp = g[(g["map_key"] != m) & (g["map_key"] != reference)][
                    "mean_item"].values
                if len(comp) < 2:
                    continue
            eff = x.mean() - comp.mean()
            se = np.sqrt(x.var(ddof=1) / len(x) + comp.var(ddof=1) / len(comp))
            u = usable[(usable["map_key"] == m) &
                       (usable["temperature"] == temp)]["usable_rate"]
            rows.append(dict(map=m, temperature=float(temp), effect=eff, se=se,
                             t=eff / se if se > 0 else np.nan,
                             n_admin=len(x),
                             usable_rate=float(u.iloc[0]) if len(u) else np.nan))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def spearman_inference(rsa, d: pd.DataFrame, n_perm: int, n_boot: int,
                       seed: int) -> dict:
    """Rank correspondence between the two corpora, with an honest null.

    The cells are clustered within maps, so the parametric p for a Spearman on
    n cells is badly overstated: 61 cells from 7 maps are not 61 independent
    observations. The null here permutes the wikitext effects across maps
    WITHIN each cell -- the same exchangeability as the sign test and the
    Mantel -- and the CI is a bootstrap over maps.
    """
    rng = np.random.default_rng(seed)
    obs = rsa.spearman(d["effect_synth"].values, d["effect_wiki"].values)
    groups = [g for _, g in d.groupby("cell")]
    null = np.empty(n_perm)
    for k in range(n_perm):
        xs, ys = [], []
        for g in groups:
            xs.append(g["effect_synth"].values)
            ys.append(rng.permutation(g["effect_wiki"].values))
        null[k] = rsa.spearman(np.concatenate(xs), np.concatenate(ys))
    p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1)

    maps = d["map"].unique()
    by_map = {m: g for m, g in d.groupby("map")}
    est = []
    for _ in range(n_boot):
        pick = rng.choice(maps, size=len(maps), replace=True)
        s = pd.concat([by_map[m] for m in pick], ignore_index=True)
        r = rsa.spearman(s["effect_synth"].values, s["effect_wiki"].values)
        if np.isfinite(r):
            est.append(r)
    lo, hi = (float(np.percentile(est, 2.5)),
              float(np.percentile(est, 97.5))) if est else (np.nan, np.nan)
    return dict(r=float(obs), p=float(p), lo=lo, hi=hi,
                null_mean=float(null.mean()))


def cluster_bootstrap(d: pd.DataFrame, col: str, n_boot: int,
                      seed: int) -> tuple[float, float, float]:
    """Resample MAPS with replacement; the map is the exchangeable unit."""
    rng = np.random.default_rng(seed)
    maps = d["map"].unique()
    by_map = {m: g[col].values for m, g in d.groupby("map")}
    est = []
    for _ in range(n_boot):
        pick = rng.choice(maps, size=len(maps), replace=True)
        vals = np.concatenate([by_map[m] for m in pick])
        est.append(np.nanmean(vals))
    return (float(np.nanmean(d[col])),
            float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5)))


def permutation_p(d: pd.DataFrame, n_perm: int, seed: int) -> tuple[float, float]:
    """Shuffle wikitext signs across maps within each cell.

    Preserves the sign imbalance of each (instrument, temperature) cell, so the
    null is 'no map-specific correspondence' rather than 'agreement is 50%'.
    """
    rng = np.random.default_rng(seed)
    obs = float((d["sign_synth"] == d["sign_wiki"]).mean())
    null = np.empty(n_perm)
    groups = [g for _, g in d.groupby("cell")]
    for k in range(n_perm):
        agree = []
        for g in groups:
            w = rng.permutation(g["sign_wiki"].values)
            agree.append(g["sign_synth"].values == w)
        null[k] = float(np.concatenate(agree).mean())
    p = (np.sum(null >= obs) + 1) / (n_perm + 1)
    return obs, float(p)


def crossed_logistic(d: pd.DataFrame):
    """agree ~ 1 + (1|map) + (1|cell), the parametric companion."""
    try:
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
        dd = d.copy()
        dd["agree_i"] = (dd["sign_synth"] == dd["sign_wiki"]).astype(int)
        if dd["agree_i"].nunique() < 2:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = BinomialBayesMixedGLM.from_formula(
                "agree_i ~ 1", {"map": "0 + C(map)", "cell": "0 + C(cell)"}, dd)
            r = m.fit_vb(verbose=False)
        b, s = float(r.fe_mean[0]), float(r.fe_sd[0])
        return dict(intercept=b, sd=s, lo=b - 1.96 * s, hi=b + 1.96 * s,
                    p_agree=1 / (1 + np.exp(-b)),
                    p_lo=1 / (1 + np.exp(-(b - 1.96 * s))),
                    p_hi=1 / (1 + np.exp(-(b + 1.96 * s))))
    except Exception as e:
        return {"error": str(e)}


def magnitude_lme(d: pd.DataFrame):
    """effect_wiki ~ effect_synth, random intercept per map."""
    try:
        import statsmodels.formula.api as smf
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = smf.mixedlm("effect_wiki ~ effect_synth", d,
                              groups=d["map"]).fit(method="lbfgs", maxiter=300)
        return dict(slope=float(res.params["effect_synth"]),
                    se=float(res.bse["effect_synth"]),
                    p=float(res.pvalues["effect_synth"]),
                    n=len(d))
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synth-long", nargs="+", required=True)
    ap.add_argument("--wiki-long", nargs="+", required=True)
    ap.add_argument("--instruments", nargs="+", default=None)
    ap.add_argument("--maps", nargs="+", default=None)
    ap.add_argument("--reference", default="base")
    ap.add_argument("--centre", choices=["base", "map-mean"], default="base",
                    help="base: effect vs the unadapted model (default). "
                         "map-mean: vs the other maps in the same corpus, "
                         "robust to a global level shift.")
    ap.add_argument("--min-usable", type=float, default=0.8,
                    help="Drop a (map, temperature) cell whose usable-response "
                         "rate is below this in EITHER corpus.")
    ap.add_argument("--t-reliable", type=float, default=2.0,
                    help="|t| for a synthetic effect to count as reliable.")
    ap.add_argument("--min-cells", type=int, default=0,
                    help="Drop a map that survives the coverage gate in fewer "
                         "than this many cells. A map that degenerates on most "
                         "instruments contributes only the cells where it "
                         "stayed coherent, which is a selected subset: its "
                         "agreement rate is then conditioned on coherence, not "
                         "an estimate of the map's consistency. Set to the "
                         "number of temperatures to require a map to survive "
                         "on at least one full instrument.")
    ap.add_argument("--min-instruments", type=int, default=0,
                    help="Drop a map surviving on fewer than this many "
                         "instruments, for the same reason.")
    ap.add_argument("--exclude-maps", nargs="+", default=[],
                    help="Drop these maps by name, in addition to the gates.")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rsa-path", default="rsa_analysis.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    rsa = load_rsa(Path(a.rsa_path).expanduser())
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="corpus_consistency_"))

    synth = parse_kv(a.synth_long, "--synth-long")
    wiki = parse_kv(a.wiki_long, "--wiki-long")
    insts = a.instruments or sorted(set(synth) & set(wiki))
    known = tuple(a.maps) if a.maps else tuple(rsa.DEFAULT_MAP_NAMES)
    known = tuple(set(known) | {a.reference})

    print("=" * 78)
    print("CROSS-CORPUS DIRECTION CONSISTENCY  (all maps x instruments x temps)")
    print(f"  centre: {a.centre}   reliable |t| >= {a.t_reliable}   "
          f"min usable {a.min_usable}")
    print("=" * 78)

    frames = []
    for inst in insts:
        eff = {}
        for tag, paths in (("synth", synth), ("wiki", wiki)):
            adm, usable = admin_means(rsa, paths[inst], inst, known, tmpdir,
                                      a.min_usable)
            eff[tag] = cell_effects(adm, usable, a.reference, a.centre,
                                    a.min_usable)
        m = eff["synth"].merge(eff["wiki"], on=["map", "temperature"],
                               suffixes=("_synth", "_wiki"))
        m["instrument"] = inst
        frames.append(m)

    d = pd.concat(frames, ignore_index=True)
    d = d[(d["usable_rate_synth"] >= a.min_usable) &
          (d["usable_rate_wiki"] >= a.min_usable)].copy()
    if d.empty:
        raise SystemExit("no cells survive the coverage gate")

    # Sparse-map gate. Applied AFTER the coverage filter, because the point is
    # precisely that a map may pass coverage in a handful of cells while having
    # degenerated everywhere else; those survivors are a selected sample.
    per_map = d.groupby("map").agg(n_cells=("map", "size"),
                                   n_inst=("instrument", "nunique"))
    thin = set(per_map[(per_map["n_cells"] < a.min_cells) |
                       (per_map["n_inst"] < a.min_instruments)].index)
    named = set(a.exclude_maps)
    removed = thin | named
    if removed:
        for m in sorted(removed):
            r = per_map.loc[m] if m in per_map.index else None
            why = "named" if m in named else (
                f"{int(r.n_cells)} cells on {int(r.n_inst)} instrument(s)")
            print(f"  [gate] dropping {m}: {why}")
        d = d[~d["map"].isin(removed)].copy()
        if d.empty:
            raise SystemExit("every map removed by the gates")

    d["cell"] = d["instrument"] + "|t" + d["temperature"].astype(str)
    d["sign_synth"] = np.sign(d["effect_synth"])
    d["sign_wiki"] = np.sign(d["effect_wiki"])
    d["agree"] = (d["sign_synth"] == d["sign_wiki"]).astype(int)
    d["reliable"] = d["t_synth"].abs() >= a.t_reliable
    d.to_csv(out / "cell_effects.csv", index=False)

    print(f"\n{len(d)} cells over {d['map'].nunique()} maps, "
          f"{d['instrument'].nunique()} instruments, "
          f"{d['temperature'].nunique()} temperatures "
          f"({int(d['reliable'].sum())} with a reliable synthetic effect)")

    rows = []
    for label, sub in (("all cells", d),
                       ("reliable synthetic effect", d[d["reliable"]])):
        if sub.empty or sub["map"].nunique() < 2:
            print(f"\n-- {label}: too few maps; skipped.")
            continue
        obs, lo, hi = cluster_bootstrap(sub, "agree", a.n_boot, a.seed)
        _, p_perm = permutation_p(sub, a.n_perm, a.seed)
        gl = crossed_logistic(sub)
        mg = magnitude_lme(sub)
        sp = spearman_inference(rsa, sub, a.n_perm, a.n_boot, a.seed)
        rs = sp["r"]

        print(f"\n-- {label}  ({len(sub)} cells, {sub['map'].nunique()} maps)")
        print(f"   agreement          : {obs:.3f}  "
              f"[{lo:.3f}, {hi:.3f}]  (map-clustered bootstrap)")
        print(f"   permutation p      : {p_perm:.4g}  "
              "(signs shuffled across maps within each cell)")
        if gl and "error" not in gl:
            print(f"   crossed logistic   : p(agree)={gl['p_agree']:.3f}  "
                  f"[{gl['p_lo']:.3f}, {gl['p_hi']:.3f}]")
        elif gl:
            print(f"   crossed logistic   : unavailable ({gl['error'][:50]})")
        if "error" not in mg:
            print(f"   magnitude slope    : {mg['slope']:+.3f} "
                  f"(SE {mg['se']:.3f}, p={mg['p']:.3g})")
        print(f"   effect Spearman    : {rs:+.3f}  "
              f"[{sp['lo']:+.3f}, {sp['hi']:+.3f}]  "
              f"perm p={sp['p']:.4g}  (map-permuted null, "
              f"not the n={len(sub)}-cell parametric p)")

        per_map = (sub.groupby("map")["agree"].agg(["mean", "size"])
                   .rename(columns={"mean": "agreement", "size": "n_cells"}))
        print("   per map: " + ", ".join(
            f"{m} {r.agreement:.2f}({int(r.n_cells)})"
            for m, r in per_map.iterrows()))

        rows.append(dict(subset=label, n_cells=len(sub),
                         n_maps=sub["map"].nunique(), agreement=obs,
                         ci_lo=lo, ci_hi=hi, p_perm=p_perm,
                         spearman=rs, spearman_p_perm=sp["p"],
                         spearman_ci_lo=sp["lo"], spearman_ci_hi=sp["hi"],
                         logistic_p_agree=gl.get("p_agree") if gl else np.nan,
                         slope=mg.get("slope", np.nan),
                         slope_p=mg.get("p", np.nan)))

    pd.DataFrame(rows).to_csv(out / "consistency_summary.csv", index=False)
    print(f"\nCSVs written to {out}/")
    print("Read the bootstrap CI, not the point estimate: with ~9 maps the "
          "map-clustered\ninterval is wide, and a non-significant permutation "
          "p is not evidence of\ninconsistency.")


if __name__ == "__main__":
    main()
