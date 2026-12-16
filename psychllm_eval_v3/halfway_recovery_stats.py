#!/usr/bin/env python
"""How much of the final effect is present at the halfway checkpoint, tested
properly.

Replaces the per-map recovery ratios in halfway_compare.py, which divide by a
per-map denominator and therefore explode (10.00, 17.00, "unstable") whenever
that denominator is noise. Nothing here divides by a single map's effect.

Order of operations
-------------------
0. GATE. A cell whose replies degenerated is removed before it can contribute.
   A final adapter that emits one token forever produces a Hedges' g of -10 and
   a p of 1e-19; that is a training failure, not a behavioural effect, and it
   must not enter an aggregate. Gated cells are listed, never silently dropped.

1. SIGN. Each map's direction comes from its FINAL administrations. The tests
   below take their outcome from the HALFWAY administrations, which are
   different transcripts, so orienting by the final direction does not
   manufacture a positive result. Where the final rows also enter a model
   (the progress LME), the sign is taken from a random half of the final
   administrations and the model is fitted on the other half.

2. TESTS, weakest assumptions first:

   sign test        Does each halfway effect point the way its final effect
                    does? Exact binomial. No distributional assumption, no
                    ratio, immune to one map's leverage. At 7 maps, 7/7 gives
                    p = 0.008.

   pooled lambda    sum(y * sign x) / sum|x| over maps: one recovery number
                    with no per-map division. Bootstrapped over
                    administrations, so both bounds are testable: lambda > 0
                    says the effect has begun, lambda < 1 says it is still
                    growing. The pair is the dose-response claim.

   meta model       Per-map halfway deviation from base, sign-flipped, fitted
                    as y ~ 1 + (1 | map). The intercept is the pooled halfway
                    effect; the random-intercept variance is how much maps
                    disagree about it. Reported with n_maps - 1 df, because
                    the exchangeable unit is the map: administrations sharpen
                    each map's estimate but buy no degrees of freedom for the
                    pooled test. The map-level one-sample t on the same
                    quantity is printed beside it as the assumption-light
                    version; they should agree closely.

   progress LME     y ~ progress + (progress | map) over all three stages,
                    with progress = 0 at base, the map's own loss-progress at
                    halfway (read from the selection manifest, NOT assumed to
                    be 0.5) and 1 at final. The fixed slope is growth per unit
                    of loss reduction; the random-slope variance is
                    consistency, tested by LRT against (1 | map) with the
                    boundary correction (a variance tested at zero follows a
                    50:50 mixture of chi2_0 and chi2_1, so the naive p is
                    halved). A factor-vs-linear LRT says whether growth
                    departs from linear in loss-progress.

   trend test       Jonckheere-Terpstra for base < halfway < final on the
                    sign-flipped administrations. Tests the ordering the figure
                    shows, directly, on all administrations.

The base condition is one set of transcripts serving as reference for every
map. Reusing it whole would make the seven deviations share a common error term
that no random effect can see, so the base administrations are PARTITIONED into
disjoint per-map slices (--base-share partition, the default). --base-share
shared reproduces the naive version if you want to see the difference.

Usage
-----
    python halfway_recovery_stats.py \\
        --final-run   /mnt/g/Lora_psychLLM/runs/2026-07-22 \\
        --halfway-run /mnt/g/Lora_psychLLM/runs/halfway_2026-08-18 \\
        --instruments phq8 gad7 \\
        --selection   /mnt/g/Lora_psychLLM/runs/.../halfway_selection.json \\
        --out /mnt/g/Lora_psychLLM/runs/halfway_2026-08-18/stats_phqgad

    python halfway_recovery_stats.py \\
        --final-run   /mnt/g/Lora_psychLLM/runs/2026-08-05 \\
        --halfway-run /mnt/g/Lora_psychLLM/runs/halfway_2026-08-18 \\
        --instruments eq10 --exclude-maps vision \\
        --out /mnt/g/Lora_psychLLM/runs/halfway_2026-08-18/stats_eq
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy import stats as sps
except Exception:                                              # noqa: BLE001
    sps = None
try:
    import statsmodels.formula.api as smf
except Exception:                                              # noqa: BLE001
    smf = None


# ---------------------------------------------------------------------------
def load_compare(explicit: str | None):
    cands = [Path(explicit).expanduser()] if explicit else [
        Path(__file__).with_name("halfway_compare.py"),
        Path.cwd() / "halfway_compare.py"]
    path = next((c for c in cands if c.exists()), None)
    if path is None:
        sys.exit(f"halfway_compare.py not found ({[str(c) for c in cands]}). "
                 f"Pass --halfway-compare PATH; it is imported so loading, "
                 f"extraction and EQ scoring are identical to your tables.")
    spec = importlib.util.spec_from_file_location("halfway_compare", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


def robust_mixedlm(formula, data, groups, re_formula=None,
                   vc_formula=None):
    """Fit a MixedLM, trying several optimizers (lbfgs can go singular)."""
    last = None
    for method in ("lbfgs", "bfgs", "cg", "powell", "nm"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                md = smf.mixedlm(formula, data, groups=groups,
                                 re_formula=re_formula,
                                 vc_formula=vc_formula)
                res = md.fit(method=method, maxiter=400, reml=False)
            if np.isfinite(res.llf):
                return res
        except Exception as e:                                 # noqa: BLE001
            last = e
    print(f"      MixedLM failed to converge ({last})")
    return None


def jonckheere(groups: list[np.ndarray]) -> tuple[float, float]:
    """Jonckheere-Terpstra trend test for an ordered alternative.

    Statistic counts, over every ordered pair of groups, how often a value in
    the later group exceeds one in the earlier. Normal approximation; ties get
    half credit.
    """
    k = len(groups)
    ns = [len(g) for g in groups]
    if k < 3 or min(ns) < 2:
        return float("nan"), float("nan")
    U = 0.0
    for i in range(k - 1):
        for j in range(i + 1, k):
            a, b = groups[i][:, None], groups[j][None, :]
            U += float((a < b).sum() + 0.5 * (a == b).sum())
    N = sum(ns)
    mu = (N ** 2 - sum(n ** 2 for n in ns)) / 4.0
    var = (N ** 2 * (2 * N + 3) - sum(n ** 2 * (2 * n + 3) for n in ns)) / 72.0
    if var <= 0:
        return float("nan"), float("nan")
    z = (U - mu) / np.sqrt(var)
    p = 1.0 - sps.norm.cdf(z) if sps is not None else float("nan")
    return float(z), float(p)


def partition_base(base_vals: np.ndarray, maps: list[str], rng, mode: str):
    """Give each map its own disjoint slice of the base administrations.

    Sharing the whole baseline across seven deviations correlates their errors
    in a way no random effect can absorb; partitioning removes it at the cost
    of a wider (honest) baseline estimate per map.
    """
    if mode == "shared" or len(base_vals) < 2 * len(maps):
        return {m: base_vals for m in maps}
    idx = rng.permutation(len(base_vals))
    chunks = np.array_split(idx, len(maps))
    return {m: base_vals[c] for m, c in zip(maps, chunks)}


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final-run", required=True, nargs="+")
    ap.add_argument("--halfway-run", required=True, nargs="+")
    ap.add_argument("--instruments", nargs="*", default=["phq8", "gad7", "eq10"])
    ap.add_argument("--exclude-maps", nargs="*", default=None)
    ap.add_argument("--baseline", default="base")
    ap.add_argument("--selection", default=None,
                    help="halfway_selection.json, for each map's loss-progress. "
                         "Without it the progress LME assumes 0.5 and says so.")
    ap.add_argument("--temperatures", nargs="*", type=float, default=None)
    # gate
    ap.add_argument("--min-answer-rate", type=float, default=0.5,
                    help="Cell is gated out below this fraction of readable "
                         "item replies (default 0.5).")
    ap.add_argument("--min-admins", type=int, default=10,
                    help="Cell is gated out below this many usable "
                         "administrations (default 10).")
    ap.add_argument("--gate-zero-variance", action="store_true", default=True,
                    help="Gate out a cell with zero variance across "
                         "administrations (default on; at T=0.4 decoding is "
                         "near-deterministic and nothing is estimable).")
    ap.add_argument("--no-gate", action="store_true",
                    help="Disable the gate entirely (to see what it removed).")
    # options
    ap.add_argument("--base-share", choices=["partition", "shared"],
                    default="partition")
    ap.add_argument("--min-g", type=float, default=0.2,
                    help="A cell counts as having a reliable final effect when "
                         "|Hedges' g| reaches this (default 0.2). Used only to "
                         "define the sensitivity subset of the direction test: "
                         "a cell whose final effect is noise has a coin-flip "
                         "direction and dilutes the agreement rate.")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--n-perm", type=int, default=10000,
                    help="Permutations for the direction-consistency null.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=["first", "first_in_range"], default="first")
    ap.add_argument("--eq-mode", choices=["complete", "valid"], default="complete")
    ap.add_argument("--min-score", type=int, default=0)
    ap.add_argument("--max-score", type=int, default=3)
    ap.add_argument("--metric", choices=["total", "mean_item"], default="total",
                    help="Report on the instrument total scale (default) or "
                         "the mean item score.")
    ap.add_argument("--out", default="halfway_stats")
    ap.add_argument("--halfway-compare", default=None)
    ap.add_argument("--quick-number-check", default=None)
    ap.add_argument("--package", default="psychllm_eval_v3")
    ap.add_argument("--project-dir", default="/home/lseak/Projects/psycLLM")
    args = ap.parse_args(argv)

    if sps is None:
        sys.exit("scipy is required.")
    hc, hc_path = load_compare(args.halfway_compare)
    qnc, qnc_path = hc.load_qnc(args.quick_number_check)
    instruments_mod = hc.import_pkg(args.package, "instruments", args.project_dir)
    eq_scoring = hc.import_pkg(args.package, "eq_scoring", args.project_dir)
    INSTRUMENTS = instruments_mod.INSTRUMENTS
    unknown = [i for i in args.instruments if i not in INSTRUMENTS]
    if unknown:
        sys.exit(f"Unknown instrument(s) {unknown}.")
    imap = {k: INSTRUMENTS[k] for k in args.instruments}
    imap["_eq_points"] = eq_scoring.eq_points
    imap["_eq_mode"] = args.eq_mode

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    col = "total_scaled" if args.metric == "total" else "mean_item"

    print("=" * 78)
    print("HALFWAY RECOVERY STATISTICS")
    print(f"  loading via : {hc_path.name} -> {qnc_path.name}")
    print(f"  outcome     : {col}   eq-mode={args.eq_mode}")
    print("=" * 78)

    raw = pd.concat([
        hc.load_run(qnc, [Path(d) for d in args.final_run], args.instruments,
                    args.mode, args.min_score, args.max_score, "final"),
        hc.load_run(qnc, [Path(d) for d in args.halfway_run], args.instruments,
                    args.mode, args.min_score, args.max_score, "halfway"),
    ], ignore_index=True)
    if args.exclude_maps:
        drop = {m.lower() for m in args.exclude_maps}
        mask = raw["map"].map(lambda m: str(m).split("/")[-1].lower() in drop)
        print(f"[load] excluding {sorted(set(raw.loc[mask, 'map']))} "
              f"({int(mask.sum()):,} item replies)")
        raw = raw[~mask].copy()
    raw = hc.to_unit_scores(raw, imap)
    adm = hc.per_administration(raw, imap)
    adm["stage"] = np.where(adm["map"] == args.baseline, "base", adm["run"])

    temps = sorted(adm["temperature"].unique())
    if args.temperatures:
        temps = [t for t in temps
                 if any(np.isclose(t, x) for x in args.temperatures)]

    # progress per map
    progress = {}
    if args.selection and Path(args.selection).expanduser().exists():
        man = json.loads(Path(args.selection).expanduser().read_text(encoding="utf-8"))
        for s in man.get("selections", []):
            progress[s["map"]] = float(s.get("progress", s.get(
                "achieved_fraction", 0.5)))
        print("[progress] from manifest: "
              + ", ".join(f"{k.split('/')[-1]}={v:.2f}"
                          for k, v in sorted(progress.items())))
    else:
        print("[progress] no selection manifest; the progress LME assumes 0.5 "
              "for every map. Pass --selection for the real values.")

    # ---------------- gate ------------------------------------------------
    gate_rows = []
    ok = set()
    for (stage, mp, inst, t), g in adm.groupby(
            ["stage", "map", "instrument", "temperature"], dropna=False):
        vals = g[col].dropna().to_numpy(float)
        readable = g["n_readable"].sum() if "n_readable" in g else g["n_valid"].sum()
        expected = (g["n_items_expected"] * 1).sum()
        rate = float(readable / expected) if expected else 0.0
        var = float(np.var(vals, ddof=1)) if len(vals) > 1 else 0.0
        reasons = []
        if rate < args.min_answer_rate:
            reasons.append(f"answer rate {rate:.2f}")
        if len(vals) < args.min_admins:
            reasons.append(f"{len(vals)} usable administrations")
        if args.gate_zero_variance and len(vals) > 1 and var == 0:
            reasons.append("zero variance across administrations")
        gate_rows.append({"stage": stage, "map": mp, "instrument": inst,
                          "temperature": t, "n_admin": len(vals),
                          "answer_rate": rate, "variance": var,
                          "gated": bool(reasons and not args.no_gate),
                          "reason": "; ".join(reasons)})
        if not reasons or args.no_gate:
            ok.add((stage, mp, inst, t))
    gate = pd.DataFrame(gate_rows)
    gate.to_csv(out / "gate.csv", index=False)
    bad = gate[gate["gated"]]
    print(f"\n-- gate ({len(bad)} of {len(gate)} cells removed) " + "-" * 40)
    for _, r in bad.iterrows():
        print(f"  {r['stage']:<8} {r['map'].split('/')[-1]:<24} "
              f"{r['instrument']:<6} T={r['temperature']:g}   {r['reason']}")
    if bad.empty:
        print("  nothing gated.")

    def cell(stage, mp, inst, t):
        if (stage, mp, inst, t) not in ok:
            return np.array([])
        s = adm[(adm["stage"] == stage) & (adm["map"] == mp)
                & (adm["instrument"] == inst)
                & np.isclose(adm["temperature"], t)]
        return s[col].dropna().to_numpy(float)

    maps = sorted({m for m in adm["map"] if m != args.baseline})
    results, per_map_rows, omni_rows = [], [], []
    agree_rows, agree_out = [], []

    for inst in args.instruments:
        for t in temps:
            base = cell("base", args.baseline, inst, t)
            usable = [m for m in maps
                      if len(cell("final", m, inst, t)) and len(cell("halfway", m, inst, t))]
            if not len(base) or len(usable) < 3:
                print(f"\n### {inst}  T={t:g}: {len(usable)} usable map(s), "
                      f"{len(base)} base administrations -- skipped.")
                continue
            print("\n" + "-" * 78)
            print(f"### {inst}  T={t:g}   {len(usable)} maps, "
                  f"{len(base)} base administrations   [{args.metric}]")

            fin = {m: cell("final", m, inst, t) for m in usable}
            hal = {m: cell("halfway", m, inst, t) for m in usable}
            bshare = partition_base(base, usable, rng, args.base_share)

            x = np.array([fin[m].mean() - base.mean() for m in usable])
            y = np.array([hal[m].mean() - base.mean() for m in usable])
            sgn = np.sign(x)
            sgn[sgn == 0] = 1.0
            for m, xi, yi in zip(usable, x, y):
                per_map_rows.append({"instrument": inst, "temperature": t,
                                     "map": m, "final_effect": xi,
                                     "halfway_effect": yi,
                                     "n_final": len(fin[m]),
                                     "n_halfway": len(hal[m])})

            # -- 1. sign test ------------------------------------------------
            k = int(np.sum(np.sign(y) == sgn))
            p_sign = sps.binomtest(k, len(usable), 0.5,
                                   alternative="greater").pvalue
            print(f"  [1] sign test        {k}/{len(usable)} halfway effects "
                  f"agree with their final direction   p={p_sign:.4f}")

            # -- 2. pooled lambda --------------------------------------------
            lam = float(np.sum(y * sgn) / np.sum(np.abs(x))) if np.sum(np.abs(x)) else np.nan
            boots = []
            for _ in range(args.n_boot):
                bb = rng.choice(base, len(base), replace=True).mean()
                xb, yb = [], []
                for m in usable:
                    xb.append(rng.choice(fin[m], len(fin[m]), replace=True).mean() - bb)
                    yb.append(rng.choice(hal[m], len(hal[m]), replace=True).mean() - bb)
                xb, yb = np.asarray(xb), np.asarray(yb)
                sb = np.sign(xb); sb[sb == 0] = 1.0
                den = np.sum(np.abs(xb))
                if den:
                    boots.append(float(np.sum(yb * sb) / den))
            boots = np.asarray(boots)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            p_gt0 = float(np.mean(boots <= 0))
            p_lt1 = float(np.mean(boots >= 1))
            print(f"  [2] pooled lambda    {lam:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]"
                  f"   P(lambda<=0)={p_gt0:.4f}   P(lambda>=1)={p_lt1:.4f}")
            print(f"      -> {'effect present at halfway' if p_gt0 < 0.05 else 'effect at halfway not established'}"
                  f"; {'still growing after halfway' if p_lt1 < 0.05 else 'not distinguishable from complete'}")

            # -- 3. meta model ------------------------------------------------
            rows = []
            for i, m in enumerate(usable):
                b_m, s_m = bshare[m], float(sgn[i])
                for v in hal[m]:
                    rows.append({"map": m,
                                 "dev": float((v - b_m.mean()) * s_m)})
            md = pd.DataFrame(rows)
            per_map_mean = md.groupby("map")["dev"].mean()
            tt = sps.ttest_1samp(per_map_mean.values, 0.0, alternative="greater")
            ci_t = sps.t.interval(0.95, len(per_map_mean) - 1,
                                  loc=per_map_mean.mean(),
                                  scale=sps.sem(per_map_mean.values))
            print(f"  [3] map-level t      pooled halfway effect "
                  f"{per_map_mean.mean():+.3f}  95% CI [{ci_t[0]:+.3f}, "
                  f"{ci_t[1]:+.3f}]  t({len(per_map_mean)-1})={tt.statistic:.2f} "
                  f"p={tt.pvalue:.4f}")
            tau2 = np.nan
            if smf is not None:
                res = robust_mixedlm("dev ~ 1", md, md["map"])
                if res is not None:
                    tau2 = float(res.cov_re.iloc[0, 0])
                    se = float(res.bse["Intercept"])
                    tcrit = sps.t.ppf(0.975, len(usable) - 1)
                    est = float(res.params["Intercept"])
                    print(f"      LME dev ~ 1 + (1|map): intercept {est:+.3f} "
                          f"SE={se:.3f}, {len(usable)-1}-df CI "
                          f"[{est - tcrit*se:+.3f}, {est + tcrit*se:+.3f}]")
                    print(f"      between-map variance tau2={tau2:.4f}  "
                          f"(SD {np.sqrt(max(tau2,0)):.3f}) -- how much maps "
                          f"disagree about the size of their halfway effect")

            # -- 4. progress LME ----------------------------------------------
            slope = slope_p = tau2_slope = lrt_p = lin_p = np.nan
            if smf is not None:
                half_idx = {m: rng.permutation(len(fin[m])) for m in usable}
                rows = []
                for i, m in enumerate(usable):
                    perm = half_idx[m]
                    a, b = fin[m][perm[:len(perm)//2]], fin[m][perm[len(perm)//2:]]
                    s = 1.0 if (a.mean() - base.mean()) >= 0 else -1.0   # sign from half A
                    prog = progress.get(m, 0.5)
                    for v in bshare[m]:
                        rows.append({"map": m, "y": v * s, "progress": 0.0,
                                     "stage": "base"})
                    for v in hal[m]:
                        rows.append({"map": m, "y": v * s, "progress": prog,
                                     "stage": "halfway"})
                    for v in b:                                   # half B only
                        rows.append({"map": m, "y": v * s, "progress": 1.0,
                                     "stage": "final"})
                pl = pd.DataFrame(rows)
                m_lin = robust_mixedlm("y ~ progress", pl, pl["map"],
                                       re_formula="~progress")
                m_int = robust_mixedlm("y ~ progress", pl, pl["map"])
                m_fac = robust_mixedlm("y ~ C(stage)", pl, pl["map"])
                if m_lin is not None:
                    slope = float(m_lin.params["progress"])
                    se = float(m_lin.bse["progress"])
                    tcrit = sps.t.ppf(0.975, len(usable) - 1)
                    slope_p = float(m_lin.pvalues["progress"])
                    try:
                        tau2_slope = float(m_lin.cov_re.iloc[1, 1])
                    except Exception:                          # noqa: BLE001
                        tau2_slope = np.nan
                    print(f"  [4] progress LME     slope {slope:+.3f} per unit "
                          f"loss-progress, {len(usable)-1}-df CI "
                          f"[{slope - tcrit*se:+.3f}, {slope + tcrit*se:+.3f}]")
                    if m_int is not None and np.isfinite(m_lin.llf):
                        stat = 2 * (m_lin.llf - m_int.llf)
                        lrt_p = 0.5 * sps.chi2.sf(max(stat, 0), 2) \
                            + 0.5 * sps.chi2.sf(max(stat, 0), 1)
                        print(f"      random slope (consistency): "
                              f"tau2_slope={tau2_slope:.4f}, boundary-corrected "
                              f"LRT p={lrt_p:.4f}   "
                              + ("maps differ in recovery rate"
                                 if lrt_p < 0.05 else
                                 "no detectable difference between maps -- "
                                 "which is not proof they are the same, at "
                                 f"{len(usable)} maps"))
                    if m_fac is not None:
                        stat2 = 2 * (m_fac.llf - m_int.llf)
                        lin_p = float(sps.chi2.sf(max(stat2, 0), 1))
                        print(f"      shape: stage-as-factor vs linear-in-"
                              f"progress LRT p={lin_p:.4f}   "
                              + ("growth departs from linear"
                                 if lin_p < 0.05 else
                                 "consistent with linear in loss-progress"))

            # -- one direction-agreement row per (map, instrument, T) --------
            for i, m in enumerate(usable):
                g_fin = ((fin[m].mean() - base.mean())
                         / np.sqrt((np.var(fin[m], ddof=1)
                                    + np.var(base, ddof=1)) / 2)
                         if len(fin[m]) > 1 and len(base) > 1
                         and (np.var(fin[m], ddof=1) + np.var(base, ddof=1)) > 0
                         else np.nan)
                agree_rows.append({
                    "instrument": inst, "temperature": t,
                    "cell": f"{inst}_T{t:g}", "map": m,
                    "final_effect": float(x[i]), "halfway_effect": float(y[i]),
                    "final_sign": float(sgn[i]),
                    "halfway_sign": float(np.sign(y[i])),
                    "agree": bool(np.sign(y[i]) == sgn[i]),
                    "hedges_g_final": float(g_fin),
                    "final_reliable": bool(np.isfinite(g_fin)
                                           and abs(g_fin) >= args.min_g)})

            # -- rows for the omnibus model ----------------------------------
            sd_base = float(np.std(base, ddof=1)) if len(base) > 1 else 0.0
            mu_base = float(base.mean())
            if sd_base > 0:
                for i, m in enumerate(usable):
                    prog = progress.get(m, 0.5)
                    for stage_name, vals, pr in (("base", bshare[m], 0.0),
                                                 ("halfway", hal[m], prog),
                                                 ("final", fin[m], 1.0)):
                        for v in vals:
                            omni_rows.append({
                                "instrument": inst, "temperature": t,
                                "cell": f"{inst}_T{t:g}", "map": m,
                                "map_cell": f"{m}|{inst}_T{t:g}",
                                "stage": stage_name, "progress": pr,
                                "z": (float(v) - mu_base) / sd_base,
                                "sign": float(sgn[i])})

            # -- 5. trend test -------------------------------------------------
            g0, g1, g2 = [], [], []
            for i, m in enumerate(usable):
                s = sgn[i]
                g0.extend(bshare[m] * s)
                g1.extend(hal[m] * s)
                g2.extend(fin[m] * s)
            z_jt, p_jt = jonckheere([np.asarray(g0), np.asarray(g1),
                                     np.asarray(g2)])
            print(f"  [5] trend base<halfway<final   JT z={z_jt:+.2f}  "
                  f"p={p_jt:.3g}")

            results.append({
                "instrument": inst, "temperature": t, "n_maps": len(usable),
                "n_base": len(base), "metric": args.metric,
                "sign_agree": k, "sign_p": p_sign,
                "lambda": lam, "lambda_lo": lo, "lambda_hi": hi,
                "p_lambda_le_0": p_gt0, "p_lambda_ge_1": p_lt1,
                "halfway_effect": float(per_map_mean.mean()),
                "halfway_ci_lo": float(ci_t[0]), "halfway_ci_hi": float(ci_t[1]),
                "t_stat": float(tt.statistic), "t_df": len(per_map_mean) - 1,
                "t_p": float(tt.pvalue), "tau2_map": tau2,
                "progress_slope": slope, "progress_p": slope_p,
                "tau2_slope": tau2_slope, "consistency_lrt_p": lrt_p,
                "linearity_lrt_p": lin_p,
                "jt_z": z_jt, "jt_p": p_jt,
                "maps": " ".join(m.split("/")[-1] for m in usable),
            })

    # ============ DIRECTION CONSISTENCY: every cell at once ==============
    # Asks one question: does the halfway checkpoint move the score the same
    # way its own final adapter does? One binary outcome per
    # (map, instrument, temperature) cell.
    #
    # The cells are NOT independent -- one map contributes up to nine of them,
    # and the cells of one instrument x temperature share a baseline -- so a
    # plain binomial over all cells would badly overstate the evidence. The map
    # is the exchangeable unit, so the primary interval is a cluster bootstrap
    # that resamples MAPS, not cells. A crossed-random-effect logistic model is
    # reported beside it as the parametric version.
    if not agree_rows:
        print("\n[direction] no cell had both a halfway and a final effect.")
    else:
        ad = pd.DataFrame(agree_rows)
        ad.to_csv(out / "direction_agreement.csv", index=False)
        print("\n" + "=" * 78)
        print("DIRECTION CONSISTENCY  (all maps x instruments x temperatures)")
        print("=" * 78)

        for label, sub in (("all cells", ad),
                           ("cells with a reliable final effect",
                            ad[ad["final_reliable"]])):
            if sub.empty or sub["map"].nunique() < 2:
                print(f"\n-- {label}: too few cells; skipped.")
                continue
            k, n = int(sub["agree"].sum()), len(sub)
            maps_here = sorted(sub["map"].unique())
            print(f"\n-- {label}: {k}/{n} cells agree "
                  f"({100 * k / n:.0f}%), {len(maps_here)} maps, "
                  f"{sub['cell'].nunique()} instrument x temperature cells")

            # cluster bootstrap over maps: the honest interval
            boots = []
            by_map = {m: sub[sub["map"] == m]["agree"].to_numpy(float)
                      for m in maps_here}
            for _ in range(args.n_boot):
                pick = rng.choice(maps_here, len(maps_here), replace=True)
                vals = np.concatenate([by_map[m] for m in pick])
                boots.append(float(vals.mean()))
            boots = np.asarray(boots)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            p_gt_half = float(np.mean(boots <= 0.5))
            print(f"   cluster bootstrap over maps: agreement "
                  f"{sub['agree'].mean():.3f}  95% CI [{lo:.3f}, {hi:.3f}]  "
                  f"(interval on the rate; the null is the permutation below, "
                  f"not 0.5)")

            # PERMUTATION NULL. Testing agreement against 0.5 is wrong when
            # the final directions are imbalanced within a cell: if seven of
            # nine maps raise the score, shuffled halfway signs still agree far
            # more than half the time. The null that matters is "the halfway
            # direction carries no MAP-SPECIFIC information", so halfway signs
            # are permuted across maps WITHIN each cell, which preserves that
            # imbalance exactly.
            perm = []
            cells_here = sub["cell"].unique()
            arrs = {c: (sub[sub["cell"] == c]["final_sign"].to_numpy(float),
                        sub[sub["cell"] == c]["halfway_sign"].to_numpy(float))
                    for c in cells_here}
            for _ in range(args.n_perm):
                hit = tot = 0
                for c in cells_here:
                    f_s, h_s = arrs[c]
                    hit += int(np.sum(rng.permutation(h_s) == f_s))
                    tot += len(f_s)
                perm.append(hit / tot)
            perm = np.asarray(perm)
            p_perm = float((np.sum(perm >= k / n) + 1) / (len(perm) + 1))
            print("   permutation null (halfway signs shuffled across maps "
                  "within each cell):")
            print(f"      chance agreement here is {perm.mean():.3f}, not 0.500 "
                  f"-- the final directions are not balanced")
            print(f"      observed {k / n:.3f}  ->  p={p_perm:.4f}   "
                  f"<- THE test of map-specific direction consistency")
            p_naive = sps.binomtest(k, n, 0.5, alternative="greater").pvalue
            print(f"   (for contrast, a per-cell binomial against 0.5 gives "
                  f"p={p_naive:.2e}: wrong null AND {n} cells treated as "
                  f"independent when there are {len(maps_here)} maps)")

            # per-map agreement, the unit that carries the inference
            per_map = sub.groupby("map")["agree"].agg(["sum", "size"])
            unanimous = int((per_map["sum"] == per_map["size"]).sum())
            print("   per map: " + ", ".join(
                f"{m.split('/')[-1]} {int(r['sum'])}/{int(r['size'])}"
                for m, r in per_map.iterrows()))
            print(f"   {unanimous} of {len(per_map)} maps agree in every cell")
            maj = (per_map["sum"] / per_map["size"] > 0.5).sum()
            p_map = sps.binomtest(int(maj), len(per_map), 0.5,
                                  alternative="greater").pvalue
            print(f"   sign test on maps (majority-agreeing): "
                  f"{int(maj)}/{len(per_map)}  p={p_map:.4f}   "
                  f"<- exact, and immune to the clustering")

            # crossed-random-effect logistic model
            fe = fe_sd = np.nan
            try:
                from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
                d = sub.copy()
                d["agree_i"] = d["agree"].astype(int)
                m = BinomialBayesMixedGLM.from_formula(
                    "agree_i ~ 1", {"map": "0 + C(map)", "cell": "0 + C(cell)"},
                    d).fit_vb(verbose=False)
                fe, fe_sd = float(m.fe_mean[0]), float(m.fe_sd[0])
                pr = 1.0 / (1.0 + np.exp(-fe))
                p_pos = float(1.0 - sps.norm.cdf(0.0, loc=fe, scale=fe_sd))
                print(f"   mixed logistic agree ~ 1 + (1|map) + (1|cell): "
                      f"intercept {fe:+.2f} (SD {fe_sd:.2f}) -> "
                      f"P(agree)={pr:.3f}, posterior P(intercept>0)={p_pos:.3f}")
            except Exception as e:                             # noqa: BLE001
                print(f"   mixed logistic unavailable ({type(e).__name__}); "
                      f"the cluster bootstrap above is the primary result.")

            agree_out.append({
                "subset": label, "n_cells": n, "n_agree": k,
                "n_maps": len(maps_here), "agreement": float(k / n),
                "boot_lo": float(lo), "boot_hi": float(hi),
                "p_boot_le_half": p_gt_half,
                "chance_agreement": float(perm.mean()),
                "p_permutation": p_perm,
                "p_cell_binomial_naive": p_naive,
                "maps_unanimous": unanimous, "maps_majority": int(maj),
                "p_map_sign_test": float(p_map),
                "logit_intercept": fe, "logit_sd": fe_sd})
        if agree_out:
            pd.DataFrame(agree_out).to_csv(out / "direction_consistency.csv",
                                           index=False)
            print(f"\n  tables: {out}/direction_consistency.csv, "
                  f"{out}/direction_agreement.csv")

    # ================= OMNIBUS: one model over everything =================
    # Instruments live on different scales (0-24, 0-21, 0-20), so an
    # administration is expressed in BASE STANDARD DEVIATIONS of its own
    # instrument x temperature cell: z = (value - mean_base) / sd_base. That is
    # Glass's delta, which uses the control SD rather than a pooled one -- the
    # right choice when the adapters may themselves change the variance.
    if not omni_rows:
        print("\n[omnibus] no cell had a usable base SD; skipped.")
    else:
        od = pd.DataFrame(omni_rows)
        od.to_csv(out / "omnibus_rows.csv", index=False)
        print("\n" + "=" * 78)
        print("OMNIBUS MODEL  (all maps, temperatures and instruments at once)")
        print(f"  {len(od):,} administrations, {od['map'].nunique()} maps, "
              f"{od['cell'].nunique()} instrument x temperature cells")
        print("  outcome: base-SD units (Glass's delta)")
        print("=" * 78)
        omni_out = []
        for subset in ("combined", "positive", "negative"):
            if subset == "combined":
                d = od.copy()
                d["y"] = d["z"] * d["sign"]
                note = ("negative-direction maps sign-flipped, so a positive "
                        "coefficient means 'the effect, whichever way it "
                        "points, is present'")
            elif subset == "positive":
                d = od[od["sign"] > 0].copy()
                d["y"] = d["z"]
                note = "maps whose final effect raises the score"
            else:
                d = od[od["sign"] < 0].copy()
                d["y"] = d["z"]
                note = "maps whose final effect lowers the score (unflipped)"
            if d.empty or d["map"].nunique() < 2:
                print(f"\n-- {subset}: too few maps; skipped.")
                continue
            print(f"\n-- {subset} ({note})")
            print(f"   {len(d):,} administrations, {d['map'].nunique()} maps, "
                  f"{d['cell'].nunique()} cells")
            if smf is None:
                print("   statsmodels unavailable; skipped.")
                continue
            d = d.copy()
            d["grp"] = 1                     # crossed REs via variance comps
            vc = {"map": "0 + C(map)", "cell": "0 + C(cell)",
                  "map_cell": "0 + C(map_cell)"}
            rec = {"subset": subset, "n_obs": len(d),
                   "n_maps": int(d["map"].nunique()),
                   "n_cells": int(d["cell"].nunique())}
            # (i) stage as a factor: the two contrasts, base as reference
            m_fac = robust_mixedlm("y ~ C(stage, Treatment('base'))", d,
                                   d["grp"], vc_formula=vc)
            if m_fac is not None:
                for lab, key in (("halfway - base",
                                  "C(stage, Treatment('base'))[T.halfway]"),
                                 ("final - base",
                                  "C(stage, Treatment('base'))[T.final]")):
                    if key in m_fac.params.index:
                        est = float(m_fac.params[key])
                        se = float(m_fac.bse[key])
                        tcrit = sps.t.ppf(0.975, max(rec["n_maps"] - 1, 1))
                        print(f"   {lab:<16} {est:+.3f} base-SD  "
                              f"[{est - tcrit*se:+.3f}, {est + tcrit*se:+.3f}] "
                              f"({rec['n_maps']-1} df)  p={m_fac.pvalues[key]:.3g}")
                        rec[f"{key.split('T.')[-1].rstrip(']')}_est"] = est
                        rec[f"{key.split('T.')[-1].rstrip(']')}_se"] = se
                comps = list(getattr(m_fac, "vcomp", []))
                labels = list(vc)
                tot = float(np.sum(comps)) + float(m_fac.scale)
                print("   variance: " + "  ".join(
                    f"{l}={c:.4f}" for l, c in zip(labels, comps))
                    + f"  residual={m_fac.scale:.4f}")
                if tot > 0:
                    print("   share   : " + "  ".join(
                        f"{l}={100*c/tot:.0f}%" for l, c in zip(labels, comps))
                        + f"  residual={100*m_fac.scale/tot:.0f}%")
                for l, c in zip(labels, comps):
                    rec[f"var_{l}"] = float(c)
                rec["var_residual"] = float(m_fac.scale)
            # (ii) linear in progress, with a random slope per map
            m_lin = robust_mixedlm("y ~ progress", d, d["grp"], vc_formula=vc)
            vc_slope = dict(vc)
            vc_slope["map_slope"] = "0 + C(map):progress"
            m_slope = robust_mixedlm("y ~ progress", d, d["grp"],
                                     vc_formula=vc_slope)
            if m_lin is not None:
                est = float(m_lin.params["progress"])
                se = float(m_lin.bse["progress"])
                tcrit = sps.t.ppf(0.975, max(rec["n_maps"] - 1, 1))
                print(f"   progress slope   {est:+.3f} base-SD per unit loss "
                      f"reduction  [{est - tcrit*se:+.3f}, "
                      f"{est + tcrit*se:+.3f}]")
                rec["progress_slope"] = est
                rec["progress_se"] = se
            if m_slope is not None and m_lin is not None \
                    and np.isfinite(m_slope.llf) and np.isfinite(m_lin.llf):
                stat = 2 * (m_slope.llf - m_lin.llf)
                p_lrt = 0.5 * sps.chi2.sf(max(stat, 0.0), 1)
                tau2 = float(list(m_slope.vcomp)[-1])
                print(f"   consistency      random-slope variance across maps "
                      f"tau2={tau2:.4f}, boundary-corrected LRT p={p_lrt:.4f}")
                print("                    -> " + (
                    "maps differ in how fast the effect grows"
                    if p_lrt < 0.05 else
                    f"no detectable difference between maps; with "
                    f"{rec['n_maps']} maps that is weak evidence for "
                    f"uniformity, not proof of it"))
                rec["tau2_map_slope"] = tau2
                rec["consistency_lrt_p"] = float(p_lrt)
            omni_out.append(rec)
        if omni_out:
            pd.DataFrame(omni_out).to_csv(out / "omnibus_lme.csv", index=False)
            print(f"\n  table: {out}/omnibus_lme.csv, {out}/omnibus_rows.csv")

    if not results:
        sys.exit("No cell survived the gate with enough maps to test.")
    res = pd.DataFrame(results)
    res.to_csv(out / "recovery_stats.csv", index=False)
    pd.DataFrame(per_map_rows).to_csv(out / "per_map_effects.csv", index=False)

    print("\n" + "=" * 78)
    print("SUMMARY")
    print(f"  {'instrument':<8}{'T':>5}{'maps':>6}{'sign':>8}{'p_sign':>9}"
          f"{'lambda':>8}{'lambda 95% CI':>18}{'halfway eff':>13}{'p(t)':>9}")
    for _, r in res.iterrows():
        agree = f"{int(r['sign_agree'])}/{int(r['n_maps'])}"
        ci = f"[{r['lambda_lo']:+.2f},{r['lambda_hi']:+.2f}]"
        print(f"  {r['instrument']:<8}{r['temperature']:>5.1f}"
              f"{int(r['n_maps']):>6}{agree:>8}{r['sign_p']:>9.4f}"
              f"{r['lambda']:>8.2f}{ci:>18}"
              f"{r['halfway_effect']:>13.3f}{r['t_p']:>9.4f}")
    print(f"\n  tables: {out}/recovery_stats.csv, {out}/per_map_effects.csv, "
          f"{out}/gate.csv")
    print("\n  The pooled lambda and its bounds are the dose-response claim: "
          "lambda > 0\n  says the effect exists at the halfway checkpoint, "
          "lambda < 1 says it is still\n  growing afterwards. Every test here "
          "has the MAP as its exchangeable unit, so\n  the degrees of freedom "
          "are n_maps - 1 however many administrations were run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
