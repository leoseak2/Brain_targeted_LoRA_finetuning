#!/usr/bin/env python
"""Spin test analysis (CPU): does what an adapter does depend on where its target lies on the cortex?

Inputs: the cogat run (real maps), the spin run from spin_gpu.sh (the same maps, each rotated by one common spin)
and, optionally, the second independently trained instance of the real maps (the replication ceiling).

Why the primary test is about each map's own effect, not about the correspondence across maps. A common rotation
keeps every pairwise similarity between maps, and any smooth target-to-behaviour mapping turns similar targets into
similar outputs, so the brain-behaviour correspondence can survive rotation even when behaviour depends entirely on
anatomy (this happens in the synthetic check). It therefore cannot separate the two explanations. Which behaviour a
given map produces can: if only rotation-invariant properties of a target mattered (smoothness, value distribution,
how hard it is to fit), a rotated map would produce the same effects as the original; if anatomy matters, the
effects that replicate across independent training of the real map should be lost.

PRIMARY, per questionnaire (temperature 0.7, valid ratings only, maps with >= --min-valid valid ratings in each run):
  Spearman correlation across maps between each map's mean item score with real and with rotated adapters
  (permutation P, rotated scores shuffled across maps), next to the same correlation between two independently
  trained instances of the real maps (the ceiling; --real-run2). Also with answer rate partialled out of both,
  because non-response varies between adapters. The ceiling minus the rotated correlation gets a bootstrap interval
  over maps.

SECONDARY:
  - The brain-behaviour correspondence (Mantel, as in Fig. 4: paper inclusion rule, 1 - cosine against
    1 - Pearson r of item profiles, 10,000 label permutations) for real and rotated adapters on the maps eligible
    in both runs, with the same brain matrix, and their difference tested by swapping each map's real and rotated
    profiles at random (paired permutation).
  - Item-profile similarity between each map's real and rotated adapters, against rotated profiles shuffled
    across maps.
  - Fit: final training rho (mean of the last 50 steps), real against rotated (Wilcoxon, paired).
  - Eligibility counts.

    python analyse_spin.py --real-run $PVC/runs/cogat_llama --real-run2 $PVC/runs/<instance-2 run> \\
        --spin-run $PVC/runs/cogat_spin --patterns spin_out/patterns.npz --spin-index spin_out/spin_index.npy \\
        --real-adapters $PVC/Lora_psychLLM_cogat --spin-adapters $PVC/Lora_psychLLM_cogat_spin \\
        --out $PVC/runs/spin_results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from spin_common import apply_spin, cosine_matrix

INSTR = {"phq8": 8, "gad7": 7, "eq10": 10}


def norm_map(raw):
    s = str(raw).replace("\\", "/").rstrip("/").split("/")[-1].split("__")[-1]
    return s[len("adapter_v2_"):] if s.startswith("adapter_v2_") else s


def load_rows(run: Path, inst: str) -> pd.DataFrame:
    """All replies at T = 0.7 (deduplicated) with a 'valid' column, as paper_figures.load_295 defines validity."""
    if inst == "eq10":
        d = pd.read_csv(run / "eq_quick_check/eq_long_for_rsa.csv", keep_default_na=False, na_values=[""])
        d = d[np.isclose(d.temperature, 0.7)].drop_duplicates(["map", "rep", "item"])
        valid = d["flag"].astype(object).fillna("").astype(str) == ""
    else:
        d = pd.read_csv(run / "quick_number_check/per_response.csv", keep_default_na=False, na_values=[""],
                        low_memory=False)
        d = d[(d.instrument == inst) & np.isclose(d.temperature, 0.7)].drop_duplicates(["map", "rep", "item"])
        valid = d["kind"].astype(object).astype(str) == "score"
    d = d.assign(m=d["map"].map(norm_map), score=pd.to_numeric(d["score"], errors="coerce"))
    d["valid"] = valid.values & d["score"].notna().values
    return d[["m", "rep", "item", "score", "valid"]]


def effects(run: Path, inst: str) -> pd.DataFrame:
    d = load_rows(run, inst)
    g = d.groupby("m")
    return pd.DataFrame({"mean": d[d.valid].groupby("m").score.mean(), "n_valid": g.valid.sum(),
                         "answer_rate": g.valid.mean()})


def profiles(run: Path, inst: str, names):
    d = load_rows(run, inst); d = d[d.valid]
    P = d.groupby(["m", "item"]).score.mean().unstack().reindex(columns=range(1, INSTR[inst] + 1))
    valid = [m for m in names if m in P.index and P.loc[m].notna().all() and P.loc[m].std(ddof=0) > 0]
    return P, valid


def partial_spearman(x, y, covs):
    rk = lambda v: stats.rankdata(v)
    Z = np.column_stack([np.ones(len(x))] + [rk(c) for c in covs])
    res = lambda v: rk(v) - Z @ np.linalg.lstsq(Z, rk(v), rcond=None)[0]
    return float(np.corrcoef(res(x), res(y))[0, 1])


def behav_ranks(X):
    Z = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
    D = 1 - (Z @ Z.T) / X.shape[1]
    r = stats.rankdata(D[np.triu_indices(len(X), 1)]); r = r - r.mean()
    return r / np.linalg.norm(r)


def brain_rank_setup(C):
    iu = np.triu_indices(len(C), 1)
    raw = stats.rankdata(1 - C[iu]); R = np.zeros_like(C); R[iu] = raw; R = R + R.T
    rb = raw - raw.mean()
    return rb / np.linalg.norm(rb), R


def mantel(rb, Rb, X, n_perm, rng):
    ry = behav_ranks(X); r = float(rb @ ry); iu = np.triu_indices(len(X), 1); null = np.empty(n_perm)
    for k in range(n_perm):
        p = rng.permutation(len(X)); v = Rb[np.ix_(p, p)][iu]; v = v - v.mean()
        null[k] = v @ ry / np.linalg.norm(v)
    return r, (np.sum(np.abs(null) >= abs(r)) + 1) / (n_perm + 1)


def final_rho(root: Path, m: str):
    f = root / f"adapter_v2_{m}" / f"{m}_training_log.json"
    if not f.exists():
        return np.nan, np.nan
    r = np.asarray(json.load(open(f))["rho"], float)
    return r[0], r[-50:].mean()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--real-run", required=True)
    p.add_argument("--real-run2", default=None, help="second independently trained instance of the real maps")
    p.add_argument("--spin-run", required=True)
    p.add_argument("--patterns", required=True, help="spin_out/patterns.npz from spin_rotation.py")
    p.add_argument("--spin-index", required=True)
    p.add_argument("--real-adapters", required=True)
    p.add_argument("--spin-adapters", required=True)
    p.add_argument("--composite", default="combined_domains_map", help="excluded, as in Fig. 4")
    p.add_argument("--min-valid", type=int, default=20, help="valid ratings per map and run for the primary test")
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    z = np.load(a.patterns, allow_pickle=True)
    names_all = [str(n) for n in z["names"]]; Pb = z["P"]; idx = np.load(a.spin_index)
    Sb = np.vstack([apply_spin(row, np.ones_like(row, bool), idx, False)[0] for row in Pb])
    C_real, C_spin = cosine_matrix(Pb), cosine_matrix(Sb)
    pos = {n: i for i, n in enumerate(names_all)}
    names = [n for n in names_all if n != a.composite]

    # ---------------- PRIMARY: does each map keep its own effect after rotation?
    prim = []
    print("PRIMARY  map effects, real against rotated (and real against real, the ceiling)")
    for inst in INSTR:
        er, es = effects(Path(a.real_run), inst), effects(Path(a.spin_run), inst)
        e2 = effects(Path(a.real_run2), inst) if a.real_run2 else None
        ok = [m for m in names if m in er.index and m in es.index
              and er.n_valid.get(m, 0) >= a.min_valid and es.n_valid.get(m, 0) >= a.min_valid
              and (e2 is None or (m in e2.index and e2.n_valid.get(m, 0) >= a.min_valid))]
        x, y = er.loc[ok, "mean"].values, es.loc[ok, "mean"].values
        r_spin = stats.spearmanr(x, y)[0]
        null = np.array([stats.spearmanr(x, rng.permutation(y))[0] for _ in range(a.n_perm)])
        p_spin = (np.sum(np.abs(null) >= abs(r_spin)) + 1) / (a.n_perm + 1)
        r_spin_p = partial_spearman(x, y, [er.loc[ok, "answer_rate"].values, es.loc[ok, "answer_rate"].values])
        row = dict(instrument=inst, n_maps=len(ok), rho_real_vs_rotated=r_spin, p_rotated=p_spin,
                   rho_real_vs_rotated_partial=r_spin_p)
        msg = (f"  {inst}: {len(ok)} maps  real vs rotated rho = {r_spin:+.3f} (P = {p_spin:.4f}; "
               f"answer rate partialled {r_spin_p:+.3f})")
        if e2 is not None:
            w = e2.loc[ok, "mean"].values
            r_rep = stats.spearmanr(x, w)[0]
            r_rep_p = partial_spearman(x, w, [er.loc[ok, "answer_rate"].values, e2.loc[ok, "answer_rate"].values])
            boot = []
            for _ in range(a.n_boot):
                b = rng.integers(len(ok), size=len(ok))
                boot.append(stats.spearmanr(x[b], w[b])[0] - stats.spearmanr(x[b], y[b])[0])
            lo, hi = np.percentile(boot, [2.5, 97.5])
            row.update(rho_real_vs_real=r_rep, rho_real_vs_real_partial=r_rep_p,
                       ceiling_minus_rotated=r_rep - r_spin, ci_lo=lo, ci_hi=hi)
            msg += (f"  | real vs real rho = {r_rep:+.3f} (partialled {r_rep_p:+.3f}); "
                    f"difference {r_rep - r_spin:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        prim.append(row); print(msg, flush=True)
    pd.DataFrame(prim).to_csv(out / "spin_primary_effects.csv", index=False)

    # ---------------- SECONDARY: correspondence across maps, profile similarity, fit
    print("SECONDARY  brain-behaviour correspondence (Fig. 4 rule), real and rotated, maps eligible in both")
    rows, store = [], {}
    for inst in list(INSTR) + ["joint"]:
        if inst == "joint":
            common = sorted(set.intersection(*[set(store[i]["common"]) for i in INSTR]))
            Xr = np.hstack([store[i]["Pr"].loc[common].values for i in INSTR])
            Xs = np.hstack([store[i]["Ps"].loc[common].values for i in INSTR])
            n_real = len(set.intersection(*[set(store[i]["vr"]) for i in INSTR]))
            n_spin = len(set.intersection(*[set(store[i]["vs"]) for i in INSTR]))
        else:
            Pr, vr = profiles(Path(a.real_run), inst, names)
            Ps, vs = profiles(Path(a.spin_run), inst, names)
            common = sorted(set(vr) & set(vs))
            store[inst] = dict(Pr=Pr, Ps=Ps, vr=vr, vs=vs, common=common)
            Xr, Xs = Pr.loc[common].values, Ps.loc[common].values
            n_real, n_spin = len(vr), len(vs)
        if len(common) < 5:
            print(f"  {inst}: only {len(common)} maps eligible in both runs; skipped"); continue
        ii = [pos[m] for m in common]
        rb, Rb = brain_rank_setup(C_real[np.ix_(ii, ii)])
        rbs, _ = brain_rank_setup(C_spin[np.ix_(ii, ii)])
        r_real, p_real = mantel(rb, Rb, Xr, a.n_perm, rng)
        r_rot, p_rot = mantel(rb, Rb, Xs, a.n_perm, rng)
        r_rot_own = float(rbs @ behav_ranks(Xs))          # with the rotated brain matrix; point estimate
        delta = r_real - r_rot; null = np.empty(a.n_perm)
        for k in range(a.n_perm):
            sw = rng.random(len(common)) < 0.5
            null[k] = rb @ behav_ranks(np.where(sw[:, None], Xs, Xr)) - rb @ behav_ranks(np.where(sw[:, None], Xr, Xs))
        p_delta = (np.sum(np.abs(null) >= abs(delta)) + 1) / (a.n_perm + 1)
        Zr, Zs = stats.zscore(Xr, axis=1), stats.zscore(Xs, axis=1)
        par = float(np.mean(np.sum(Zr * Zs, 1) / Xr.shape[1]))
        par_null = np.array([np.mean(np.sum(Zr * Zs[rng.permutation(len(common))], 1) / Xr.shape[1])
                             for _ in range(min(a.n_perm, 2000))])
        p_par = (np.sum(par_null >= par) + 1) / (len(par_null) + 1)
        rows.append(dict(instrument=inst, n_real=n_real, n_spin=n_spin, n_both=len(common),
                         rho_real=r_real, p_real=p_real, rho_rotated=r_rot, p_rotated=p_rot,
                         rho_rotated_rotated_brain=r_rot_own, delta=delta, p_delta=p_delta,
                         profile_r_parent=par, profile_r_null=float(par_null.mean()), p_profile=p_par))
        print(f"  {inst}: eligible real/rotated/both {n_real}/{n_spin}/{len(common)}  Mantel real {r_real:+.3f} "
              f"(P = {p_real:.4f}), rotated {r_rot:+.3f} (P = {p_rot:.4f}), difference {delta:+.3f} "
              f"(paired P = {p_delta:.4f}); profile r with own real map {par:+.3f} (shuffled {par_null.mean():+.3f}, "
              f"P = {p_par:.4f})", flush=True)
    pd.DataFrame(rows).to_csv(out / "spin_mantel.csv", index=False)

    fit = pd.DataFrame([dict(map=m, **dict(zip(("real_step1", "real_end"), final_rho(Path(a.real_adapters), m))),
                             **dict(zip(("spin_step1", "spin_end"), final_rho(Path(a.spin_adapters), m))))
                        for m in names])
    fit.to_csv(out / "spin_fit.csv", index=False)
    f = fit.dropna()
    info = dict(n_perm=a.n_perm, min_valid=a.min_valid)
    iu = np.triu_indices(len(Pb), 1)
    info["brain_similarity_preserved_r"] = float(np.corrcoef(C_real[iu], C_spin[iu])[0, 1])
    if len(f):
        w = stats.wilcoxon(f.real_end, f.spin_end)
        info.update(fit_maps=len(f), fit_real_median=float(f.real_end.median()),
                    fit_rotated_median=float(f.spin_end.median()), fit_wilcoxon_p=float(w.pvalue))
        print(f"FIT  {len(f)} maps: final rho real median {f.real_end.median():.3f} "
              f"(range {f.real_end.min():.2f} to {f.real_end.max():.2f}); rotated median {f.spin_end.median():.3f} "
              f"(range {f.spin_end.min():.2f} to {f.spin_end.max():.2f}); Wilcoxon P = {w.pvalue:.2g}")
    (out / "spin_summary.json").write_text(json.dumps(info, indent=2))
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
