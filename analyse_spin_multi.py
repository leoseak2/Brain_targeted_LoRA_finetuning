#!/usr/bin/env python
"""Rotation control with several rotations, matched for achieved fit (CPU). Token-probability readout.

Same questions as analyse_spin.py, with two additions that answer the review: several independent rotations instead
of one, and comparisons in which real and rotated adapters have reached the same fit to their targets.

Inputs are the outputs of questionnaire_logprob.py score (logprob_items.csv; look-ahead readout, every item scored,
as in the paper's token-probability results) and the training logs (<map>_training_log.json, rho at every step).
Fit at a checkpoint is the mean rho over the 50 steps up to it; at the final adapter, over the last 50 steps
(analyse_spin.py's definition). An adapter's effect on a questionnaire is its mean item score minus the unadapted
model's.

PRIMARY, per questionnaire, for each rotation and averaged over rotations:
  (1) real vs rotated: Spearman correlation across maps between each map's effect with its real and with its
      rotated adapter (both final). Permutation P: rotated effects shuffled across maps, independently within
      each rotation for the average.
  (2) fit-matched: each rotated adapter is paired with the checkpoint of the real map's adapter whose fit is
      closest to the rotated adapter's final fit. Correlations: real matched vs rotated (same fit, real vs rotated
      anatomy); real final vs real matched (how much of a map's final effect is already there at that fit, within
      one training run, so an upper bound); with --real2, real final vs the second real instance at matched fit
      (the independent ceiling at the rotated adapters' fit) and real final vs real2 final (the ceiling).
  (3) caliper: real vs rotated restricted to maps whose final fits differ by at most --caliper.
SECONDARY:
  Mantel correspondence (analyse_spin.py's rule: 1 - cosine of the surface patterns against 1 - Pearson r of item
  profiles, ranks, map labels permuted) for real final, real matched, real2 and each rotation, per questionnaire
  and for the three together; the difference between real matched and rotated by a paired permutation (each map's
  two profiles swapped at random). POOLED: the same tests over all rotations at once, averaging correlations over
  rotations and applying each label permutation or swap to every rotation alike, because the map, not the
  rotation, is the exchangeable unit (exact over all 2^n swaps for the paired difference).

    python analyse_spin_multi.py --patterns spin9/rotations/patterns.npz \\
        --real-scores runs/logprob/main/logprob_items.csv --real-adapters /mnt/g/Lora_psychLLM \\
        --rotated-scores runs/logprob/spin9_rot_0/logprob_items.csv --rotated-adapters spin9/rot_0 --out spin9_results

Several rotations: give --rotated-scores and --rotated-adapters once per rotation, in the same order. Several score
files for one adapter set (finals and checkpoints scored separately): join them with commas.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

INSTR = {"phq8": 8, "gad7": 7, "eq10": 10}


def norm_map(raw):
    s = str(raw).replace("\\", "/").rstrip("/").split("/")[-1].split("__")[-1]
    return s[len("adapter_v2_"):] if s.startswith("adapter_v2_") else s


def load_scores(spec, readout):
    """Item scores: {(map, step): {instrument: vector}} and the base vectors. step is an int or 'final'."""
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in spec.split(",")], ignore_index=True)
    d = d[d.readout == readout]
    d = d.assign(m=d["map"].map(norm_map),
                 st=[("final" if pd.isna(s) else int(s)) for s in d["step"]])
    d = d.drop_duplicates(["m", "st", "instrument", "item"], keep="last")
    out = {}
    for (m, st, inst), g in d.groupby(["m", "st", "instrument"]):
        if inst not in INSTR:
            continue
        v = g.set_index("item")["score"].reindex(range(1, INSTR[inst] + 1)).to_numpy(float)
        out.setdefault((m, st), {})[inst] = v
    base = out.pop(("base", "final"), None)
    if base is None:
        raise SystemExit(f"no unadapted (base) condition in {spec}")
    return out, base


def fit_table(root, names):
    """{map: {step: fit}} from <root>/adapter_v2_<m>/<m>_training_log.json."""
    out = {}
    for m in names:
        f = Path(root) / f"adapter_v2_{m}" / f"{m}_training_log.json"
        if not f.exists():
            f = Path(root) / f"{m}_training_log.json"          # flat copy of the logs
        if not f.exists():
            continue
        L = json.load(open(f))
        rho, steps = np.asarray(L["rho"], float), list(L["global_step"])
        fits = {"final": float(rho[-50:].mean())}
        for c in range(100, steps[-1] + 1, 100):
            if c <= len(rho):
                fits[c] = float(rho[max(0, c - 50):c].mean())
        out[m] = fits
    return out


def effect(vecs, base):
    return {i: float(np.nanmean(vecs[i]) - np.nanmean(base[i])) for i in INSTR if i in vecs}


def spearman_perm(x, y, n_perm, rng):
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    r = float(np.corrcoef(rx, ry)[0, 1])
    null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n_perm)])
    return r, float((np.sum(np.abs(null) >= abs(r)) + 1) / (n_perm + 1))


def mean_rho_perm(pairs, n_perm, rng, shared=False):
    """Mean Spearman over rotations. Null: y shuffled across maps, with one permutation shared by all rotations when
    they hold the same maps (the map is the exchangeable unit), otherwise independently within each rotation."""
    R = [(stats.rankdata(x), stats.rankdata(y)) for x, y in pairs]
    obs = float(np.mean([np.corrcoef(a, b)[0, 1] for a, b in R]))
    null = np.empty(n_perm)
    for k in range(n_perm):
        if shared:
            p = rng.permutation(len(R[0][1]))
            null[k] = np.mean([np.corrcoef(a, b[p])[0, 1] for a, b in R])
        else:
            null[k] = np.mean([np.corrcoef(a, rng.permutation(b))[0, 1] for a, b in R])
    return obs, float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1))


def pooled_mantel(items, n_perm, rng):
    """Mantel tests pooled over rotations that hold the same maps. Each item: dict(rb, Rb, Xm, Xs, Xr).
    Mean correlation over rotations, with one label permutation shared by all rotations; paired difference
    (matched minus rotated), with one swap per map shared by all rotations, exact over all 2^n swaps."""
    rb, Rb = items[0]["rb"], items[0]["Rb"]
    n = Rb.shape[0]; iu = np.triu_indices(n, 1)
    ry = {k: [behav_ranks(it[k]) for it in items] for k in ("Xm", "Xs")}
    obs = {k: float(np.mean([rb @ r for r in ry[k]])) for k in ry}
    out = dict(n_rotations=len(items), n_maps=n, mantel_real_final=float(rb @ behav_ranks(items[0]["Xr"])),
               mantel_real_matched=obs["Xm"], mantel_rotated=obs["Xs"])
    null = {k: np.empty(n_perm) for k in ry}
    for j in range(n_perm):
        p = rng.permutation(n); v = Rb[np.ix_(p, p)][iu]; v = v - v.mean(); v = v / np.linalg.norm(v)
        for k in ry:
            null[k][j] = np.mean([v @ r for r in ry[k]])
    out["p_real_matched"] = float((np.sum(np.abs(null["Xm"]) >= abs(obs["Xm"])) + 1) / (n_perm + 1))
    out["p_rotated"] = float((np.sum(np.abs(null["Xs"]) >= abs(obs["Xs"])) + 1) / (n_perm + 1))
    d_obs = obs["Xm"] - obs["Xs"]
    def delta(sw):
        return np.mean([rb @ behav_ranks(np.where(sw[:, None], it["Xs"], it["Xm"]))
                        - rb @ behav_ranks(np.where(sw[:, None], it["Xm"], it["Xs"])) for it in items])
    if n <= 14:
        import itertools
        nd = np.array([delta(np.array(b, bool)) for b in itertools.product([0, 1], repeat=n)])
        p_d = float(np.mean(np.abs(nd) >= abs(d_obs) - 1e-12)); how = f"exact, {len(nd)} swap patterns"
    else:
        nd = np.array([delta(rng.random(n) < 0.5) for _ in range(n_perm)])
        p_d = float((np.sum(np.abs(nd) >= abs(d_obs)) + 1) / (n_perm + 1)); how = f"{n_perm} random swap patterns"
    out.update(delta_matched_minus_rotated=d_obs, p_delta=p_d, p_delta_method=how)
    return out


def behav_ranks(X):
    Z = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
    D = 1 - (Z @ Z.T) / X.shape[1]
    r = stats.rankdata(D[np.triu_indices(len(X), 1)]); r = r - r.mean()
    return r / np.linalg.norm(r)


def brain_setup(P):
    U = P / np.linalg.norm(P, axis=1, keepdims=True); C = U @ U.T
    iu = np.triu_indices(len(C), 1)
    raw = stats.rankdata(1 - C[iu]); R = np.zeros_like(C); R[iu] = raw; R = R + R.T
    rb = raw - raw.mean()
    return rb / np.linalg.norm(rb), R


def mantel(rb, Rb, X, n_perm, rng):
    ry = behav_ranks(X); r = float(rb @ ry); iu = np.triu_indices(len(X), 1); null = np.empty(n_perm)
    for k in range(n_perm):
        p = rng.permutation(len(X)); v = Rb[np.ix_(p, p)][iu]; v = v - v.mean()
        null[k] = v @ ry / np.linalg.norm(v)
    return r, float((np.sum(np.abs(null) >= abs(r)) + 1) / (n_perm + 1))


def paired_delta(rb, Xa, Xb, n_perm, rng):
    d = float(rb @ behav_ranks(Xa) - rb @ behav_ranks(Xb)); null = np.empty(n_perm)
    for k in range(n_perm):
        sw = rng.random(len(Xa)) < 0.5
        null[k] = rb @ behav_ranks(np.where(sw[:, None], Xb, Xa)) - rb @ behav_ranks(np.where(sw[:, None], Xa, Xb))
    return d, float((np.sum(np.abs(null) >= abs(d)) + 1) / (n_perm + 1))


def matched_step(fits, target, available):
    cand = [s for s in fits if s in available]
    s = min(cand, key=lambda c: (abs(fits[c] - target), c == "final"))
    return s, fits[s]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--patterns", required=True, help="patterns.npz from spin_multi.py or spin_rotation.py")
    p.add_argument("--real-scores", required=True)
    p.add_argument("--real-adapters", required=True)
    p.add_argument("--real2-scores", default=None)
    p.add_argument("--real2-adapters", default=None)
    p.add_argument("--rotated-scores", nargs="+", required=True)
    p.add_argument("--rotated-adapters", nargs="+", required=True)
    p.add_argument("--rotation-labels", nargs="+", default=None)
    p.add_argument("--exclude", nargs="*", default=[], help="maps to leave out, e.g. combined_domains_map")
    p.add_argument("--readout", default="lookahead")
    p.add_argument("--caliper", type=float, default=0.05)
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if len(a.rotated_scores) != len(a.rotated_adapters):
        raise SystemExit("give one --rotated-adapters per --rotated-scores")
    labels = a.rotation_labels or [f"rot_{k}" for k in range(len(a.rotated_scores))]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    z = np.load(a.patterns, allow_pickle=True)
    names_all = [str(n) for n in z["names"]]; Pall = z["P"]; pos = {n: i for i, n in enumerate(names_all)}
    names = [n for n in names_all if n not in set(a.exclude)]

    real, base_r = load_scores(a.real_scores, a.readout)
    fit_r = fit_table(a.real_adapters, names)
    real2 = base_2 = fit_2 = None
    if a.real2_scores:
        real2, base_2 = load_scores(a.real2_scores, a.readout)
        fit_2 = fit_table(a.real2_adapters, names)
    rots = []
    for sc, ad, lab in zip(a.rotated_scores, a.rotated_adapters, labels):
        s, b = load_scores(sc, a.readout)
        rots.append(dict(label=lab, scores=s, base=b, fit=fit_table(ad, names)))

    # the unadapted model must be identical across score files (same prompts, pinned date)
    drift = {lab: max(float(np.nanmax(np.abs(b[i] - base_r[i]))) for i in INSTR)
             for lab, b in [("real2", base_2)] + [(r["label"], r["base"]) for r in rots] if b is not None}
    print(f"[base] max |item score - real run's base| per file: {drift}")

    # ---------------- long table of every condition used
    long = []
    def add(source, rot, m, st, vecs, base, fits):
        e = effect(vecs, base)
        long.append(dict(source=source, rotation=rot, map=m, step=st, fit=fits.get(m, {}).get(st, np.nan), **e))
    for (m, st), v in real.items():
        if m in names: add("real", "", m, st, v, base_r, fit_r)
    if real2:
        for (m, st), v in real2.items():
            if m in names: add("real2", "", m, st, v, base_2, fit_2)
    for r in rots:
        for (m, st), v in r["scores"].items():
            if m in names: add("rotated", r["label"], m, st, v, r["base"], r["fit"])
    L = pd.DataFrame(long)
    L.to_csv(out / "effects_long.csv", index=False)

    def E(src, m, st, inst):
        vecs = src.get((m, st)); return None if vecs is None or inst not in vecs else vecs[inst]

    # ---------------- fit matching
    fitrows, match = [], {}
    for r in rots:
        for m in names:
            if (m, "final") not in r["scores"] or m not in r["fit"] or m not in fit_r or (m, "final") not in real:
                continue
            f_rot = r["fit"][m]["final"]
            avail = {st for (mm, st) in real if mm == m}
            s1, f1 = matched_step(fit_r[m], f_rot, avail)
            row = dict(rotation=r["label"], map=m, fit_real_final=fit_r[m]["final"], fit_rotated_final=f_rot,
                       real_matched_step=s1, fit_real_matched=f1, mismatch_real=f1 - f_rot)
            s2 = None
            if real2 and m in fit_2:
                avail2 = {st for (mm, st) in real2 if mm == m}
                if avail2:
                    s2, f2 = matched_step(fit_2[m], f_rot, avail2)
                    row.update(fit_real2_final=fit_2[m]["final"], real2_matched_step=s2, fit_real2_matched=f2,
                               mismatch_real2=f2 - f_rot)
            match[(r["label"], m)] = (s1, s2)
            fitrows.append(row)
    F = pd.DataFrame(fitrows); F.to_csv(out / "fit_matching.csv", index=False)
    if len(F):
        print("FIT  final rho, median over maps: real {:.3f}, rotated {:.3f}; matched real checkpoints: median fit "
              "{:.3f}, median |mismatch| {:.3f}; steps used {}".format(
                  F.fit_real_final.median(), F.fit_rotated_final.median(), F.fit_real_matched.median(),
                  F.mismatch_real.abs().median(), sorted(F.real_matched_step.astype(str).value_counts().to_dict().items())))
        g = F.groupby("map").agg(real=("fit_real_final", "first"), rot=("fit_rotated_final", "mean"))
        if len(g) >= 5:
            w = stats.wilcoxon(g["real"], g["rot"])
            print(f"     real vs rotated final fit (rotated: mean over rotations), {len(g)} maps, Wilcoxon P = {w.pvalue:.3g}")

    # ---------------- primary
    prim = []
    print("PRIMARY  correlation across maps of each map's effect (Spearman); token probabilities")
    for inst in INSTR:
        per = {"real_vs_rotated": [], "matched_vs_rotated": [], "real_vs_real_matched": [],
               "real_vs_real2_matched": [], "real_vs_rotated_caliper": []}
        oks = []
        for r in rots:
            ok = [m for m in names if (r["label"], m) in match and E(real, m, "final", inst) is not None
                  and E(r["scores"], m, "final", inst) is not None]
            if len(ok) < 4:
                continue
            oks.append(tuple(ok))
            x = np.array([effect(real[(m, "final")], base_r)[inst] for m in ok])
            y = np.array([effect(r["scores"][(m, "final")], r["base"])[inst] for m in ok])
            xm = np.array([effect(real[(m, match[(r["label"], m)][0])], base_r)[inst] for m in ok])
            per["real_vs_rotated"].append((x, y))
            per["matched_vs_rotated"].append((xm, y))
            per["real_vs_real_matched"].append((x, xm))
            if real2:
                ok2 = [i for i, m in enumerate(ok) if match[(r["label"], m)][1] is not None]
                if len(ok2) >= 4:
                    x2 = np.array([effect(real2[(ok[i], match[(r["label"], ok[i])][1])], base_2)[inst] for i in ok2])
                    per["real_vs_real2_matched"].append((x[ok2], x2))
            fr = F.set_index(["rotation", "map"])
            cal = [i for i, m in enumerate(ok)
                   if abs(fr.loc[(r["label"], m), "fit_real_final"] - fr.loc[(r["label"], m), "fit_rotated_final"]) <= a.caliper]
            if len(cal) >= 5:
                per["real_vs_rotated_caliper"].append((x[cal], y[cal]))
            for kind in ("real_vs_rotated", "matched_vs_rotated", "real_vs_real_matched"):
                rr, pp = spearman_perm(*per[kind][-1], a.n_perm, rng)
                prim.append(dict(instrument=inst, rotation=r["label"], comparison=kind, n_maps=len(ok), rho=rr, p=pp))
        shared = len(set(oks)) == 1
        for kind, pairs in per.items():
            if pairs:
                rr, pp = mean_rho_perm(pairs, a.n_perm, rng, shared=shared and kind != "real_vs_rotated_caliper"
                                       and len({len(x) for x, _ in pairs}) == 1)
                prim.append(dict(instrument=inst, rotation="mean", comparison=kind,
                                 n_maps=int(np.mean([len(x) for x, _ in pairs])), rho=rr, p=pp, n_rotations=len(pairs)))
        if real2:
            ok = [m for m in names if E(real, m, "final", inst) is not None and E(real2, m, "final", inst) is not None]
            x = np.array([effect(real[(m, "final")], base_r)[inst] for m in ok])
            w = np.array([effect(real2[(m, "final")], base_2)[inst] for m in ok])
            rr, pp = spearman_perm(x, w, a.n_perm, rng)
            prim.append(dict(instrument=inst, rotation="", comparison="real_vs_real2_final", n_maps=len(ok), rho=rr, p=pp))
        Pm = pd.DataFrame([q for q in prim if q["instrument"] == inst and q["rotation"] in ("mean", "")])
        print(f"  {inst}: " + "; ".join(f"{q.comparison} {q.rho:+.3f} (P = {q.p:.3g})" for q in Pm.itertuples()))
    pd.DataFrame(prim).to_csv(out / "primary_effects.csv", index=False)

    # ---------------- Mantel
    rows, pool = [], {}
    print("SECONDARY  Mantel correspondence (brain similarity vs similarity of item profiles)")
    for inst in list(INSTR) + ["joint"]:
        insts = list(INSTR) if inst == "joint" else [inst]
        def prof(src, m, st):
            vs = [E(src, m, st, i) for i in insts]
            return None if any(v is None for v in vs) else np.concatenate(vs)
        for r in rots:
            ok = []
            for m in names:
                if (r["label"], m) not in match:
                    continue
                trip = [prof(real, m, "final"), prof(real, m, match[(r["label"], m)][0]), prof(r["scores"], m, "final")]
                if all(t is not None and np.nanstd(t) > 0 and not np.isnan(t).any() for t in trip):
                    ok.append((m, trip))
            if len(ok) < 5:
                continue
            ii = [pos[m] for m, _ in ok]
            rb, Rb = brain_setup(Pall[ii])
            Xr, Xm, Xs = (np.vstack([t[j] for _, t in ok]) for j in range(3))
            pool.setdefault(inst, []).append(dict(maps=tuple(m for m, _ in ok), rb=rb, Rb=Rb, Xm=Xm, Xs=Xs, Xr=Xr))
            res = dict(instrument=inst, rotation=r["label"], n_maps=len(ok))
            for key, X in (("real_final", Xr), ("real_matched", Xm), ("rotated", Xs)):
                res[f"mantel_{key}"], res[f"p_{key}"] = mantel(rb, Rb, X, a.n_perm, rng)
            res["delta_matched_minus_rotated"], res["p_delta"] = paired_delta(rb, Xm, Xs, a.n_perm, rng)
            rows.append(res)
            print(f"  {inst} {r['label']}: {len(ok)} maps  real {res['mantel_real_final']:+.3f} (P = {res['p_real_final']:.3g}), "
                  f"real at matched fit {res['mantel_real_matched']:+.3f} (P = {res['p_real_matched']:.3g}), rotated "
                  f"{res['mantel_rotated']:+.3f} (P = {res['p_rotated']:.3g}); matched - rotated "
                  f"{res['delta_matched_minus_rotated']:+.3f} (paired P = {res['p_delta']:.3g})", flush=True)
    M = pd.DataFrame(rows); M.to_csv(out / "mantel.csv", index=False)
    if len(M):
        print("  mean over rotations:\n" + M.groupby("instrument")[[c for c in M if c.startswith("mantel_") or c.startswith("delta")]]
              .mean().round(3).to_string())
    pooled = []
    print("POOLED  Mantel over all rotations (map labels permuted, and each map's two profiles swapped, the same way "
          "in every rotation)")
    for inst, items in pool.items():
        if len(items) < 2:
            continue
        if len({it["maps"] for it in items}) > 1:
            print(f"  {inst}: rotations hold different maps; not pooled"); continue
        res = dict(instrument=inst, **pooled_mantel(items, a.n_perm, rng))
        pooled.append(res)
        print(f"  {inst}: {res['n_rotations']} rotations, {res['n_maps']} maps  real at matched fit "
              f"{res['mantel_real_matched']:+.3f} (P = {res['p_real_matched']:.3g}), rotated {res['mantel_rotated']:+.3f} "
              f"(P = {res['p_rotated']:.3g}); matched - rotated {res['delta_matched_minus_rotated']:+.3f} "
              f"(paired P = {res['p_delta']:.3g}, {res['p_delta_method']})", flush=True)
    pd.DataFrame(pooled).to_csv(out / "mantel_pooled.csv", index=False)
    (out / "settings.json").write_text(json.dumps(dict(vars(a), base_max_abs_diff=drift, n_maps_named=len(names)), indent=2))
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
