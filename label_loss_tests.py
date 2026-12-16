#!/usr/bin/env python
"""Training-loss control for the 295-map collection (sampled scores, temperature 0.7).

Unit of analysis: the map (adapter). Each questionnaire uses the Fig. 4 map set (a valid score on
every item and a varying profile: 156 PHQ-8, 170 GAD-7, 201 EQ-10, 140 for all three), imported
from analyse_spin.py; composite and scrambled adapters are excluded. Effect size per map and
questionnaire: Cohen's d against the unadapted model on administration means of valid item scores
(pooled SD). Raw differences in points per item are also written.

Final loss is the loss at the last training step (the state in which the adapter was saved);
lower is a better fit.
  Test 2a  Spearman of final loss with d and |d| across maps (Holm over the three questionnaires).
  Test 2c  The Fig. 4 Mantel tests partialling out the loss difference between maps, |L_i - L_j|
           (the unpartialled rho must equal Fig. 4).
  Test 2d  The PHQ-8-GAD-7 correlation across maps with final loss partialled out.
Partial Spearman: ranks residualised on the ranks of the covariates; P by permuting the residuals
of one variable across maps; 10,000 permutations, two-sided.

With --embeddings (files written by 'rsa_label_control.py embed'), the script first runs Test 1:
the Spearman correlation across maps between a label's similarity to "depression", "anxiety" or
"empathy" and the map's effect on each questionnaire, also with loss partialled out (Test 2b).
Test 1 is not reported in the paper. It was included in the reported run and draws on the same
random-number generator as the tests above.

    python label_loss_tests.py --run runs/cogat_llama --train-logs Lora_psychLLM_cogat \\
        --brain-cos runs/cogat_llama/rsa_phqgad_t0.7/brain_cosine_similarity.csv \\
        --embeddings runs/rsa_label_control/label_embeddings_Llama-3.2-3B_cogat.npz \\
        --out runs/label_loss_tests
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analyse_spin import INSTR, behav_ranks, brain_rank_setup, effects, load_rows, profiles
from rsa_label_control import behaviour_rdm, mantel_partial, mantel_plain

REFS = {"depression": "phq8", "anxiety": "gad7", "empathy": "eq10"}
EXCLUDE = {"combined_domains_map", "scrambled_combined_domains_map", "base"}


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty(len(p)); m = 0.0
    for k, i in enumerate(o):
        m = max(m, (len(p) - k) * p[i]); adj[i] = min(m, 1.0)
    return adj


def rk(v):
    return stats.rankdata(v)


def resid_on(y, covs):
    Z = np.column_stack([np.ones(len(y))] + list(covs))
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


def perm_corr(x, y, n_perm, rng):
    """Pearson of x, y (already ranked or residualised); two-sided permutation P of y across maps."""
    x = (x - x.mean()) / np.linalg.norm(x - x.mean())
    y = (y - y.mean()) / np.linalg.norm(y - y.mean())
    r = float(x @ y)
    null = np.array([x @ y[rng.permutation(len(y))] for _ in range(n_perm)])
    return r, (np.sum(np.abs(null) >= abs(r)) + 1) / (n_perm + 1)


def spearman_p(x, y, n_perm, rng, covs=()):
    """Spearman of x, y, optionally partialling the ranks of covs out of both."""
    rx, ry = rk(x), rk(y)
    if len(covs):
        C = [rk(c) for c in covs]
        rx, ry = resid_on(rx, C), resid_on(ry, C)
    return perm_corr(rx, ry, n_perm, rng)


def map_table(run, min_valid):
    """One row per map and instrument: mean score, d and raw difference against the base model."""
    out = []
    for inst in INSTR:
        d = load_rows(Path(run), inst)
        adm = d[d.valid].groupby(["m", "rep"]).score.mean().reset_index()
        comp = d.groupby(["m", "rep"]).valid.all().reset_index()
        comp = comp[comp.valid].merge(adm, on=["m", "rep"])
        rates = d.groupby("m").valid.agg(["sum", "mean"])
        def effect(a, b):
            if len(a) < 2 or len(b) < 2:
                return np.nan
            s2 = ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)
            return (a.mean() - b.mean()) / np.sqrt(s2) if s2 > 0 else np.nan
        base = adm[adm.m == "base"].score.values
        base_c = comp[comp.m == "base"].score.values
        for m, g in adm.groupby("m"):
            if m in EXCLUDE:
                continue
            gc = comp[comp.m == m].score.values
            out.append(dict(map=m, instrument=inst, n_valid=int(rates.loc[m, "sum"]),
                            answer_rate=float(rates.loc[m, "mean"]), n_adm=len(g),
                            mean=g.score.mean(), diff=g.score.mean() - base.mean(),
                            d=effect(g.score.values, base), n_complete=len(gc),
                            d_complete=effect(gc, base_c) if len(gc) >= 3 else np.nan))
    t = pd.DataFrame(out)
    return t[t.n_valid >= min_valid].dropna(subset=["d"]).reset_index(drop=True)


def read_final_loss(p):
    p = Path(p)
    if p.is_file():
        return pd.read_csv(p).set_index("map")
    rows = []
    for d in sorted(p.glob("adapter_v2_*")):
        m = d.name[len("adapter_v2_"):]
        f = d / f"{m}_training_log.json"
        if f.exists():
            j = json.load(open(f))
            rows.append(dict(map=m, loss_final=float(j["loss"][-1]), rho_final=float(j["rho"][-1])))
    return pd.DataFrame(rows).set_index("map")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", required=True)
    p.add_argument("--train-logs", required=True, help="adapter root with training logs, or a CSV (map, loss_final)")
    p.add_argument("--brain-cos", required=True, help="map x map cosine CSV (the matrix behind Fig. 4)")
    p.add_argument("--embeddings", nargs="*", default=[], help="label_embeddings_*.npz")
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    C = pd.read_csv(a.brain_cos, index_col=0)
    names = [n for n in C.index if n not in EXCLUDE]
    store = {inst: profiles(Path(a.run), inst, names) for inst in INSTR}          # Fig. 4 inclusion rule
    T = map_table(a.run, 0)
    T = T[[m in set(store[i][1]) for m, i in zip(T["map"], T.instrument)]].reset_index(drop=True)
    L = read_final_loss(a.train_logs)
    T["loss"] = T["map"].map(L["loss_final"])
    missing = sorted(set(T["map"][T.loss.isna()]))
    if missing:
        print("no training log for:", missing)
    T = T.dropna(subset=["loss"]).reset_index(drop=True)
    T.to_csv(out / "map_effects.csv", index=False)
    print("maps per instrument:", T.groupby("instrument").size().to_dict())

    # ---- predictors for Test 1
    preds = {}
    for f in a.embeddings:
        e = np.load(f, allow_pickle=True)
        names = [str(n) for n in e["names"]]; E = e["E"]
        lay = E.shape[1] // 2
        V = E[:, lay] / np.linalg.norm(E[:, lay], axis=1, keepdims=True)
        tag = f"label:{Path(str(e['model'])).name}:{e['label_source']}:L{lay + 1}"
        preds[tag] = {r: pd.Series(V @ V[names.index(r)], index=names) for r in REFS}

    def frame(inst, ref, x):
        s = T[(T.instrument == inst) & (T["map"] != ref)].copy()
        s["x"] = s["map"].map(x)
        return s.dropna(subset=["x"])

    # ---- Test 1 (with Test 2b covariates)
    rows = []
    for tag, per_ref in preds.items():
        for ref, x in per_ref.items():
            for inst in INSTR:
                s = frame(inst, ref, x)
                row = dict(predictor=tag, reference=ref, instrument=inst, matched=REFS[ref] == inst, n_maps=len(s))
                row["rho"], row["p"] = spearman_p(s.x.values, s.d.values, a.n_perm, rng)
                row["rho_raw_diff"] = stats.spearmanr(s.x, s["diff"])[0]
                row["rho_given_loss"], row["p_given_loss"] = spearman_p(s.x.values, s.d.values, a.n_perm, rng, [s.loss.values])
                row["rho_given_answer"], row["p_given_answer"] = spearman_p(
                    s.x.values, s.d.values, a.n_perm, rng, [s.answer_rate.values])
                rows.append(row)
    t1 = pd.DataFrame(rows)
    t1["p_holm"] = np.nan
    for tag, g in t1[t1.matched].groupby("predictor"):
        t1.loc[g.index, "p_holm"] = holm(g.p.values)
    t1["p_holm_all9"] = np.nan
    for tag, g in t1.groupby("predictor"):
        t1.loc[g.index, "p_holm_all9"] = holm(g.p.values)
    t1.to_csv(out / "test1_label_trait.csv", index=False)
    print("\nTEST 1 (matched pairs; Spearman of similarity with Cohen's d)")
    for _, r in t1[t1.matched].iterrows():
        print(f"  {r.predictor:44s} {r.reference:10s} {r.instrument:5s} n={r.n_maps:3d}  rho={r.rho:+.3f} P={r.p:.4f} (Holm {r.p_holm:.4f})"
              f"  | given loss {r.rho_given_loss:+.3f} P={r.p_given_loss:.4f}")
    for tag, g in t1.groupby("predictor"):
        print(f"\n  all cells, {tag}\n", g.pivot(index="reference", columns="instrument", values="rho").round(3)[list(INSTR)])

    closest = []
    for tag, per_ref in preds.items():
        for ref, x in per_ref.items():
            inst = REFS[ref]
            f = frame(inst, ref, x)
            f = f.assign(pct=f.d.rank(pct=True) * 100).sort_values("x", ascending=False).head(15)
            closest.append(f[["map", "x", "d", "pct"]].assign(predictor=tag, reference=ref, instrument=inst))
    pd.concat(closest).to_csv(out / "test1_closest_labels.csv", index=False)

    # ---- Test 2a: loss against effect
    rows = []
    for inst in INSTR:
        s = T[T.instrument == inst]
        for name, y in (("d", s.d), ("abs_d", s.d.abs()), ("diff", s["diff"]), ("abs_diff", s["diff"].abs()),
                        ("answer_rate", s.answer_rate)):
            r, pv = spearman_p(s.loss.values, y.values, a.n_perm, rng)
            row = dict(instrument=inst, outcome=name, n_maps=len(s), rho_loss=r, p=pv)
            if name != "answer_rate":
                row["rho_given_answer"], row["p_given_answer"] = spearman_p(s.loss.values, y.values, a.n_perm, rng, [s.answer_rate.values])
            rows.append(row)
    t2 = pd.DataFrame(rows)
    t2["p_holm"] = np.nan
    for o, g in t2.groupby("outcome"):
        t2.loc[g.index, "p_holm"] = holm(g.p.values)
    t2.to_csv(out / "test2_loss_effect.csv", index=False)
    print("\nTEST 2a (Spearman with final loss; lower loss = better fit)\n",
          t2.round(4).to_string(index=False))
    print("\nfinal loss: median", round(T.drop_duplicates('map').loss.median(), 3), "range",
          round(T.loss.min(), 3), round(T.loss.max(), 3))

    # ---- Test 2c: Fig. 4 Mantel controlling for loss dissimilarity
    rows = []
    sets = {i: (store[i][1], store[i][0].loc[store[i][1]].values) for i in INSTR}
    for inst, (maps_i, X) in sets.items():
        maps_i = [m for m in maps_i if m in L.index]
        X = store[inst][0].loc[maps_i].values
        Cb = C.loc[maps_i, maps_i].values
        Db = 1 - Cb; np.fill_diagonal(Db, 0)
        Dh = behaviour_rdm(X)
        lv = L.loc[maps_i, "loss_final"].values
        Dl = np.abs(lv[:, None] - lv[None, :])
        rb, _ = brain_rank_setup(Cb)
        r0 = float(rb @ behav_ranks(X))
        r, pv = mantel_plain(Db, Dh, a.n_perm, rng)
        assert abs(r - r0) < 1e-9
        r_bl, p_bl = mantel_plain(Dl, Db, a.n_perm, rng)
        r_lh, p_lh = mantel_plain(Dl, Dh, a.n_perm, rng)
        rp, pp = mantel_partial(Db, Dh, Dl, a.n_perm, rng)
        rows.append(dict(instrument=inst, n_maps=len(maps_i), rho=r, p=pv, rho_loss_brain=r_bl, p_loss_brain=p_bl,
                         rho_loss_behav=r_lh, p_loss_behav=p_lh, rho_given_loss=rp, p_given_loss=pp,
                         retained=rp / r))
    t3 = pd.DataFrame(rows); t3.to_csv(out / "test2_mantel_given_loss.csv", index=False)
    print("\nTEST 2c (Fig. 4 Mantel, partialling |loss_i - loss_j|)\n", t3.round(4).to_string(index=False))

    # ---- Test 2d: comorbidity
    joint = sorted(set(sets["phq8"][0]) & set(sets["gad7"][0]) & set(sets["eq10"][0]) & set(L.index))    # Fig. 4e map set
    ph, ga = effects(Path(a.run), "phq8"), effects(Path(a.run), "gad7")
    x, y, z = ph.loc[joint, "mean"].values, ga.loc[joint, "mean"].values, L.loc[joint, "loss_final"].values
    r, pv = spearman_p(x, y, a.n_perm, rng); rp, pp = spearman_p(x, y, a.n_perm, rng, [z])
    t4 = pd.DataFrame([dict(n_maps=len(joint), rho=r, p=pv, rho_given_loss=rp, p_given_loss=pp)])
    t4.to_csv(out / "test2_comorbidity_given_loss.csv", index=False)
    print("\nTEST 2d (PHQ-8 x GAD-7 across maps)\n", t4.round(4).to_string(index=False))

    (out / "settings.json").write_text(json.dumps(vars(a), indent=2))


if __name__ == "__main__":
    main()
