#!/usr/bin/env python
"""Every number quoted in the Results for Figs 1-5, recomputed from run outputs.

Sections (printed and written to <out>/stats_*.csv)
  S1  Training fit (Fig. 1): rho at step 1 and at the end of training.
  S2  Adapter vs unadapted contrasts (Fig. 2 and text): OLS on administration
      means, Cohen's d, and a mixed model with administration as random effect
      and item as fixed effect. The scrambled control is NOT in these models.
  S3  Fig. 2a totals (complete administrations) with bootstrap intervals.
  S4  Brain-behaviour RSA (Fig. 3): Mantel tests recomputed from the saved
      behaviour profiles and brain cosine matrix with the same algorithm as
      psychllm_eval_v3/rsa_analysis.py, checked against rsa_results.csv; exact
      tests (all n! relabellings) for the small subsets; EQ-10 read from file.
  S5  Halfway checkpoints (Fig. 5): progress range, direction agreement, pooled
      effects as t tests on n_maps - 1 d.f., variance shares, stepwise RSA.
  S6  295-map replication (Fig. 4): training fit, map inclusion per instrument,
      Mantel tests on three nested map sets (the published set is reproduced
      exactly), split-half reliability ceilings, target-map ranks.
  S7  WikiText training-text control on matched map sets.
  S8  Five independently trained depression adapters (seed replicates): PHQ-8
      change per item against the unadapted model, one-sample t test with the
      adapter as unit. Recomputed from runs/seedtest_<k>/quick_number_check/
      per_response.csv under --cluster-root when present; otherwise the values
      recorded on the cluster are used and labelled as such.

Usage (workstation defaults)
    python paper_stats.py --out /mnt/g/Lora_psychLLM/figures/paper
    python paper_stats.py --lora-root <...>/Lora_psychLLM --eval-root <...>/psychllm_eval_v3 --out <dir>

Nothing in the evaluation (prompts, scoring) is changed: scores are the
first-integer ratings already stored in per_response.csv (kind == "score").
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_figures import (COMPOSITE, INST3, INSTR, SCRAMBLED, TERMS, boot_diff, corr_rdm,  # noqa: E402
                           load_295, load_scores, mantel_fast, sets_295, totals, training_log)

warnings.filterwarnings("ignore")
ANALYSED = TERMS + [COMPOSITE]           # adapters compared with the unadapted model


def hdr(s):
    print("\n" + "=" * 78 + f"\n{s}\n" + "=" * 78)


# ------------------------------------------------------------------ S1
def s1_training(root, croot, out):
    hdr("S1  Training fit to the target map (rho)")
    rows = []
    for m in TERMS + [COMPOSITE, SCRAMBLED]:
        d = training_log(m, root, croot)          # scrambled control: 295-map run, same code and corpus
        r = np.asarray(d["rho"], float)
        rows.append(dict(map=m, rho_step1=r[0], rho_end=r[-50:].mean(), n_steps=len(r)))
    t = pd.DataFrame(rows)
    t.to_csv(out / "stats_S1_training.csv", index=False)
    print(t.to_string(index=False, float_format="%.3f"))
    tm = t[t["map"].isin(TERMS)]
    print(f"\nEight term maps: step 1 median {tm.rho_step1.median():.2f} "
          f"(range {tm.rho_step1.min():.2f} to {tm.rho_step1.max():.2f}); "
          f"end (mean of last 50 steps) median {tm.rho_end.median():.2f} "
          f"(range {tm.rho_end.min():.2f} to {tm.rho_end.max():.2f})")


# ------------------------------------------------------------------ S2
def s2_contrasts(d, out):
    import statsmodels.formula.api as smf
    hdr("S2  Adapter vs unadapted (scrambled control excluded from the models)")
    d = d[d["m"].isin(["base"] + ANALYSED)]
    s0 = d[d["kind"].astype(object).astype(str) == "score"]
    print("valid ratings per condition:", s0.groupby("m").size().to_dict())
    rows = []
    for inst in ("phq8", "gad7"):
        for T in (0.7, 1.0):
            s = s0[(s0.instrument == inst) & np.isclose(s0.temperature, T)].copy()
            agg = s.groupby(["m", "rep"])["score"].mean().reset_index()
            ols = smf.ols("score ~ C(m, Treatment('base'))", agg).fit()
            s["admin"] = s["m"] + "_" + s["rep"].astype(str)
            mix = smf.mixedlm("score ~ C(m, Treatment('base')) + C(item)", s, groups=s["admin"]).fit(reml=True)
            b = agg[agg.m == "base"].score
            for mp in ANALYSED:
                k = f"C(m, Treatment('base'))[T.{mp}]"
                if k not in ols.params:
                    continue
                a = agg[agg.m == mp].score
                sd = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
                rows.append(dict(instrument=inst, temperature=T, map=mp, n_admin=len(a), n_admin_base=len(b),
                                 effect_per_item=ols.params[k], p_ols=ols.pvalues[k], cohen_d=ols.params[k] / sd,
                                 effect_mixed=mix.params[k], p_mixed=mix.pvalues[k],
                                 # set-independent check: adapter vs unadapted only, unequal variances
                                 p_welch=stats.ttest_ind(a, b, equal_var=False).pvalue))
    r = pd.DataFrame(rows)
    r.to_csv(out / "stats_S2_contrasts.csv", index=False)
    for (i, T), g in r.groupby(["instrument", "temperature"]):
        print(f"\n{i}  T = {T}")
        print(g.drop(columns=["instrument", "temperature"]).sort_values("effect_per_item", ascending=False)
              .to_string(index=False, formatters={"p_ols": "{:.2g}".format, "p_mixed": "{:.2g}".format, "p_welch": "{:.2g}".format,
                                                  "effect_per_item": "{:+.3f}".format, "effect_mixed": "{:+.3f}".format,
                                                  "cohen_d": "{:.2f}".format}))
    key = r[((r["map"] == "depression") | (r["map"] == "anxiety"))]
    print("\nTarget and cross-scale effects (per item):")
    print(key[["map", "instrument", "temperature", "effect_per_item", "cohen_d", "p_ols", "p_mixed", "p_welch"]]
          .to_string(index=False, float_format="%.3g"))
    return r


# ------------------------------------------------------------------ S3
def s3_totals(d, out, T):
    hdr(f"S3  Fig. 2a totals, complete administrations, T = {T}")
    tot = pd.concat([totals(d, i).assign(instrument=i) for i in ("phq8", "gad7")])
    tot = tot[np.isclose(tot.temperature, T)].dropna(subset=["total"])
    rows = []
    for inst in ("phq8", "gad7"):
        b = tot[(tot.instrument == inst) & (tot.m == "base")].total.to_numpy()
        for m in ("depression", "anxiety", COMPOSITE):
            a = tot[(tot.instrument == inst) & (tot.m == m)].total.to_numpy()
            dm, lo, hi = boot_diff(a, b)
            rows.append(dict(map=m, instrument=inst, n=len(a), n_base=len(b), mean=a.mean(), mean_base=b.mean(),
                             diff=dm, ci_lo=lo, ci_hi=hi, p_mannwhitney=stats.mannwhitneyu(a, b).pvalue))
    t = pd.DataFrame(rows)
    t.to_csv(out / f"stats_S3_totals_T{T:g}.csv", index=False)
    print(t.to_string(index=False, float_format="%.3g"))


# ------------------------------------------------------------------ S4
def _rank(a):
    return stats.rankdata(a)            # average ranks, as rsa_analysis._rankdata


def _spearman(x, y):
    rx, ry = _rank(x) - _rank(x).mean(), _rank(y) - _rank(y).mean()
    return float(rx @ ry / (np.linalg.norm(rx) * np.linalg.norm(ry)))


def _upper(D):
    return D[np.triu_indices_from(D, 1)]


def corr_rdm(P):
    """rsa_analysis.profile_rdm(metric='correlation'): 1 - Pearson r between item profiles."""
    C = P - P.mean(1, keepdims=True)
    sd = C.std(1, keepdims=True); sd[sd == 0] = 1e-12
    Z = C / sd
    D = 1 - np.clip(Z @ Z.T / P.shape[1], -1, 1); np.fill_diagonal(D, 0); return D


def mantel_perm(Dx, Dy, n_perm=10000, seed=0):
    """Same as rsa_analysis.mantel: two-sided, map labels permuted, (k+1)/(n+1)."""
    rng = np.random.default_rng(seed); y = _upper(Dy); r = _spearman(_upper(Dx), y)
    null = np.array([_spearman(_upper(Dx[np.ix_(p, p)]), y)
                     for p in (rng.permutation(len(Dx)) for _ in range(n_perm))])
    return r, (np.sum(np.abs(null) >= abs(r)) + 1) / (n_perm + 1)


def mantel_exact(Dx, Dy):
    """All n! relabellings (identity included); P = share with |rho| >= observed."""
    y = _upper(Dy); r = _spearman(_upper(Dx), y)
    null = np.array([_spearman(_upper(Dx[np.ix_(p, p)]), y) for p in itertools.permutations(range(len(Dx)))])
    return r, float(np.mean(np.abs(null) >= abs(r) - 1e-12)), len(null)


CANDIDATES = TERMS + [COMPOSITE]           # maps that can enter the Fig. 3 analyses
INST3_ = ("phq8", "gad7", "eq10")


def valid_long(path, eq):
    """Valid item ratings, deduplicated. PHQ-8/GAD-7: kind == 'score'. EQ-10: rows without a flag
    (eq_quick_check stores unreadable or out-of-range replies with a placeholder 0 and a flag)."""
    d = pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False)
    d["m"] = d["map"].astype(str).str.replace("\\", "/").str.rstrip("/").str.split("/").str[-1]
    if eq:
        d = d[d["flag"].astype(object).fillna("").astype(str) == ""]
    else:
        d = d[d["kind"].astype(object).astype(str) == "score"]
    d = d.assign(score=pd.to_numeric(d["score"], errors="coerce")).dropna(subset=["score"])
    return d.drop_duplicates([k for k in ("map", "instrument", "temperature", "rep", "item") if k in d.columns])


def corpus_profiles(phqgad_long, eq_long):
    """Item profiles per instrument, ratings pooled over temperatures (as in the Fig. 3 analysis)."""
    a, e = valid_long(phqgad_long, False), valid_long(eq_long, True)
    P = {"phq8": a[a.instrument == "phq8"], "gad7": a[a.instrument == "gad7"], "eq10": e}
    return {i: d.groupby(["m", "item"]).score.mean().unstack() for i, d in P.items()}


def valid_maps(P):
    """Inclusion rule used throughout: a valid rating for every item and a profile that varies."""
    return sorted(m for m in CANDIDATES if m in P.index and P.loc[m].notna().all() and P.loc[m].std(ddof=0) > 0)


def stack(Pc, inst, maps):
    if inst == "joint":                            # all 25 items of the three questionnaires, concatenated
        return pd.concat([Pc[i].loc[maps].add_prefix(f"{i}_") for i in INST3_], axis=1).values
    return Pc[inst].loc[maps].values


def bb_test(S, Pc, inst, maps, n_perm=10000):
    maps = sorted(maps)                            # alphabetical, as rsa_analysis.py
    Db = 1 - S.loc[maps, maps].values; np.fill_diagonal(Db, 0); Dh = corr_rdm(stack(Pc, inst, maps))
    r, p = mantel_perm(Db, Dh, n_perm)
    out = dict(n_maps=len(maps), rho=r, p_perm=p, maps=";".join(maps))
    if len(maps) <= 8:
        out["p_exact"] = mantel_exact(Db, Dh)[1]
    return out


def s4_rsa(root, out, n_perm=10000):
    """Fig. 3 analyses rebuilt from the item-level ratings with one inclusion rule for every instrument,
    plus the joint profile over the three questionnaires; PHQ-8 and GAD-7 are checked against the
    saved runs/2026-08-05/rsa/rsa_results.csv."""
    hdr("S4  Brain-behaviour correspondence, main map set (temperatures pooled)")
    S = pd.read_csv(root / "runs/2026-08-05/rsa/brain_cosine_similarity.csv", index_col=0)
    Pc = corpus_profiles(root / "runs/2026-07-22/quick_number_check/per_response.csv",
                         root / "runs/2026-08-05/eq_quick_check/eq_long_for_rsa.csv")
    sets = {i: valid_maps(Pc[i]) for i in INST3_}
    sets["joint"] = sorted(set.intersection(*[set(sets[i]) for i in INST3_]))
    rows = []
    for inst, maps in sets.items():
        rows.append(dict(instrument=inst, map_set="main (all maps passing the rule)", **bb_test(S, Pc, inst, maps, n_perm)))
        nl = [m for m in maps if m != "language"]
        rows.append(dict(instrument=inst, map_set="without language", **bb_test(S, Pc, inst, nl, n_perm)))
        tm = [m for m in maps if m != COMPOSITE]
        rows.append(dict(instrument=inst, map_set="term maps only", **bb_test(S, Pc, inst, tm, n_perm)))
    t = pd.DataFrame(rows)
    main = t.map_set.str.startswith("main") & t.instrument.isin(INST3_)
    t.loc[main, "p_bonf_3instr"] = np.minimum(1, 3 * t.loc[main, "p_perm"])
    t.to_csv(out / "stats_S4_rsa.csv", index=False)
    print(t.drop(columns="maps").to_string(index=False, float_format="%.4g"))
    for k, v in sets.items():
        print(f"  {k}: {v}")
    saved = pd.read_csv(root / "runs/2026-08-05/rsa/rsa_results.csv").set_index(["instrument", "subset"])
    for inst in ("phq8", "gad7"):
        r = t[(t.instrument == inst) & main].iloc[0]; sv = saved.loc[(inst, "all_maps")]
        print(f"{inst}: matches saved rsa_results.csv (all_maps): "
              f"{np.isclose(r.rho, sv.mantel_r) and np.isclose(r.p_perm, sv.mantel_p) and r.maps == sv.maps}; "
              f"saved ceiling {sv.noise_ceiling:.2f}")
    return Pc, sets


def s7_wikitext(root, wiki_run, out, Pc_synth, n_perm=10000):
    """Adapters trained on WikiText: the same inclusion rule and pooling as S4, applied to the maps that
    pass it in BOTH corpora, so the two corpora are compared on identical map sets."""
    hdr("S7  WikiText-trained adapters (runs/2026-08-26-wikitext)")
    S = pd.read_csv(root / "runs/2026-08-05/rsa/brain_cosine_similarity.csv", index_col=0)
    Pw = corpus_profiles(wiki_run / "quick_number_check/per_response.csv", wiki_run / "eq_quick_check/eq_long_for_rsa.csv")
    own = {c: {i: valid_maps(P[i]) for i in INST3_} for c, P in (("synthetic", Pc_synth), ("wikitext", Pw))}
    for c in own:
        own[c]["joint"] = sorted(set.intersection(*[set(own[c][i]) for i in INST3_]))
    rows = []
    for inst in INST3_ + ("joint",):
        shared = sorted(set(own["synthetic"][inst]) & set(own["wikitext"][inst]))
        for c, P in (("synthetic", Pc_synth), ("wikitext", Pw)):
            rows.append(dict(analysis="brain-behaviour", corpus=c, instrument=inst, **bb_test(S, P, inst, shared, n_perm)))
        A, B = corr_rdm(stack(Pc_synth, inst, shared)), corr_rdm(stack(Pw, inst, shared))
        r, p = mantel_perm(A, B, n_perm)
        rows.append(dict(analysis="cross-corpus", corpus="synthetic vs wikitext", instrument=inst, n_maps=len(shared),
                         rho=r, p_perm=p, p_exact=mantel_exact(A, B)[1], maps=";".join(shared)))
    t = pd.DataFrame(rows); t.to_csv(out / "stats_S7_wikitext.csv", index=False)
    print(t.drop(columns="maps").to_string(index=False, float_format="%.4g"))
    cons = pd.read_csv(wiki_run / "corpus_consistency/consistency_summary.csv")
    print("\nDirection agreement (corpus_consistency/consistency_summary.csv):")
    print(cons[["subset", "n_cells", "n_maps", "agreement", "ci_lo", "ci_hi", "p_perm"]].to_string(index=False, float_format="%.3g"))
    return t


# ------------------------------------------------------------------ S5
def s5_halfway(root, eval_root, out):
    hdr("S5  Halfway checkpoints (runs/halfway_2026-08-18)")
    H = root / "runs/halfway_2026-08-18"
    ck = eval_root / "halfway_selection/halfway_checkpoints.csv"
    ag = pd.read_csv(H / "stats_all/direction_agreement.csv")
    maps = sorted(ag["map"].map(lambda s: s.split("/")[-1]).unique())
    if ck.exists():
        c = pd.read_csv(ck); c = c[c["leaf"].isin(maps)]
        print(f"checkpoints for the {len(c)} analysed maps: steps {sorted(c.step.unique())}; "
              f"progress {c.progress.min():.2f}-{c.progress.max():.2f} (median {c.progress.median():.2f})")
    else:
        print(f"[skip] {ck} not found")
    dc = pd.read_csv(H / "stats_all/direction_consistency.csv")
    print("\nDirection agreement:")
    print(dc[["subset", "n_cells", "n_agree", "agreement", "chance_agreement", "p_permutation", "maps_majority",
              "p_map_sign_test"]].to_string(index=False, float_format="%.4g"))
    om = pd.read_csv(H / "stats_all/omnibus_lme.csv")
    rows = []
    for _, r in om.iterrows():
        dfree = int(r.n_maps) - 1
        for stage in ("halfway", "final"):
            est, se = r[f"{stage}_est"], r[f"{stage}_se"]; tv = est / se; q = stats.t.ppf(0.975, dfree)
            rows.append(dict(subset=r.subset, stage=stage, est=est, se=se, df=dfree, t=tv,
                             p=2 * stats.t.sf(abs(tv), dfree), ci_lo=est - q * se, ci_hi=est + q * se))
    t = pd.DataFrame(rows)
    t.to_csv(out / "stats_S5_pooled.csv", index=False)
    print("\nPooled effects (t on n_maps - 1 d.f.):")
    print(t.to_string(index=False, float_format="%.4g"))
    for sub in om.subset:
        g = t[t.subset == sub].set_index("stage")
        print(f"  {sub}: halfway / final = {g.loc['halfway', 'est'] / g.loc['final', 'est']:.0%}")
    c = om.set_index("subset").loc["combined"]
    tot = c[["var_map", "var_cell", "var_map_cell", "var_residual"]].sum()
    print(f"\nVariance shares (combined): map {c.var_map / tot:.1%}, cell {c.var_cell / tot:.1%}, "
          f"map x cell {c.var_map_cell / tot:.1%}, residual {c.var_residual / tot:.1%}")
    st = pd.read_csv(H / "rsa_stepwise/rsa_stepwise_results.csv")
    print("\nStepwise RSA (T = 0.7; 7 maps incl. combined domains):")
    print(st.to_string(index=False, float_format="%.3g"))


# ------------------------------------------------------------------ S6
def split_half_ceiling(d, maps, n_items, n_split=200, seed=0):
    """Split-half reliability of the behavioural RDM (Spearman-Brown corrected), following
    rsa_analysis.reliability_ceiling, except that in each split only maps whose two half-profiles
    are complete and non-constant are kept (the original returns NaN as soon as any half-profile
    has a missing item, which is why no ceiling was saved for PHQ-8 and GAD-7)."""
    rng = np.random.default_rng(seed)
    arr = {}
    for m, g in d[d.m.isin(maps)].groupby("m"):
        a = g.pivot_table(index="rep", columns="item", values="score").reindex(columns=range(1, n_items + 1))
        arr[m] = a.to_numpy()
    rs, kept = [], []
    for _ in range(n_split):
        H = [[], []]; ok = []
        for m in maps:
            a = arr[m]
            if len(a) < 2:
                continue
            idx = rng.permutation(len(a)); h0, h1 = a[idx[: len(a) // 2]], a[idx[len(a) // 2:]]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p0, p1 = np.nanmean(h0, 0), np.nanmean(h1, 0)
            if np.isnan(p0).any() or np.isnan(p1).any() or p0.std() == 0 or p1.std() == 0:
                continue
            H[0].append(p0); H[1].append(p1); ok.append(m)
        if len(ok) < 5:
            continue
        iu = np.triu_indices(len(ok), 1)
        rs.append(stats.spearmanr(corr_rdm(np.array(H[0]))[iu], corr_rdm(np.array(H[1]))[iu])[0]); kept.append(len(ok))
    r = float(np.mean(rs))
    return 2 * r / (1 + r), r, (int(np.min(kept)), int(np.median(kept)), int(np.max(kept))), len(rs)


def s6_scaleup(croot, out, n_perm=10000):
    hdr("S6  295-map replication (runs/cogat_llama; 10 administrations per model; T = 0.7)")
    rows = []
    for f in sorted((croot / "training_logs/cogat_295").glob("adapter_v2_*/*_training_log.json")):
        m = f.parent.name[len("adapter_v2_"):]
        r = np.asarray(json.load(open(f))["rho"], float)
        rows.append(dict(map=m, rho_step1=r[0], rho_end=r[-50:].mean()))
    tr = pd.DataFrame(rows); real = tr[~tr["map"].str.startswith("scrambled")]
    print(f"training logs: {len(real)} map adapters; rho at step 1 median {real.rho_step1.median():.2f} "
          f"({real.rho_step1.min():.2f} to {real.rho_step1.max():.2f}); end median {real.rho_end.median():.2f} "
          f"({real.rho_end.min():.2f} to {real.rho_end.max():.2f}); end > 0.2 for {np.mean(real.rho_end > 0.2):.0%}")
    saved = {i: pd.read_csv(croot / "runs/cogat_llama" / ("rsa_eq_t0.7" if i == "eq10" else "rsa_phqgad_t0.7")
                            / "rsa_results.csv").query("instrument == @i").set_index("subset") for i in INST3}
    res, store = [], {}
    for inst in INST3:
        S, P, d, sets = sets_295(croot, inst); store[inst] = (P, sets)
        n_terms = sum(1 for m in S.index if m != COMPOSITE)
        print(f"\n{INSTR[inst][0]}: {n_terms} term maps; valid reply to at least one item: {len(sets['any_reply'])}; "
              f"every item: {len(sets['complete'])}; and a varying profile: {len(sets['valid'])}")
        for sname in ("any_reply", "complete", "valid"):
            nm = sets[sname]; Db = 1 - S.loc[nm, nm].values; np.fill_diagonal(Db, 0); Dh = corr_rdm(P.loc[nm].values)
            r, p, null = mantel_fast(Db, Dh, n_perm=n_perm)
            row = dict(instrument=inst, map_set=sname, n_maps=len(nm), n_pairs=len(nm) * (len(nm) - 1) // 2,
                       nan_pairs=int(np.isnan(Dh[np.triu_indices(len(nm), 1)]).sum()), mantel_rho=r, p=p)
            if sname == "valid":
                row["ceiling"], row["split_half_r"], row["maps_per_split"], row["n_splits"] = \
                    split_half_ceiling(d, nm, INSTR[inst][1])
            res.append(row)
        sv = saved[inst].loc["targets_only"]
        print(f"  saved rsa_results.csv targets_only: rho = {sv.mantel_r:.4f}, P = {sv.mantel_p:.2g}, "
              f"{int(sv.n_maps)} maps (EQ-10 saved profiles score unreadable replies as 0)")
    # joint profile over the three questionnaires (25 items), maps passing the rule on every instrument
    for sname in ("complete", "valid"):
        nm = sorted(set.intersection(*[set(store[i][1][sname]) for i in INST3]))
        Pj = pd.concat([store[i][0].loc[nm].add_prefix(f"{i}_") for i in INST3], axis=1)
        Db = 1 - S.loc[nm, nm].values; np.fill_diagonal(Db, 0)
        r, p, _ = mantel_fast(Db, corr_rdm(Pj.values), n_perm=n_perm)
        res.append(dict(instrument="joint", map_set=sname, n_maps=len(nm), n_pairs=len(nm) * (len(nm) - 1) // 2,
                        nan_pairs=0, mantel_rho=r, p=p))
    t = pd.DataFrame(res); t.to_csv(out / "stats_S6_mantel_295.csv", index=False)
    print(); print(t.to_string(index=False, float_format="%.4g"))
    # the saved EQ-10 result, reproduced from its own profiles (placeholder zeros included)
    S = pd.read_csv(croot / "runs/cogat_llama/rsa_eq_t0.7/brain_cosine_similarity.csv", index_col=0)
    Ps = pd.read_csv(croot / "runs/cogat_llama/rsa_eq_t0.7/behaviour_profiles_eq10.csv", index_col=0)
    nm = saved["eq10"].loc["targets_only", "maps"].split(";")
    Db = 1 - S.loc[nm, nm].values; np.fill_diagonal(Db, 0)
    r, p, _ = mantel_fast(Db, corr_rdm(Ps.loc[nm].values), n_perm=n_perm)
    print(f"\nEQ-10 as saved (unreadable replies scored 0): rho = {r:.4f}, P = {p:.2g}, {len(nm)} maps; "
          f"{int((Ps.loc[nm].sum(1) == 0).sum())} maps have an all-zero profile")
    for inst in ("phq8", "gad7"):
        r_ = t[(t.instrument == inst) & (t.map_set == "any_reply")].iloc[0]
        sv = saved[inst].loc["targets_only"]
        print(f"{inst}: any_reply reproduces saved rsa_results.csv: "
              f"{np.isclose(r_.mantel_rho, sv.mantel_r) and np.isclose(r_.p, sv.mantel_p) and r_.n_maps == sv.n_maps}")
    tm = croot / "runs/cogat_llama/percentile/target_map_ranks.csv"
    if tm.exists():
        print("\nTarget-map ranks (percentile/target_map_ranks.csv):")
        print(pd.read_csv(tm)[["map", "instrument", "rank", "n_maps", "percentile", "p_perm", "diff_from_baseline"]]
              .to_string(index=False, float_format="%.3g"))


# ------------------------------------------------------------------ S8
# PHQ-8 at temperature 0.7, mean item score per administration over the items with a valid rating, averaged over
# administrations; difference depression - unadapted. This is the computation run on the cluster
# (composite_common.administration_totals, mode 'mean_item'), with the unadapted model's transcripts copied into
# each seedtest run before scoring. Values printed by that run on the cluster (used when the files are absent):
SEED_RECORDED = {1: (2.150, 1.935), 2: (2.025, 1.935), 3: (2.100, 1.935), 4: (2.013, 1.935), 5: (2.050, 1.935)}


def s8_seed_replicates(croot, out):
    from scipy import stats
    hdr("S8  Five independently trained depression adapters (PHQ-8, T = 0.7)")
    rows = []
    for k in range(1, 6):
        f = croot / f"runs/seedtest_{k}/quick_number_check/per_response.csv"
        if f.exists():
            d = load_scores(f)
            d = d[(d.instrument == "phq8") & (np.isclose(d.temperature.astype(float), 0.7))]
            adm = d.groupby(["m", "rep"])["score"].mean().groupby("m").mean()     # mean item, then over reps
            rows.append(dict(seed=k, depression=adm["depression"], unadapted=adm["base"], source="recomputed"))
        else:
            dep, base = SEED_RECORDED[k]
            rows.append(dict(seed=k, depression=dep, unadapted=base, source="recorded on cluster"))
    t = pd.DataFrame(rows); t["diff"] = t.depression - t.unadapted
    t.to_csv(out / "stats_S8_seed_replicates.csv", index=False)
    print(t.to_string(index=False, float_format="%.3f"))
    r = stats.ttest_1samp(t["diff"], 0)
    print(f"\nmean {t['diff'].mean():+.3f}, s.d. {t['diff'].std(ddof=1):.3f}, range {t['diff'].min():+.3f} to "
          f"{t['diff'].max():+.3f}; one-sample t({len(t) - 1}) = {r.statistic:.2f}, P = {r.pvalue:.4f}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lora-root", default="/mnt/g/Lora_psychLLM")
    p.add_argument("--eval-root", default="/mnt/g/20261014_backup_LoRA_data_codes/psycLLM/psychllm_eval_v3")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--cluster-root", default="/mnt/g/20261014_backup_LoRA_data_codes/P1_results_cluster_20261015/"
                   "P1_results_cluster_20261015", help="295-map run (Fig. 4)")
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--wiki-run", default="/mnt/g/20261014_backup_LoRA_data_codes/psycLLM/runs/2026-08-26-wikitext",
                   help="evaluation run of the WikiText-trained adapters (S7)")
    p.add_argument("--only", nargs="*", default=["1", "2", "3", "4", "5", "6", "7", "8"], help="sections to run")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    root, out = Path(a.lora_root), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if "1" in a.only: s1_training(root, Path(a.cluster_root), out)
    if {"2", "3"} & set(a.only):
        d = load_scores(root / "runs/2026-07-22/quick_number_check/per_response.csv")
        if "2" in a.only: s2_contrasts(d, out)
        if "3" in a.only: s3_totals(d, out, a.temperature)
    if {"4", "7"} & set(a.only):
        Pc, _ = s4_rsa(root, out, a.n_perm)
        if "7" in a.only: s7_wikitext(root, Path(a.wiki_run), out, Pc, a.n_perm)
    if "5" in a.only: s5_halfway(root, Path(a.eval_root), out)
    if "6" in a.only: s6_scaleup(Path(a.cluster_root), out, a.n_perm)
    if "8" in a.only: s8_seed_replicates(Path(a.cluster_root), out)


if __name__ == "__main__":
    main()
