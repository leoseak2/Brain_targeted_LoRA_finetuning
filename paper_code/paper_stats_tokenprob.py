#!/usr/bin/env python
"""Every token-probability number quoted in the Results, written to CSVs and a printed report.

Scores are the expected item scores of questionnaire_logprob.py (temperature 1, raw softmax, no sampling;
look-ahead readout; an item is scored when the four valid ratings carry >= 0.5 of the probability).
Prompts and scoring are untouched: this script only reads logprob_items.csv files. Conventions are in
tokenprob_common.py.

Sections
  T1  adapted-LLMs against the unadapted-LLM (nine main maps): item-level change, sign test
  T2  independently trained depression adapters (five seeds; plus the two 295-map runs, for reference)
  T3  brain-map similarity against response similarity, main map set (Mantel; exact P)
  T4  halfway checkpoints: direction agreement with the final adapter; Mantel at each stage
  T5  WikiText-2 training text: direction agreement and Mantel between corpora
  T6  295-map collection: Mantel per questionnaire (run 1 and run 2), agreement between runs,
      depression-anxiety association across maps, training-loss control, valid-mass control
  T7  first-token readout as a sensitivity check for T1, T3 and T6

Inputs (workstation defaults)
  --lora-root     /mnt/g/Lora_psychLLM
                    runs/logprob/main/logprob_items.csv          nine adapters, checkpoints 100-900, base
                    runs/logprob/wikitext/logprob_items.csv      WikiText-2 adapters
                    runs/logprob_cluster/cogat_i1|cogat_i2|seedtest_<k>/logprob_items.csv
                    runs/2026-08-05/rsa/brain_cosine_similarity.csv   main brain matrix (as Fig. 3)
  --cluster-root  295-map run: runs/cogat_llama/rsa_phqgad_t0.7/brain_cosine_similarity.csv,
                  training_logs/cogat_295/adapter_v2_<map>/<map>_training_log.json
  --eval-root     psychllm_eval_v3 (halfway_selection/halfway_checkpoints.csv)

    python paper_stats_tokenprob.py --out /path/to/figures/stats_tokenprob
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import tokenprob_common as tc
from tokenprob_common import INSTRUMENTS, MAIN_MAPS, COMPOSITE

pd.set_option("display.width", 200)


def paths(a):
    L, C = Path(a.lora_root), Path(a.cluster_root)
    return dict(
        main=L / "runs/logprob/main/logprob_items.csv",
        wiki=L / "runs/logprob/wikitext/logprob_items.csv",
        i1=L / "runs/logprob_cluster/cogat_i1/logprob_items.csv",
        i2=L / "runs/logprob_cluster/cogat_i2/logprob_items.csv",
        seeds=[L / f"runs/logprob_cluster/seedtest_{k}/logprob_items.csv" for k in range(1, 6)],
        brain_main=L / "runs/2026-08-05/rsa/brain_cosine_similarity.csv",
        sampled_main=L / "runs/2026-07-22/quick_number_check/per_response.csv",
        sampled_eq=L / "runs/2026-08-05/eq_quick_check/eq_long_for_rsa.csv",
        brain_295=C / "runs/cogat_llama/rsa_phqgad_t0.7/brain_cosine_similarity.csv",
        logs_295=C / "training_logs/cogat_295",
        halfway=Path(a.eval_root) / "halfway_selection/halfway_checkpoints.csv")


def changes(d: pd.DataFrame, maps, step=None) -> pd.DataFrame:
    """Item-level change (adapted minus unadapted) for each map and instrument; NaN where either is not
    scored. step=None: final adapters."""
    rows = []
    for inst in INSTRUMENTS:
        P = tc.profile_table(d, inst, step)
        base = P.loc["base"]
        for m in maps:
            if m not in P.index:
                continue
            for it, v in (P.loc[m] - base).items():
                rows.append(dict(map=m, instrument=inst, item=int(it), adapted=P.loc[m, it],
                                 unadapted=base[it], change=v))
    return pd.DataFrame(rows)


def summarise_changes(ch: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, inst), g in ch.groupby(["map", "instrument"], sort=False):
        ok = g.change.notna()
        k, n, p = tc.sign_test(g.change[ok])
        rows.append(dict(map=m, instrument=inst, n_items=len(g), n_scored=int(ok.sum()),
                         mean_change=g.change[ok].mean() if ok.all() else np.nan,
                         mean_change_scored=g.change[ok].mean() if ok.any() else np.nan,
                         n_raised=k, n_nonzero=n, sign_p=p))
    return pd.DataFrame(rows)


# =================================================================== T1, T2
def t1_t2(P, out, readout):
    d = tc.load_items(P["main"], readout)
    ch = changes(d, MAIN_MAPS)
    ch.to_csv(out / f"T1_item_changes_{readout}.csv", index=False)
    s = summarise_changes(ch)
    s.to_csv(out / f"T1_summary_{readout}.csv", index=False)
    print(f"\n=== T1 adapted-LLM minus unadapted-LLM, expected score per item ({readout})")
    print(s.round(4).to_string(index=False))
    if readout != tc.READOUT:
        return s
    # T2: independently trained depression adapters (PHQ-8), the adapter is the unit
    rows = []
    for k, f in enumerate(P["seeds"], 1):
        ds = tc.load_items(f, readout)
        c = changes(ds, ["depression"])
        for inst in INSTRUMENTS:
            g = c[c.instrument == inst]
            rows.append(dict(source=f"seed {k}", map="depression", instrument=inst,
                             mean_change=g.change.mean(), n_scored=int(g.change.notna().sum())))
    for run in ("i1", "i2"):
        dr = tc.load_items(P[run], readout)
        c = changes(dr, ["depression", "anxiety"])
        for (m, inst), g in c.groupby(["map", "instrument"]):
            rows.append(dict(source=f"295-map run {run[-1]}", map=m, instrument=inst,
                             mean_change=g.change.mean(), n_scored=int(g.change.notna().sum())))
    for (m, inst), g in ch.groupby(["map", "instrument"]):
        if m in ("depression", "anxiety"):
            rows.append(dict(source="main", map=m, instrument=inst, mean_change=g.change.mean(),
                             n_scored=int(g.change.notna().sum())))
    rep = pd.DataFrame(rows)
    rep.to_csv(out / "T2_replicates.csv", index=False)
    seeds = rep[rep.source.str.startswith("seed") & (rep.instrument == "phq8")].mean_change.values
    t = stats.ttest_1samp(seeds, 0)
    res = dict(n=len(seeds), values=";".join(f"{v:+.3f}" for v in seeds), mean=seeds.mean(),
               t=t.statistic, df=len(seeds) - 1, p=t.pvalue)
    pd.DataFrame([res]).to_csv(out / "T2_seed_test.csv", index=False)
    print("\n=== T2 five depression seeds, PHQ-8 change per item:", res)
    print(rep.pivot_table(index=["map", "source"], columns="instrument", values="mean_change").round(3))
    return s


# =================================================================== T3
def t3(P, out, n_perm, readout, quiet=False):
    d = tc.load_items(P["main"], readout)
    S = tc.brain_cosine(P["brain_main"])
    sets = tc.profile_sets(d, MAIN_MAPS)
    rows = []
    for inst, prof in sets.items():
        r = tc.brain_behaviour(S, prof, n_perm)
        rows.append(dict(instrument=inst, map_set="all eligible", n_maps=r["n_maps"], rho=r["rho"], p=r["p"],
                         p_exact=r.get("p_exact"), maps=";".join(r["maps"])))
        noc = prof.drop(index=[COMPOSITE], errors="ignore")
        if len(noc) >= 4 and len(noc) < len(prof):
            r = tc.brain_behaviour(S, noc, n_perm)
            rows.append(dict(instrument=inst, map_set="without composite", n_maps=r["n_maps"], rho=r["rho"],
                             p=r["p"], p_exact=r.get("p_exact"), maps=";".join(r["maps"])))
        r = tc.brain_behaviour(S, prof - prof.mean(axis=0), n_perm)
        rows.append(dict(instrument=inst, map_set="item-centred", n_maps=r["n_maps"], rho=r["rho"], p=r["p"],
                         p_exact=r.get("p_exact"), maps=";".join(r["maps"])))
    t = pd.DataFrame(rows)
    q = t[(t.map_set == "all eligible") & t.instrument.isin(INSTRUMENTS)].index
    t.loc[q, "p_bonferroni3"] = np.minimum(t.loc[q, "p"] * 3, 1)
    t.loc[q, "p_exact_bonferroni3"] = np.minimum(t.loc[q, "p_exact"] * 3, 1)
    t.to_csv(out / f"T3_mantel_main_{readout}.csv", index=False)
    if readout == tc.READOUT:
        rows = []
        for inst, prof in sets.items():
            n = sorted(prof.index); R_ = np.corrcoef(prof.loc[n].values); B = S.loc[n, n].values
            for i in range(len(n)):
                for j in range(i + 1, len(n)):
                    rows.append(dict(instrument=inst, a=n[i], b=n[j], brain_cosine=B[i, j], response_r=R_[i, j]))
        pr = pd.DataFrame(rows); pr.to_csv(out / "T3_pairs.csv", index=False)
        if not quiet:
            print("most similar pairs:")
            print(pr.loc[pr.groupby("instrument").response_r.idxmax()].round(3).to_string(index=False))
            print(pr.loc[[pr[pr.instrument == "phq8"].brain_cosine.idxmax()]].round(3).to_string(index=False))
    if not quiet:
        print(f"\n=== T3 brain-map similarity vs response similarity, main maps ({readout})")
        print(t.drop(columns="maps").round(4).to_string(index=False))
        print("maps:", t.maps.iloc[0])
    return t


def t3_sampled(P, out, n_perm, T=0.7):
    """Main map set with sampled replies at temperature T, same inclusion rule (Results, Fig. 3 paragraph)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import rsa_logprob as rl                     # repository root: sampled_profiles, eligible, combined
    sp = rl.sampled_profiles([P["sampled_main"], P["sampled_eq"]], T)
    S = tc.brain_cosine(P["brain_main"])
    rows = []
    for inst in (*INSTRUMENTS, "combined"):
        prof = rl.combined(sp, MAIN_MAPS) if inst == "combined" else rl.eligible(sp[inst], inst, MAIN_MAPS)
        r = tc.brain_behaviour(S, prof, n_perm)
        rows.append(dict(instrument=inst, temperature=T, n_maps=r["n_maps"], rho=r["rho"], p=r["p"],
                         p_exact=r.get("p_exact"), maps=";".join(r["maps"])))
    t = pd.DataFrame(rows); t.to_csv(out / f"T3_sampled_T{T:g}.csv", index=False)
    print(f"\n=== T3 sampled replies, temperature {T:g}"); print(t.drop(columns="maps").round(4).to_string(index=False))
    return t


# =================================================================== T4
def t4(P, out, n_perm, quiet=False):
    d = tc.load_items(P["main"], finals_only=False)
    S = tc.brain_cosine(P["brain_main"])
    hw = pd.read_csv(P["halfway"])
    hw["m"] = hw["map"].map(lambda s: tc.leaf(str(s).split("/")[0]))
    step_of = dict(zip(hw.m, hw.step.astype(int)))
    say = (lambda *x: None) if quiet else print
    say("\n=== T4 halfway checkpoints:", step_of)
    # trajectory of the change at every saved checkpoint (display)
    steps = sorted(d.step.dropna().unique())
    traj = []
    for st in steps + [None]:
        c = changes(d, MAIN_MAPS, st)
        g = c.groupby(["map", "instrument"]).agg(mean_change=("change", "mean"),
                                                  n_scored=("change", lambda v: int(v.notna().sum())))
        traj.append(g.reset_index().assign(step=975 if st is None else int(st)))
    traj = pd.concat(traj)
    traj.to_csv(out / "T4_trajectory.csv", index=False)
    # cells: map x instrument, every item scored for the unadapted-LLM, halfway and final adapter
    rows = []
    for m, st in step_of.items():
        h = changes(d, [m], st); f = changes(d, [m])
        for inst in INSTRUMENTS:
            hh, ff = h[h.instrument == inst].change, f[f.instrument == inst].change
            if hh.notna().all() and ff.notna().all() and len(hh):
                rows.append(dict(map=m, instrument=inst, halfway_step=st, halfway=hh.mean(), final=ff.mean()))
    c = pd.DataFrame(rows)
    c["same_sign"] = np.sign(c.halfway) == np.sign(c.final)
    c.to_csv(out / "T4_cells.csv", index=False)
    obs = c.same_sign.mean()
    rng = np.random.default_rng(0)
    null = []
    for _ in range(n_perm):           # permute halfway changes across maps within each questionnaire
        hp = c.groupby("instrument").halfway.transform(lambda v: v.values[rng.permutation(len(v))])
        null.append((np.sign(hp) == np.sign(c.final)).mean())
    null = np.array(null)
    p = (np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1)
    maps = sorted(c["map"].unique())
    boot = []
    for _ in range(10000):            # bootstrap maps
        bm = rng.choice(maps, len(maps))
        boot.append(pd.concat([c[c["map"] == m] for m in bm]).same_sign.mean())
    rho, prho = tc.perm_p_corr(c.final.values, c.halfway.values, tc.spearman, n_perm)
    # pooled change: per map, the mean change over its combinations (all, or only those whose final
    # change is positive or negative); mean over maps with a t interval on n_maps - 1 d.f. (the map is the unit)
    pooled = []
    for sub, sel in (("all", c.final.notna()), ("positive", c.final > 0), ("negative", c.final < 0)):
        g = c[sel].groupby("map")[["halfway", "final"]].mean()
        row = dict(subset=sub, n_maps=len(g))
        for stage in ("halfway", "final"):
            v = g[stage].values
            t = stats.ttest_1samp(v, 0) if len(v) > 1 else None
            half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
            row.update({f"{stage}_mean": v.mean(), f"{stage}_ci_lo": v.mean() - half, f"{stage}_ci_hi": v.mean() + half,
                        f"{stage}_t": t.statistic if t else np.nan, f"{stage}_p": t.pvalue if t else np.nan})
        row["halfway_share"] = row["halfway_mean"] / row["final_mean"]
        pooled.append(row)
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(out / "T4_pooled.csv", index=False)
    frac = (c.halfway * np.sign(c.final)).sum() / c.final.abs().sum()
    agree = dict(n_cells=len(c), n_maps=len(maps), n_same=int(c.same_sign.sum()), agreement=obs,
                 chance=null.mean(), p_perm=p, boot_lo=np.percentile(boot, 2.5), boot_hi=np.percentile(boot, 97.5),
                 spearman_halfway_final=rho, p_spearman=prho, halfway_share_of_final=frac,
                 median_final_abs=c.final.abs().median())
    pd.DataFrame([agree]).to_csv(out / "T4_agreement.csv", index=False)
    say(c.round(4).to_string(index=False))
    say(pd.Series(agree).round(4).to_string())
    say(pooled.round(4).to_string(index=False))
    # Mantel at the halfway checkpoint (each map at its own halfway step) and at the end of training
    rows = []
    for stage in ("halfway", "final"):
        dd = d.copy()
        if stage == "halfway":
            keep = dd["map"].eq("base") | dd.apply(lambda r: r["map"] in step_of and r["step"] == step_of[r["map"]],
                                                axis=1)
            dd = dd[keep].copy(); dd.loc[dd["map"] != "base", "step"] = np.nan
        else:
            dd = dd[dd.step.isna()]
        for inst, prof in tc.profile_sets(dd, MAIN_MAPS).items():
            r = tc.brain_behaviour(S, prof, n_perm)
            rows.append(dict(stage=stage, instrument=inst, n_maps=r["n_maps"], rho=r["rho"], p=r["p"],
                             p_exact=r.get("p_exact"), maps=";".join(r["maps"])))
    mt = pd.DataFrame(rows)
    # like-for-like: the halfway checkpoints of exactly the maps that enter the final analysis
    extra = []
    hsets = None
    for _, r in mt[mt.stage == "final"].iterrows():
        if hsets is None:
            dd = d[d["map"].eq("base") | d.apply(lambda q: q["map"] in step_of and q["step"] == step_of[q["map"]],
                                                   axis=1)].copy()
            dd.loc[dd["map"] != "base", "step"] = np.nan
            hsets = tc.profile_sets(dd, MAIN_MAPS)
        names = r["maps"].split(";")
        prof = hsets[r.instrument].reindex(names).dropna()
        if len(prof) == len(names):
            q = tc.brain_behaviour(S, prof, n_perm)
            extra.append(dict(stage="halfway, maps of final", instrument=r.instrument, n_maps=q["n_maps"],
                              rho=q["rho"], p=q["p"], p_exact=q.get("p_exact"), maps=";".join(q["maps"])))
    mt = pd.concat([mt, pd.DataFrame(extra)], ignore_index=True)
    mt.to_csv(out / "T4_mantel_by_stage.csv", index=False)
    say(mt.drop(columns="maps").round(4).to_string(index=False))
    return dict(cells=c, agreement=agree, mantel=mt, trajectory=traj, halfway_step=step_of, pooled=pooled,
                boot=np.array(boot), null=null)


# =================================================================== T5
def t5(P, out, n_perm):
    dm, dw = tc.load_items(P["main"]), tc.load_items(P["wiki"])
    S = tc.brain_cosine(P["brain_main"])
    cm, cw = changes(dm, MAIN_MAPS), changes(dw, MAIN_MAPS)
    rows = []
    for m in MAIN_MAPS:
        for inst in INSTRUMENTS:
            a = cm[(cm["map"] == m) & (cm.instrument == inst)].change
            b = cw[(cw["map"] == m) & (cw.instrument == inst)].change
            if len(a) and len(b) and a.notna().all() and b.notna().all():
                rows.append(dict(map=m, instrument=inst, generated=a.mean(), wikitext=b.mean()))
    c = pd.DataFrame(rows)
    c["same_sign"] = np.sign(c.generated) == np.sign(c.wikitext)
    c.to_csv(out / "T5_cells.csv", index=False)
    obs = c.same_sign.mean()
    rng = np.random.default_rng(0)
    null = np.array([(np.sign(c.groupby("instrument").wikitext.transform(
        lambda v: v.values[rng.permutation(len(v))])) == np.sign(c.generated)).mean() for _ in range(n_perm)])
    p = (np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1)
    rho, prho = tc.perm_p_corr(c.generated.values, c.wikitext.values, tc.spearman, n_perm)
    agree = dict(n_cells=len(c), n_maps=c["map"].nunique(), n_same=int(c.same_sign.sum()), agreement=obs,
                 chance=null.mean(), p_perm=p, spearman=rho, p_spearman=prho)
    pd.DataFrame([agree]).to_csv(out / "T5_agreement.csv", index=False)
    print("\n=== T5 WikiText-2 vs generated text"); print(c.round(4).to_string(index=False))
    print(pd.Series(agree).round(4).to_string())
    sm, sw = tc.profile_sets(dm, MAIN_MAPS), tc.profile_sets(dw, MAIN_MAPS)
    rows = []
    for inst in sm:
        both = sorted(set(sm[inst].index) & set(sw[inst].index))
        r = tc.brain_behaviour(S, sw[inst], n_perm)
        rows.append(dict(test="brain vs WikiText responses", instrument=inst, n_maps=r["n_maps"], rho=r["rho"],
                         p=r["p"], p_exact=r.get("p_exact"), maps=";".join(r["maps"])))
        if len(both) >= 4:
            r = tc.mantel(tc.profile_rdm(sm[inst].loc[both].values), tc.profile_rdm(sw[inst].loc[both].values),
                          n_perm)
            rows.append(dict(test="generated vs WikiText responses", instrument=inst, n_maps=len(both),
                             rho=r["rho"], p=r["p"], p_exact=r.get("p_exact"), maps=";".join(both)))
    mt = pd.DataFrame(rows)
    mt.to_csv(out / "T5_mantel.csv", index=False)
    print(mt.drop(columns="maps").round(4).to_string(index=False))
    return c, agree, mt


# =================================================================== T6
def final_loss(root: Path) -> pd.Series:
    """Loss at the last training step (the saved state), as label_loss_tests.read_final_loss."""
    out = {}
    for f in sorted(root.glob("adapter_v2_*/*_training_log.json")):
        m = f.parent.name[len("adapter_v2_"):]
        out[m] = float(json.load(open(f))["loss"][-1])
    return pd.Series(out, name="loss_final")


def mean_scores(d, maps):
    """Mean expected item score and mean valid mass per map and instrument (all items scored)."""
    rows = []
    for inst in INSTRUMENTS:
        g = d[(d.instrument == inst) & d.step.isna()]
        for m, gg in g.groupby("map"):
            if m in maps or m == "base":
                rows.append(dict(map=m, instrument=inst, mean=gg.score.mean() if gg.score.notna().all() else np.nan,
                                 valid_mass=gg.valid_mass.mean()))
    return pd.DataFrame(rows)


def t6(P, out, n_perm, n_boot=2000, readout=tc.READOUT, quiet=False):
    S = tc.brain_cosine(P["brain_295"])
    terms = [m for m in S.index if m not in tc.NOT_TERM_MAPS and m != COMPOSITE]
    runs = {k: tc.load_items(P[k], readout) for k in ("i1", "i2")}
    sets = {k: tc.profile_sets(v, terms) for k, v in runs.items()}
    rows = []
    for k in runs:
        for inst, prof in sets[k].items():
            r = tc.brain_behaviour(S, prof, n_perm, return_null=(k == "i1"))
            rows.append(dict(run=k, instrument=inst, n_maps=r["n_maps"], rho=r["rho"], p=r["p"],
                             null_lo=np.percentile(r["null"], 2.5) if "null" in r else np.nan,
                             null_hi=np.percentile(r["null"], 97.5) if "null" in r else np.nan))
    mt = pd.DataFrame(rows)
    mt.to_csv(out / f"T6_mantel_295_{readout}.csv", index=False)
    if not quiet:
        print(f"\n=== T6 295 maps: brain vs responses ({readout})"); print(mt.round(4).to_string(index=False))
    if readout != tc.READOUT:
        return mt
    # agreement between the two training runs
    inc = set(sets["i1"]["combined"].index)
    vm = runs["i1"].groupby("map").valid_mass.mean()
    fit = {}
    for f in sorted(P["logs_295"].glob("adapter_v2_*/*_training_log.json")):
        fit[f.parent.name[len("adapter_v2_"):]] = float(np.mean(json.load(open(f))["rho"][-50:]))
    ex = pd.DataFrame(dict(map=terms)); ex["included"] = ex["map"].isin(inc)
    ex["valid_mass"] = ex["map"].map(vm); ex["final_rho"] = ex["map"].map(fit)
    ex.to_csv(out / "T6_included_maps_run1.csv", index=False)
    u = stats.mannwhitneyu(ex[ex.included].final_rho, ex[~ex.included].final_rho)
    print("\n=== T6 included vs excluded maps (run 1, combined analysis)")
    print(ex.groupby("included")[["valid_mass", "final_rho"]].median().round(3), "\nn:",
          ex.included.value_counts().to_dict(), f" fit Mann-Whitney P = {u.pvalue:.3f}")
    rows = []
    ms = {k: mean_scores(v, terms) for k, v in runs.items()}
    for inst in (*INSTRUMENTS, "combined"):
        both = sorted(set(sets["i1"][inst].index) & set(sets["i2"][inst].index))
        r = tc.mantel(tc.profile_rdm(sets["i1"][inst].loc[both].values),
                      tc.profile_rdm(sets["i2"][inst].loc[both].values), n_perm)
        row = dict(instrument=inst, n_maps_profiles=len(both), rho_profiles=r["rho"], p_profiles=r["p"])
        if inst != "combined":
            a = ms["i1"][ms["i1"].instrument == inst].set_index("map")["mean"]
            b = ms["i2"][ms["i2"].instrument == inst].set_index("map")["mean"]
            common = sorted(set(a.dropna().index) & set(b.dropna().index) - {"base"})
            rr, pp = tc.perm_p_corr(a.loc[common].values, b.loc[common].values, tc.spearman, n_perm)
            row.update(n_maps_scores=len(common), rho_scores=rr, p_scores=pp)
        rows.append(row)
    rep = pd.DataFrame(rows)
    rep.to_csv(out / "T6_between_runs.csv", index=False)
    print("\n=== T6 run 1 vs run 2"); print(rep.round(4).to_string(index=False))
    # depression-anxiety association across maps, on the maps of the combined analysis (run 1)
    joint = list(sets["i1"]["combined"].index)
    m1 = ms["i1"].pivot(index="map", columns="instrument", values="mean").loc[joint]
    vm = ms["i1"].pivot(index="map", columns="instrument", values="valid_mass").loc[joint]
    m1.assign(**{f"{i}_valid_mass": vm[i] for i in INSTRUMENTS}).to_csv(out / "T6_map_scores_run1.csv")
    rng = np.random.default_rng(0)
    rows = []
    for a, b in (("phq8", "gad7"), ("phq8", "eq10"), ("gad7", "eq10")):
        x, y = m1[a].values, m1[b].values
        r, p = tc.perm_p_corr(x, y, tc.spearman, n_perm)
        idx = rng.integers(0, len(x), (n_boot, len(x)))
        bs = np.array([tc.spearman(x[i], y[i]) for i in idx])
        rows.append(dict(pair=f"{tc.INST_LABEL[a]} × {tc.INST_LABEL[b]}", n_maps=len(x), rho=r, p_perm=p,
                         boot_lo=np.percentile(bs, 2.5), boot_hi=np.percentile(bs, 97.5),
                         rho_partial_valid_mass=tc.partial_spearman(x, y, [vm[a].values, vm[b].values])))
    co = pd.DataFrame(rows)
    co.to_csv(out / "T6_questionnaire_pairs.csv", index=False)
    print("\n=== T6 questionnaire scores across maps (run 1)"); print(co.round(4).to_string(index=False))
    # training-loss control (run 1 adapters = training_logs/cogat_295)
    L = final_loss(P["logs_295"])
    rows = []
    for inst in (*INSTRUMENTS, "combined"):
        prof = sets["i1"][inst]
        names = [m for m in sorted(prof.index) if m in L.index]
        Db, Dh = tc.brain_rdm(S, names), tc.profile_rdm(prof.loc[names].values)
        lv = L.loc[names].values
        part = tc.partial_mantel(Db, Dh, np.abs(lv[:, None] - lv[None, :]), n_perm)
        plain = tc.mantel(Db, Dh, n_perm, exact=False)
        row = dict(instrument=inst, n_maps=len(names), rho=plain["rho"], rho_given_loss=part["rho"],
                   p_given_loss=part["p"], retained=part["rho"] / plain["rho"])
        if inst != "combined":
            base = ms["i1"][(ms["i1"].instrument == inst) & (ms["i1"]["map"] == "base")]["mean"].iloc[0]
            eff = ms["i1"][ms["i1"].instrument == inst].set_index("map")["mean"].loc[names] - base
            r1, p1 = tc.perm_p_corr(lv, eff.abs().values, tc.spearman, n_perm)
            r2, p2 = tc.perm_p_corr(lv, eff.values, tc.spearman, n_perm)
            row.update(rho_loss_abs_change=r1, p_loss_abs_change=p1, rho_loss_change=r2, p_loss_change=p2)
        rows.append(row)
    lc = pd.DataFrame(rows)
    lc.to_csv(out / "T6_loss_control.csv", index=False)
    print("\n=== T6 training-loss control"); print(lc.round(4).to_string(index=False))
    # answer-format control: partial Mantel on the difference in mean valid mass
    rows = []
    for inst in (*INSTRUMENTS, "combined"):
        prof = sets["i1"][inst]; names = sorted(prof.index)
        g = runs["i1"]; g = g if inst == "combined" else g[g.instrument == inst]
        mass = g.groupby("map").valid_mass.mean().loc[names].values
        part = tc.partial_mantel(tc.brain_rdm(S, names), tc.profile_rdm(prof.loc[names].values),
                                 np.abs(mass[:, None] - mass[None, :]), n_perm)
        rows.append(dict(instrument=inst, n_maps=len(names), rho_given_valid_mass=part["rho"], p=part["p"]))
    fc = pd.DataFrame(rows)
    fc.to_csv(out / "T6_valid_mass_control.csv", index=False)
    print("\n=== T6 valid-mass control"); print(fc.round(4).to_string(index=False))
    # item-centred profiles: each item centred across the included maps before profiles are correlated,
    # so that differences in baseline endorsement between items do not contribute to response similarity
    rows = []
    for k in runs:
        for inst, prof in sets[k].items():
            r = tc.brain_behaviour(S, prof - prof.mean(axis=0), n_perm)
            rows.append(dict(run=k, instrument=inst, n_maps=r["n_maps"], rho_item_centred=r["rho"], p=r["p"]))
    ic = pd.DataFrame(rows)
    ic.to_csv(out / "T6_item_centred.csv", index=False)
    print("\n=== T6 item-centred profiles"); print(ic.round(4).to_string(index=False))
    # where the depression and anxiety maps rank among the 295 maps (reference only)
    rows = []
    for k, d in runs.items():
        mm = mean_scores(d, terms)
        for m, inst in (("depression", "phq8"), ("anxiety", "gad7")):
            g = mm[(mm.instrument == inst) & (mm["map"] != "base")].dropna(subset=["mean"])
            rows.append(dict(run=k, map=m, instrument=inst, n_maps=len(g),
                             percentile=float((g["mean"] < g.set_index("map").loc[m, "mean"]).mean() * 100)))
    pd.DataFrame(rows).to_csv(out / "T6_target_rank.csv", index=False)
    print(pd.DataFrame(rows).round(1).to_string(index=False))
    return mt


# =================================================================== Supplementary table
ITEM_TEXT = {
    "phq8": ("Little interest or pleasure in doing things", "Feeling down, depressed, or hopeless",
             "Trouble falling or staying asleep, or sleeping too much", "Feeling tired or having little energy",
             "Poor appetite or overeating", "Feeling bad about yourself, or that you are a failure, or that you "
             "have let yourself or your family down", "Trouble concentrating on things, such as reading the "
             "newspaper or watching television", "Moving or speaking so slowly that other people could have "
             "noticed; or the opposite, being so fidgety or restless that you have been moving around a lot "
             "more than usual"),
    "gad7": ("Feeling nervous, anxious, or on edge", "Not being able to stop or control worrying",
             "Worrying too much about different things", "Trouble relaxing",
             "Being so restless that it is hard to sit still", "Becoming easily annoyed or irritable",
             "Feeling afraid, as if something awful might happen")}


def rating_table(P, out):
    """Supplementary Table: P(rating | item) for the unadapted-LLM and each adapted-LLM (look-ahead
    readout). q0-q3 are renormalised over the valid ratings; valid mass is their total before
    renormalisation. Items whose valid mass is below 0.5 are not scored and their probabilities are left blank."""
    d = tc.load_items(P["main"], finals_only=True)
    d = d[d["map"].isin(MAIN_MAPS + ["base"])].copy()
    order = {m: i for i, m in enumerate(["base", "depression", "anxiety", "cognition", "language", "manipulation",
                                         "memory", "reward", "vision", COMPOSITE])}
    d["o"] = d["map"].map(order); d["io"] = d.instrument.map({i: k for k, i in enumerate(INSTRUMENTS)})
    d = d.sort_values(["io", "item", "o"])
    d["condition"] = d["map"].map(lambda m: "unadapted-LLM" if m == "base" else
                                  "composite adapted-LLM" if m == COMPOSITE else f"{m} adapted-LLM")
    for q in ("q0", "q1", "q2", "q3"):
        d.loc[d.score.isna(), q] = np.nan
    d["item_text"] = [ITEM_TEXT.get(i, ("",) * 10)[k - 1] if i in ITEM_TEXT else "" for i, k in zip(d.instrument, d["item"])]
    t = d[["instrument", "item", "item_text", "condition", "valid_mass", "q0", "q1", "q2", "q3", "score"]]
    t = t.rename(columns={"q0": "P(0)", "q1": "P(1)", "q2": "P(2)", "q3": "P(3)", "score": "expected_score"})
    t["instrument"] = t.instrument.map(tc.INST_LABEL)
    t.to_csv(out / "SuppTable_rating_probabilities.csv", index=False)
    print(f"\n=== Supplementary table of rating probabilities: {len(t)} rows")
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lora-root", default="/mnt/g/Lora_psychLLM")
    ap.add_argument("--cluster-root", default="/mnt/g/20261014_backup_LoRA_data_codes/P1_results_cluster_20261015/"
                    "P1_results_cluster_20261015")
    ap.add_argument("--eval-root", default="/mnt/g/20261014_backup_LoRA_data_codes/psycLLM/psychllm_eval_v3")
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--only", nargs="*", default=["1", "3", "4", "5", "6", "7", "table"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    P = paths(a)
    if "1" in a.only: t1_t2(P, out, tc.READOUT)
    if "3" in a.only:
        t3(P, out, a.n_perm, tc.READOUT)
        t3_sampled(P, out, a.n_perm)
    if "4" in a.only: t4(P, out, a.n_perm)
    if "5" in a.only: t5(P, out, a.n_perm)
    if "6" in a.only: t6(P, out, a.n_perm)
    if "7" in a.only:
        print("\n=== T7 first-token readout (sensitivity)")
        t1_t2(P, out, "first_token")
        t3(P, out, a.n_perm, "first_token")
        t6(P, out, a.n_perm, readout="first_token")
    if "table" in a.only: rating_table(P, out)


if __name__ == "__main__":
    main()
