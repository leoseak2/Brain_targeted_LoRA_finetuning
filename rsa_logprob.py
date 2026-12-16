#!/usr/bin/env python
"""Brain-behaviour RSA (Figs 3 and 4) on the token-probability scores.

Same test as the paper: behavioural dissimilarity is 1 - Pearson r between the
item profiles of two maps, brain dissimilarity is 1 - cosine between the target
maps as trained (read from the brain_cosine_similarity.csv that rsa_analysis.py
saved for the original analysis), and the two are related by the Spearman
correlation of their upper triangles, with a two-sided P from 10,000
permutations of map labels (seed 0, maps in alphabetical order, add-one), as in
rsa_analysis.mantel. The permutation loop works on ranks, which gives the same
statistic and the same null as rsa_analysis.mantel for the same seed (checked
with --check-mantel); it is only faster.

Inclusion follows the paper: a map enters an instrument's analysis only if
every item has a valid score and the profile varies; the combined profile
concatenates the 25 items of the three questionnaires for maps that pass on all
three. For the token-probability scores an item is valid when its valid_mass is
at least --min-valid-mass (one or more values).

Sampled scores can be analysed by the same code (--sampled), both on their own
inclusion rule (to reproduce the paper's numbers) and restricted to the maps the
token-probability analysis uses (a like-for-like comparison).

--partial-mass adds, for the token-probability scores, a partial Mantel test
controlling for how far each adapter still answers in the requested format
(absolute difference in mean valid mass between two maps), because format
disruption is itself predictable from the map and could shape profiles.

    python rsa_logprob.py --brain <rsa dir>/brain_cosine_similarity.csv \\
        --logprob logprob_items.csv --sampled per_response.csv eq_long_for_rsa.csv \\
        --maps anxiety cognition combined_domains_map depression language memory reward \\
        --out rsa_7maps
    python rsa_logprob.py --brain <cogat rsa dir>/brain_cosine_similarity.csv \\
        --logprob cogat_i1/logprob_items.csv \\
        --sampled per_response.csv eq_long_for_rsa.csv --temperature 0.7 \\
        --exclude combined_domains_map --out rsa_295maps
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

INSTRUMENTS = ("phq8", "gad7", "eq10")
N_ITEMS = {"phq8": 8, "gad7": 7, "eq10": 10}
NOT_TERM_MAPS = {"base", "scrambled", "scrambled_combined_domains_map",
                 "scrambled_wo_Degenerative", "scrambled_wo_degenerative"}


def leaf(name) -> str:
    s = str(name).replace("\\", "/").rstrip("/").split("/")[-1]
    return re.sub(r"^adapter_v2_", "", s)


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------

def logprob_profiles(path, readout, min_mass):
    """{instrument: DataFrame map x item} of scores, NaN where invalid."""
    d = pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False)
    d = d[(d["readout"] == readout) & d["step"].isna()].copy()
    d["map"] = d["map"].map(leaf)
    d.loc[d["valid_mass"] < min_mass, "score"] = np.nan
    return {i: d[d["instrument"] == i].pivot_table(index="map", columns="item",
                                                     values="score", aggfunc="first",
                                                     dropna=False)
            for i in INSTRUMENTS}


def sampled_profiles(paths, temperature):
    """Mean valid score per map x item, pooled over administrations (and over
    temperatures unless one is given); flagged EQ-10 replies are excluded."""
    out = {}
    for path in paths:
        d = pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False)
        inst = d["instrument_key"] if "instrument_key" in d.columns else d["instrument"]
        d = d.assign(inst=inst.astype(str))
        if "step" in d.columns:
            d = d[pd.to_numeric(d["step"], errors="coerce").isna()]
        if "flag" in d.columns:
            d = d[d["flag"].fillna("").astype(str) == ""]
        if "kind" in d.columns:
            d = d[d["kind"] == "score"]
        if temperature is not None:
            d = d[np.isclose(d["temperature"].astype(float), temperature)]
        d["score"] = pd.to_numeric(d["score"], errors="coerce")
        d = d.dropna(subset=["score"])
        d["map"] = d["map"].map(leaf)
        for i in INSTRUMENTS:
            g = d[d["inst"] == i]
            if len(g):
                out[i] = g.pivot_table(index="map", columns="item", values="score",
                                       aggfunc="mean")
    return out


def eligible(prof: pd.DataFrame, inst: str, maps) -> pd.DataFrame:
    """Maps with a valid score on every item and a profile that varies."""
    p = prof.reindex(index=[m for m in maps if m in prof.index],
                     columns=range(1, N_ITEMS[inst] + 1))
    p = p[p.notna().all(axis=1)]
    return p[p.std(axis=1) > 0]


def combined(profs: dict, maps) -> pd.DataFrame:
    parts = [eligible(profs[i], i, maps).add_prefix(f"{i}_") for i in INSTRUMENTS]
    keep = sorted(set.intersection(*[set(p.index) for p in parts]))
    c = pd.concat([p.loc[keep] for p in parts], axis=1)
    return c[c.std(axis=1) > 0]


# ---------------------------------------------------------------------------
# RDMs and the Mantel test
# ---------------------------------------------------------------------------

def profile_rdm(P: np.ndarray) -> np.ndarray:
    """1 - Pearson r between rows (rsa_analysis.profile_rdm, 'correlation')."""
    C = P - P.mean(axis=1, keepdims=True)
    sd = C.std(axis=1, keepdims=True)
    sd[sd == 0] = 1e-12
    Z = C / sd
    D = 1.0 - np.clip((Z @ Z.T) / P.shape[1], -1.0, 1.0)
    np.fill_diagonal(D, 0.0)
    return D


def mantel(Db: np.ndarray, Dh: np.ndarray, n_perm=10000, seed=0, exact=False):
    """Spearman of upper triangles; null from permuting the rows and columns
    of Db with the generator and order of rsa_analysis.mantel."""
    n = Db.shape[0]
    iu = np.triu_indices(n, k=1)
    R = np.zeros((n, n))
    R[iu] = rankdata(Db[iu], method="average")
    R = R + R.T
    ry = rankdata(Dh[iu], method="average")
    ry = ry - ry.mean()
    xr = R[iu]
    norm = np.linalg.norm(xr - xr.mean()) * np.linalg.norm(ry)
    mx = xr.mean()

    def stat(p):
        x = R[np.ix_(p, p)][iu]
        return float((x - mx) @ ry / norm)

    r_obs = stat(np.arange(n))
    rng = np.random.default_rng(seed)
    null = np.array([stat(rng.permutation(n)) for _ in range(n_perm)])
    p_val = (np.sum(np.abs(null) >= abs(r_obs)) + 1) / (n_perm + 1)
    out = dict(rho=r_obs, p=float(p_val), n_maps=n)
    if exact and n <= 8:
        allp = np.array([stat(np.array(q)) for q in itertools.permutations(range(n))])
        out["p_exact"] = float(np.mean(np.abs(allp) >= abs(r_obs) - 1e-12))
    return out


def partial_mantel(Db, Dh, Dz, n_perm=10000, seed=0):
    """Partial Mantel as in rsa_analysis.mantel(control=...): ranks of both
    RDMs residualised on the ranks of the control RDM, then correlated; the
    brain RDM is permuted and the control stays with the behaviour."""
    n = Db.shape[0]
    iu = np.triu_indices(n, k=1)
    R = np.zeros((n, n))
    R[iu] = rankdata(Db[iu], method="average")
    R = R + R.T
    rz = rankdata(Dz[iu], method="average")
    A = np.column_stack([np.ones_like(rz), rz])
    Ap = np.linalg.pinv(A)                       # 2 x n_cells
    ey = rankdata(Dh[iu], method="average")
    ey = ey - A @ (Ap @ ey)

    def stat(p):
        x = R[np.ix_(p, p)][iu]
        ex = x - A @ (Ap @ x)
        return float(ex @ ey / (np.linalg.norm(ex) * np.linalg.norm(ey)))

    r_obs = stat(np.arange(n))
    rng = np.random.default_rng(seed)
    null = np.array([stat(rng.permutation(n)) for _ in range(n_perm)])
    return dict(rho=r_obs, p=float((np.sum(np.abs(null) >= abs(r_obs)) + 1) / (n_perm + 1)),
                n_maps=n)


def run(brain: pd.DataFrame, prof: pd.DataFrame, a, exact):
    names = sorted(prof.index)                      # alphabetical, as the paper
    S = brain.loc[names, names].values
    Db = 1.0 - S
    np.fill_diagonal(Db, 0.0)
    Dh = profile_rdm(prof.loc[names].values.astype(float))
    return mantel(Db, Dh, a.n_perm, a.seed, exact), names


def mass_by_map(path, readout, inst):
    """Mean valid mass of each map over the items of an instrument (all 25 for
    'combined'): how far the adapter still answers in the requested format."""
    d = pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False)
    d = d[(d["readout"] == readout) & d["step"].isna()].copy()
    d["map"] = d["map"].map(leaf)
    if inst != "combined":
        d = d[d["instrument"] == inst]
    return d.groupby("map")["valid_mass"].mean()


# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--brain", required=True, help="brain_cosine_similarity.csv")
    ap.add_argument("--logprob", required=True, help="logprob_items.csv")
    ap.add_argument("--sampled", nargs="*", default=[],
                    help="per_response.csv and/or eq_long_for_rsa.csv")
    ap.add_argument("--temperature", type=float, default=None,
                    help="sampled scores at this temperature only (default: pooled)")
    ap.add_argument("--maps", nargs="*", default=None,
                    help="restrict to these maps (default: every term map in --brain)")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--min-valid-mass", nargs="+", type=float, default=[0.5])
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--partial-mass", action="store_true",
                    help="logprob sources: also a partial Mantel controlling for the "
                         "difference in mean valid mass between maps")
    ap.add_argument("--check-mantel", action="store_true",
                    help="also run rsa_analysis.mantel on each test and require equality")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    brain = pd.read_csv(a.brain, index_col=0)
    brain.index = [leaf(x) for x in brain.index]
    brain.columns = [leaf(x) for x in brain.columns]
    maps = [m for m in brain.index if m not in NOT_TERM_MAPS and m not in set(a.exclude)]
    if a.maps:
        maps = [m for m in maps if m in set(a.maps)]
    print(f"[rsa] {len(maps)} candidate maps from {a.brain}")

    sources = {}
    for r in ("first_token", "lookahead"):
        for t in a.min_valid_mass:
            sources[f"logprob_{r}_mass{t:g}"] = logprob_profiles(a.logprob, r, t)
    if a.sampled:
        sources["sampled"] = sampled_profiles(a.sampled, a.temperature)

    rows, sets = [], {}
    exact = len(maps) <= 8
    for src, profs in sources.items():
        for inst in (*INSTRUMENTS, "combined"):
            if inst != "combined" and inst not in profs:
                continue
            if inst == "combined" and not all(i in profs for i in INSTRUMENTS):
                continue
            P = combined(profs, maps) if inst == "combined" else eligible(profs[inst], inst, maps)
            if len(P) < 4:
                continue
            res, names = run(brain, P, a, exact)
            sets[(src, inst)] = names
            rows.append(dict(source=src, instrument=inst, map_set="own rule", **res,
                             maps=";".join(names)))
            if a.partial_mass and src.startswith("logprob_"):
                readout = "lookahead" if "_lookahead_" in src else "first_token"
                m = mass_by_map(a.logprob, readout, inst).reindex(names).values
                Db = 1.0 - brain.loc[names, names].values
                np.fill_diagonal(Db, 0.0)
                pres = partial_mantel(Db, profile_rdm(P.loc[names].values.astype(float)),
                                      np.abs(m[:, None] - m[None, :]), a.n_perm, a.seed)
                rows.append(dict(source=src, instrument=inst,
                                 map_set="own rule, partial: valid-mass difference",
                                 **pres, maps=";".join(names)))
            if a.check_mantel:
                import sys
                sys.path.insert(0, str(Path(__file__).parent / "psychllm_eval_v3"))
                from rsa_analysis import mantel as mantel_ref
                Db = 1.0 - brain.loc[names, names].values
                np.fill_diagonal(Db, 0.0)
                ref = mantel_ref(Db, profile_rdm(P.loc[names].values.astype(float)),
                                 n_perm=a.n_perm, seed=a.seed)
                assert math.isclose(ref["r"], res["rho"], abs_tol=1e-12) and \
                    math.isclose(ref["p"], res["p"], abs_tol=1e-12), (src, inst, ref["r"], res)
    # like-for-like: sampled scores on exactly the maps each logprob test used
    if "sampled" in sources:
        sp = sources["sampled"]
        for (src, inst), names in list(sets.items()):
            if src == "sampled":
                continue
            P = combined(sp, maps) if inst == "combined" else eligible(sp[inst], inst, maps)
            common = [m for m in names if m in P.index]
            if len(common) < 4:
                continue
            res, _ = run(brain, P.loc[common], a, exact)
            rows.append(dict(source="sampled", instrument=inst,
                             map_set=f"maps of {src}", **res, maps=";".join(sorted(common))))
    df = pd.DataFrame(rows)
    df.to_csv(out / "rsa_logprob_results.csv", index=False)
    cols = ["source", "instrument", "map_set", "n_maps", "rho", "p"] + \
        (["p_exact"] if "p_exact" in df.columns else [])
    pd.set_option("display.width", 220)
    print(df[cols].round(4).to_string(index=False))
    (out / "settings.json").write_text(json.dumps(vars(a), indent=2))


if __name__ == "__main__":
    main()
