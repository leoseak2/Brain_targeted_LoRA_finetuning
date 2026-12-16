"""Shared helpers for the token-probability analyses (Results; Supplementary Tables 7 and 8).

Reads the item-level output of questionnaire_logprob.py (logprob_items.csv). Nothing is re-scored here:
the expected score of each item ('score': expected rating for PHQ-8 and GAD-7, expected empathy points for
EQ-10), the four rating probabilities q0-q3 (renormalised over the valid ratings 0-3) and the valid mass
(summed probability of the four valid ratings) are taken as written by the scorer.

Conventions (as in the paper and rsa_logprob.py)
  readout        'lookahead' (primary); 'first_token' is the sensitivity readout
  validity       an item is scored only when its valid mass is >= 0.5
  unadapted-LLM  the 'base' condition (Llama-3.2-3B-Instruct without an adapter)
  change         adapted minus unadapted expected score, item by item
  profile        a map's expected scores across the items of one questionnaire
  inclusion      a map enters a profile analysis only if every item is scored and the profile varies
  similarity     brain: cosine between target maps; behaviour: Pearson r between item profiles
  Mantel test    Spearman correlation of the upper triangles, two-sided P from 10,000 permutations of
                 map labels (seed 0, maps in alphabetical order, add-one); exact P over all n! orders
                 when n <= 8. Identical to rsa_logprob.mantel (which is identical to rsa_analysis.mantel).
"""
from __future__ import annotations

import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

INSTRUMENTS = ("phq8", "gad7", "eq10")
N_ITEMS = {"phq8": 8, "gad7": 7, "eq10": 10}
INST_LABEL = {"phq8": "PHQ-8", "gad7": "GAD-7", "eq10": "EQ-10", "combined": "All three"}
MIN_MASS = 0.5
READOUT = "lookahead"
COMPOSITE = "combined_domains_map"
MAIN_MAPS = ["anxiety", "cognition", COMPOSITE, "depression", "language", "manipulation", "memory",
             "reward", "vision"]
NOT_TERM_MAPS = {"base", "scrambled", "scrambled_combined_domains_map"}


def leaf(name) -> str:
    s = str(name).replace("\\", "/").rstrip("/").split("/")[-1]
    return re.sub(r"^adapter_v2_", "", s)


def load_items(path, readout=READOUT, min_mass=MIN_MASS, finals_only=True) -> pd.DataFrame:
    """Item rows of one readout with columns map, step (NaN = final adapter), instrument, item, score,
    valid_mass, q0-q3. 'score' is set to NaN where the valid mass is below min_mass."""
    d = pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False)
    d = d[d["readout"] == readout].copy()
    d["step"] = pd.to_numeric(d["step"], errors="coerce")
    if finals_only:
        d = d[d["step"].isna()]
    d["map"] = d["map"].map(leaf)
    d["item"] = d["item"].astype(int)
    d["valid"] = d["valid_mass"] >= min_mass
    d.loc[~d["valid"], "score"] = np.nan
    dup = d.duplicated(["map", "step", "instrument", "item"])
    if dup.any():
        raise ValueError(f"{path}: {int(dup.sum())} duplicated map/step/item rows")
    return d[["map", "step", "instrument", "item", "score", "valid_mass", "q0", "q1", "q2", "q3"]]


def profile_table(d: pd.DataFrame, inst: str, step=None) -> pd.DataFrame:
    """map x item table of expected scores (NaN where not scored) for one instrument and one step
    (None = final adapters; the unadapted-LLM is included under 'base')."""
    g = d[d["instrument"] == inst]
    g = g[g["step"].isna() | (g["map"] == "base")] if step is None else \
        g[(g["step"] == step) | (g["map"] == "base")]
    return g.pivot_table(index="map", columns="item", values="score", aggfunc="first", dropna=False) \
            .reindex(columns=range(1, N_ITEMS[inst] + 1))


def eligible(prof: pd.DataFrame, maps) -> pd.DataFrame:
    """Rows of prof for maps with every item scored and a profile that varies (rsa_logprob.eligible)."""
    p = prof.reindex(index=[m for m in maps if m in prof.index])
    p = p[p.notna().all(axis=1)]
    return p[p.std(axis=1) > 0]


def combined(profs: dict, maps) -> pd.DataFrame:
    """25-item joint profile for maps eligible on all three questionnaires (rsa_logprob.combined)."""
    parts = [eligible(profs[i], maps).add_prefix(f"{i}_") for i in INSTRUMENTS]
    keep = sorted(set.intersection(*[set(p.index) for p in parts]))
    c = pd.concat([p.loc[keep] for p in parts], axis=1)
    return c[c.std(axis=1) > 0]


def profile_sets(d: pd.DataFrame, maps, step=None) -> dict:
    """{instrument or 'combined': eligible profile table}, maps in alphabetical order."""
    maps = sorted(maps)
    profs = {i: profile_table(d, i, step) for i in INSTRUMENTS}
    out = {i: eligible(profs[i], maps) for i in INSTRUMENTS}
    out["combined"] = combined(profs, maps)
    return out


def brain_cosine(path) -> pd.DataFrame:
    S = pd.read_csv(path, index_col=0)
    S.index = [leaf(x) for x in S.index]
    S.columns = [leaf(x) for x in S.columns]
    return S


# ---------------------------------------------------------------- RDMs and Mantel (= rsa_logprob.py)
def profile_rdm(P: np.ndarray) -> np.ndarray:
    """1 - Pearson r between rows."""
    C = P - P.mean(axis=1, keepdims=True)
    sd = C.std(axis=1, keepdims=True)
    sd[sd == 0] = 1e-12
    Z = C / sd
    D = 1.0 - np.clip((Z @ Z.T) / P.shape[1], -1.0, 1.0)
    np.fill_diagonal(D, 0.0)
    return D


def brain_rdm(S: pd.DataFrame, names) -> np.ndarray:
    D = 1.0 - S.loc[names, names].values.astype(float)
    np.fill_diagonal(D, 0.0)
    return D


def mantel(Db: np.ndarray, Dh: np.ndarray, n_perm=10000, seed=0, exact=True, return_null=False):
    """Spearman of upper triangles; null from permuting rows and columns of Db (rsa_logprob.mantel)."""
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
    out = dict(rho=r_obs, p=float((np.sum(np.abs(null) >= abs(r_obs)) + 1) / (n_perm + 1)), n_maps=n)
    if exact and n <= 8:
        allp = np.array([stat(np.array(q)) for q in itertools.permutations(range(n))])
        out["p_exact"] = float(np.mean(np.abs(allp) >= abs(r_obs) - 1e-12))
    if return_null:
        out["null"] = null
    return out


def partial_mantel(Db, Dh, Dz, n_perm=10000, seed=0):
    """Partial Mantel (rsa_logprob.partial_mantel): ranks of both RDMs residualised on the ranks of the
    control RDM; the brain RDM is permuted and the control stays with the behaviour."""
    n = Db.shape[0]
    iu = np.triu_indices(n, k=1)
    R = np.zeros((n, n))
    R[iu] = rankdata(Db[iu], method="average")
    R = R + R.T
    rz = rankdata(Dz[iu], method="average")
    A = np.column_stack([np.ones_like(rz), rz])
    Ap = np.linalg.pinv(A)
    ey = rankdata(Dh[iu], method="average")
    ey = ey - A @ (Ap @ ey)

    def stat(p):
        x = R[np.ix_(p, p)][iu]
        ex = x - A @ (Ap @ x)
        return float(ex @ ey / (np.linalg.norm(ex) * np.linalg.norm(ey)))

    r_obs = stat(np.arange(n))
    rng = np.random.default_rng(seed)
    null = np.array([stat(rng.permutation(n)) for _ in range(n_perm)])
    return dict(rho=r_obs, p=float((np.sum(np.abs(null) >= abs(r_obs)) + 1) / (n_perm + 1)), n_maps=n)


def brain_behaviour(S: pd.DataFrame, prof: pd.DataFrame, n_perm=10000, seed=0, return_null=False):
    names = sorted(prof.index)
    res = mantel(brain_rdm(S, names), profile_rdm(prof.loc[names].values.astype(float)), n_perm, seed,
                 return_null=return_null)
    res["maps"] = names
    return res


# ---------------------------------------------------------------- simple helpers
def spearman(x, y):
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def partial_spearman(x, y, covs):
    """Spearman of x and y after regressing the ranks of both on the ranks of each covariate."""
    rx, ry = rankdata(x), rankdata(y)
    Z = np.column_stack([np.ones(len(x))] + [rankdata(c) for c in covs])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def perm_p_corr(x, y, f, n_perm=10000, seed=0):
    """Two-sided permutation P for statistic f(x, y), permuting y across units."""
    rng = np.random.default_rng(seed)
    obs = f(x, y)
    null = np.array([f(x, y[rng.permutation(len(y))]) for _ in range(n_perm)])
    return obs, float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1))


def sign_test(changes):
    """Two-sided exact sign test on non-zero changes."""
    from scipy.stats import binomtest
    c = np.asarray(changes, float)
    c = c[np.isfinite(c) & (c != 0)]
    k = int((c > 0).sum())
    return k, len(c), float(binomtest(k, len(c), 0.5).pvalue) if len(c) else np.nan
