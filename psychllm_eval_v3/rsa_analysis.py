#!/usr/bin/env python
"""Relate fMRI target-map similarity to LoRA-induced symptom profiles (RSA).

Standalone. Imports nothing from psychllm_eval and modifies no existing file;
no clinical prompt, item wording, or scoring rule is touched.

The question
------------
Each LoRA adapter was trained to make the LLM's predicted brain response match
one fMRI target map. If that training worked in a graded way, then maps that
are spatially similar should induce similar symptom-endorsement profiles. This
script tests exactly that, as a second-order (RSA) comparison:

    brain RDM      pairwise distance between target maps        (n_maps x n_maps)
    behaviour RDM  pairwise distance between symptom profiles   (n_maps x n_maps)
    test           Spearman correlation of the off-diagonal cells,
                   p-value by Mantel permutation of map labels

Cosine vs RSA is not a choice between two methods. Cosine is the *metric* used
to build the brain RDM; RSA is the *framework* relating the two RDMs. Both are
used here.

Why Mantel and not a plain correlation
--------------------------------------
n_maps maps give n_maps*(n_maps-1)/2 pairwise cells, but only n_maps
independent units. Treating the cells as independent is the same
false-positive inflation as treating item replies as independent. The null
distribution here is built by permuting map labels,
which respects that. Note this also means power is governed by n_maps, not by
the number of cells: with ~13 maps only fairly large effects are detectable.
The observed value is reported against a split-half reliability ceiling so a
modest correlation can be read in context.

Brain-map handling is ported verbatim from brain_targeted_lora_v3.py
(fsaverage5 projection via vol_to_surf ball/radius 3, nan_to_num, sparsity
detection at 0.5, mask-restricted or global z-scoring) so the vectors compared
here are the vectors the training loss actually saw. The scrambled control has
no .nii.gz: it is rebuilt by permuting combined_all_map within its mask with
seed 42, matching make_scrambled_map.

Usage
-----
    python rsa_analysis.py \
        --long  /mnt/g/Lora_psychLLM/runs/2026-08-04/tables/long_scores.csv \
        --maps-dir /home/lseak/Projects/psycLLM \
        --instruments phq8 gad7 \
        --out /mnt/g/Lora_psychLLM/runs/2026-08-04/rsa

Surface projection is slow, so it is cached under --cache-dir as .npz and
reused on later runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 130,
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
})

# Must match brain_targeted_lora_v3.Config.sparsity_threshold.
SPARSITY_THRESHOLD = 0.5
SCRAMBLE_SEED = 42
SCRAMBLE_REFERENCE = "combined_all_map"

# Map names as they appear in brain_targeted_lora_v3.Config.target_maps.
# 'depression' is commented out in the v3 config; included here so that if you
# re-enable it the join still works.
DEFAULT_MAP_NAMES = (
    "depression", "alzheimer", "anxiety", "cognition", "intelligence",
    "language", "manipulation", "memory", "parkinson", "reward",
    "selfregulation", "vision", "combined_domains_map", "combined_all_map",
    "scrambled",
)
COMPOSITE_MAPS = ("combined_domains_map", "combined_all_map")


# ===========================================================================
# Brain side: load target maps exactly as training did
# ===========================================================================

def load_target_map(nii_path, sparsity_threshold: float = SPARSITY_THRESHOLD):
    """Port of brain_targeted_lora_v3.load_target_map, returning numpy.

    Kept step-for-step identical (projection kind/radius, nan handling,
    sparsity test before z-scoring, mask-restricted z-scoring) so the vector
    is the one the training loss compared against.
    """
    import nibabel as nib
    from nilearn import datasets, surface

    img = nib.load(str(nii_path))
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    left = surface.vol_to_surf(img, fs.pial_left, kind="ball", radius=3)
    right = surface.vol_to_surf(img, fs.pial_right, kind="ball", radius=3)
    pattern = np.concatenate([left, right], axis=0)
    pattern = np.nan_to_num(pattern, nan=0.0)

    n_zero = np.sum(np.abs(pattern) < 1e-6)
    sparsity = n_zero / len(pattern)
    is_sparse = sparsity > sparsity_threshold

    if is_sparse:
        mask = np.abs(pattern) > 1e-6
        nonzero_vals = pattern[mask]
        pattern[mask] = (nonzero_vals - nonzero_vals.mean()) / (nonzero_vals.std() + 1e-8)
    else:
        mask = np.ones_like(pattern, dtype=bool)
        pattern = (pattern - pattern.mean()) / (pattern.std() + 1e-8)

    return pattern.astype(np.float64), mask.astype(bool), bool(is_sparse)


def make_scrambled_map(reference_map: np.ndarray, reference_mask: np.ndarray,
                       seed: int = SCRAMBLE_SEED) -> np.ndarray:
    """Port of brain_targeted_lora_v3.make_scrambled_map.

    torch is used deliberately: the permutation must be the *same* one the
    training script drew, and numpy's RNG would give a different one.
    """
    try:
        import torch
    except ImportError:
        raise SystemExit(
            "torch is required to rebuild the scrambled control, because the "
            "permutation must be the exact one torch drew during training "
            "(numpy's RNG would give a different one). Either activate the "
            "training env, or drop it: --map-names <names without 'scrambled'>."
        )

    g = torch.Generator().manual_seed(seed)
    ref = torch.tensor(reference_map, dtype=torch.float32)
    m = torch.tensor(reference_mask, dtype=torch.bool)
    scrambled = ref.clone()
    if m.sum() < len(m):
        active_values = ref[m].clone()
        perm = torch.randperm(len(active_values), generator=g)
        scrambled[m] = active_values[perm]
    else:
        perm = torch.randperm(scrambled.numel(), generator=g)
        scrambled = scrambled[perm]
    return scrambled.numpy().astype(np.float64)


def load_all_maps(maps_dir: Path, names, cache_dir: Path | None,
                  verbose: bool = True) -> dict:
    """Return {name: dict(pattern, mask, is_sparse)} for every map found.

    Missing .nii.gz files are skipped with a warning rather than raising, so a
    partial map set still analyses. 'scrambled' is rebuilt, never loaded.
    """
    out: dict[str, dict] = {}
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    for name in names:
        if name == "scrambled":
            continue
        cache = (cache_dir / f"{name}_fs5.npz") if cache_dir else None
        if cache and cache.exists():
            z = np.load(cache)
            out[name] = dict(pattern=z["pattern"], mask=z["mask"].astype(bool),
                             is_sparse=bool(z["is_sparse"]))
            if verbose:
                print(f"  [cache] {name}")
            continue
        path = Path(maps_dir) / f"{name}.nii.gz"
        if not path.exists():
            if verbose:
                print(f"  [skip ] {name}: {path} not found")
            continue
        pattern, mask, is_sparse = load_target_map(path)
        out[name] = dict(pattern=pattern, mask=mask, is_sparse=is_sparse)
        if cache:
            np.savez_compressed(cache, pattern=pattern, mask=mask,
                                is_sparse=is_sparse)
        if verbose:
            print(f"  [load ] {name}: {'sparse' if is_sparse else 'dense'}, "
                  f"{int(mask.sum())}/{len(mask)} active vertices")

    if "scrambled" in names:
        if SCRAMBLE_REFERENCE not in out:
            print(f"  [skip ] scrambled: reference '{SCRAMBLE_REFERENCE}' "
                  f"unavailable, cannot rebuild")
        else:
            ref = out[SCRAMBLE_REFERENCE]
            out["scrambled"] = dict(
                pattern=make_scrambled_map(ref["pattern"], ref["mask"]),
                mask=ref["mask"].copy(),
                is_sparse=ref["is_sparse"],
            )
            print(f"  [build] scrambled: permutation of {SCRAMBLE_REFERENCE} "
                  f"(seed {SCRAMBLE_SEED})")
    return out


def brain_vectors(maps: dict, mask_mode: str) -> tuple[list[str], np.ndarray]:
    """Build the map x vertex matrix used for the brain RDM.

    mask_mode:
      as-trained   pattern zeroed outside its own mask. This is the effective
                   target the loss saw, and the default.
      intersection restrict every map to vertices active in ALL maps, then
                   re-z-score. Removes the 'different support' artefact but can
                   leave few vertices if any map is very sparse.
      union        all 20484 vertices as-is (zeros count as data).
    """
    names = sorted(maps)
    P = np.vstack([maps[n]["pattern"] for n in names])
    M = np.vstack([maps[n]["mask"] for n in names])

    if mask_mode == "as-trained":
        X = P * M
    elif mask_mode == "union":
        X = P.copy()
    elif mask_mode == "intersection":
        keep = M.all(axis=0)
        if keep.sum() < 100:
            raise SystemExit(
                f"intersection mask has only {int(keep.sum())} vertices; "
                "use --mask-mode as-trained")
        X = P[:, keep]
        X = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-8)
    else:
        raise SystemExit(f"unknown --mask-mode {mask_mode}")
    return names, X


def cosine_similarity_matrix(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1e-12
    Xn = X / norms
    S = Xn @ Xn.T
    return np.clip(S, -1.0, 1.0)


# ===========================================================================
# Behaviour side
# ===========================================================================

def load_long(path: Path, instrument: str, drop_flagged: bool,
              temperature: float | None):
    """Load a long per-item CSV."""
    df = pd.read_csv(path)
    inst_col = "instrument_key" if "instrument_key" in df.columns else "instrument"
    df = df[df[inst_col].astype(str) == instrument].copy()
    if df.empty:
        raise SystemExit(f"No rows for instrument={instrument} in {path}")

    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    if drop_flagged and "flag" in df.columns:
        df = df[df["flag"].fillna("") == ""]
    n_before = len(df)
    df = df.dropna(subset=["score"])
    n_drop = n_before - len(df)

    if "temperature" not in df.columns:
        df["temperature"] = 0.0
    if "rep" not in df.columns:
        df["rep"] = 0
    if temperature is not None:
        df = df[np.isclose(df["temperature"].astype(float), temperature)].copy()
        if df.empty:
            raise SystemExit(f"No rows at temperature={temperature}")

    if "adapter" in df.columns:
        cond = df["adapter"].astype(str)
    else:
        cond = df["map"].astype(str)
    df["admin"] = (cond + "|t" + df["temperature"].astype(str)
                   + "|r" + df["rep"].astype(str))
    df["map_raw"] = df["map"].astype(str)
    df["item"] = df["item"].astype(int)
    return df, n_drop


def normalise_map_name(raw: str, known) -> str | None:
    """Join a CSV 'map' string onto a target-map key.

    Handles 'adapter_v2_anxiety', 'adapter_v2_anxiety/anxiety', bare 'anxiety'.
    Longest match wins so combined_all_map is not swallowed by a shorter key.
    """
    s = str(raw).replace("\\", "/")
    parts = [p for p in s.split("/") if p] + [s]
    for p in parts:
        q = p[len("adapter_v2_"):] if p.startswith("adapter_v2_") else p
        if q in known:
            return q
    hits = [k for k in known if k in s]
    if hits:
        return max(hits, key=len)
    return None


def behaviour_profiles(df: pd.DataFrame, known_maps) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean item profile per map, plus the join table for inspection.

    Rows are maps, columns are items. Averaging is over administrations, so a
    map's profile is its expected item-endorsement pattern.
    """
    df = df.copy()
    df["map_key"] = df["map_raw"].map(lambda r: normalise_map_name(r, known_maps))
    join = (df.groupby(["map_raw", "map_key"], dropna=False)["admin"]
              .nunique().reset_index()
              .rename(columns={"admin": "n_administrations"}))
    keep = df[df["map_key"].notna()]
    prof = (keep.groupby(["map_key", "item"])["score"].mean()
                .unstack("item").sort_index())
    return prof, join


def profile_rdm(prof: np.ndarray, metric: str) -> np.ndarray:
    """Distance between symptom profiles.

    correlation  1 - Pearson r across items. Sensitive to profile SHAPE and
                 blind to overall severity. This is the RSA-appropriate default:
                 the severity question is answered by the score-change analyses.
    euclidean    sensitive to shape and level together.
    cosine       1 - cosine, level-sensitive but scale-free.
    """
    n = prof.shape[0]
    D = np.zeros((n, n))
    if metric == "correlation":
        C = prof - prof.mean(axis=1, keepdims=True)
        sd = C.std(axis=1, keepdims=True)
        sd[sd == 0] = 1e-12
        Z = C / sd
        R = (Z @ Z.T) / prof.shape[1]
        D = 1.0 - np.clip(R, -1.0, 1.0)
    elif metric == "euclidean":
        for i in range(n):
            D[i] = np.linalg.norm(prof - prof[i], axis=1)
    elif metric == "cosine":
        D = 1.0 - cosine_similarity_matrix(prof)
    else:
        raise SystemExit(f"unknown --behav-metric {metric}")
    np.fill_diagonal(D, 0.0)
    return D


# ===========================================================================
# Statistics
# ===========================================================================

def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average-rank transform (ties handled), so Spearman = Pearson on ranks."""
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(1, len(a) + 1, dtype=float)
    # average tied ranks
    sa = a[order]
    i = 0
    while i < len(sa):
        j = i
        while j + 1 < len(sa) and sa[j + 1] == sa[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    xc, yc = x - x.mean(), y - y.mean()
    d = np.linalg.norm(xc) * np.linalg.norm(yc)
    return float(xc @ yc / d) if d > 0 else float("nan")


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return _pearson(_rankdata(x), _rankdata(y))


def upper(D: np.ndarray) -> np.ndarray:
    iu = np.triu_indices_from(D, k=1)
    return D[iu]


def mantel(Dx: np.ndarray, Dy: np.ndarray, n_perm: int = 10000,
           seed: int = 0, control: np.ndarray | None = None) -> dict:
    """Mantel (or partial Mantel) test, two-sided.

    The exchangeable unit is the map, so the null is built by jointly permuting
    rows and columns of Dx. Permuting the pairwise cells directly would be
    wrong: it would treat the n*(n-1)/2 cells as independent.
    """
    rng = np.random.default_rng(seed)
    n = Dx.shape[0]
    y = upper(Dy)

    def stat(Dxp):
        x = upper(Dxp)
        if control is None:
            return spearman(x, y)
        # partial: residualise both on the control RDM, then correlate
        z = upper(control)
        rx, ry, rz = _rankdata(x), _rankdata(y), _rankdata(z)
        A = np.column_stack([np.ones_like(rz), rz])
        bx, *_ = np.linalg.lstsq(A, rx, rcond=None)
        by, *_ = np.linalg.lstsq(A, ry, rcond=None)
        return _pearson(rx - A @ bx, ry - A @ by)

    r_obs = stat(Dx)
    null = np.empty(n_perm)
    for k in range(n_perm):
        p = rng.permutation(n)
        null[k] = stat(Dx[np.ix_(p, p)])
    p_val = (np.sum(np.abs(null) >= abs(r_obs)) + 1) / (n_perm + 1)
    return dict(r=r_obs, p=float(p_val), null=null, n_maps=n,
                n_pairs=len(y))


def reliability_ceiling(df: pd.DataFrame, known_maps, map_order,
                        metric: str, n_split: int = 200,
                        seed: int = 0) -> float:
    """Split-half reliability of the behaviour RDM, Spearman-Brown corrected.

    This is the practical upper bound on the Mantel r: no brain RDM can
    correlate with the behaviour RDM more strongly than the behaviour RDM
    correlates with itself. A modest observed r against a low ceiling means
    something quite different from the same r against a high one.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["map_key"] = df["map_raw"].map(lambda r: normalise_map_name(r, known_maps))
    df = df[df["map_key"].isin(map_order)]
    admins_by_map = {m: g["admin"].unique()
                     for m, g in df.groupby("map_key")}
    if min(len(v) for v in admins_by_map.values()) < 4:
        return float("nan")

    rs = []
    for _ in range(n_split):
        halves = [[], []]
        for m, adm in admins_by_map.items():
            a = rng.permutation(adm)
            halves[0].extend(a[: len(a) // 2])
            halves[1].extend(a[len(a) // 2:])
        Ds = []
        ok = True
        for h in halves:
            sub = df[df["admin"].isin(set(h))]
            prof = (sub.groupby(["map_key", "item"])["score"].mean()
                       .unstack("item").reindex(map_order))
            if prof.isna().any().any():
                ok = False
                break
            Ds.append(profile_rdm(prof.values, metric))
        if not ok:
            continue
        rs.append(spearman(upper(Ds[0]), upper(Ds[1])))
    if not rs:
        return float("nan")
    r = float(np.nanmean(rs))
    return (2 * r) / (1 + r) if r > -1 else float("nan")   # Spearman-Brown


def classical_mds(D: np.ndarray, k: int = 2) -> np.ndarray:
    """Classical (Torgerson) MDS via double-centring. No sklearn needed."""
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    w, V = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:k]
    w = np.clip(w[idx], 0, None)
    return V[:, idx] * np.sqrt(w)


def procrustes_align(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Rotate/reflect/scale B onto A so the two embeddings are visually
    comparable. Purely cosmetic; affects no statistic."""
    Ac = A - A.mean(0)
    Bc = B - B.mean(0)
    U, s, Vt = np.linalg.svd(Bc.T @ Ac)
    R = U @ Vt
    scale = s.sum() / (np.sum(Bc ** 2) + 1e-12)
    return Bc @ R * scale + A.mean(0)


# ===========================================================================
# Plots
# ===========================================================================

def _safe(s) -> str:
    return "".join(c if c.isalnum() else "-" for c in str(s))


def plot_rdms(names, Dbrain, Dbehav, inst, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(4.6 + 0.32 * len(names) * 2, 
                                            3.2 + 0.28 * len(names)))
    for ax, D, title, cmap in (
        (axes[0], Dbrain, "Brain RDM (1 - cosine)", "viridis"),
        (axes[1], Dbehav, f"Behaviour RDM ({inst})", "magma"),
    ):
        im = ax.imshow(D, cmap=cmap)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=90, fontsize=7)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=7)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    p = out / f"rdms_{_safe(inst)}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def _rank_percentile(D: np.ndarray) -> np.ndarray:
    """Rank-transform the off-diagonal cells to 0-1 percentiles.

    This is the standard RSA display: Spearman is computed on ranks, so
    showing ranks makes the figure depict the quantity actually tested, and
    puts two RDMs with very different units on one common scale.
    """
    n = D.shape[0]
    iu = np.triu_indices(n, k=1)
    r = _rankdata(D[iu])
    r = (r - 1) / max(len(r) - 1, 1)
    out = np.zeros_like(D, dtype=float)
    out[iu] = r
    out = out + out.T
    return out


def _cluster_order(D: np.ndarray, names) -> list[int]:
    """Leaf order from average-linkage clustering of the brain RDM, so similar
    maps sit adjacent and block structure becomes visible. Falls back to a 1-D
    MDS ordering if scipy is unavailable."""
    try:
        from scipy.cluster.hierarchy import linkage, leaves_list
        from scipy.spatial.distance import squareform
        Z = linkage(squareform(D, checks=False), method="average")
        return list(leaves_list(Z)), Z
    except Exception:
        return list(np.argsort(classical_mds(D, k=1)[:, 0])), None


def plot_rsa_panel(names, Dbrain, Dbehav, res, inst, ceiling, out: Path) -> Path:
    """The conventional RSA figure: dendrogram, then both RDMs rank-transformed
    onto a shared 0-1 scale in a shared cluster order, then their disagreement.

    Reading it: the two middle panels should look alike if the hypothesis holds.
    The right panel shows signed disagreement, so red cells are map pairs that
    are closer in the brain than their symptom profiles imply, and blue the
    reverse. Those cells are where the mapping breaks down.
    """
    order, Z = _cluster_order(Dbrain, names)
    nm = [names[i] for i in order]
    Rb = _rank_percentile(Dbrain)[np.ix_(order, order)]
    Rh = _rank_percentile(Dbehav)[np.ix_(order, order)]
    diff = Rb - Rh

    n = len(nm)
    fig = plt.figure(figsize=(3.2 + 0.42 * n * 3, 1.6 + 0.42 * n))
    gs = fig.add_gridspec(1, 4, width_ratios=[0.5, 1, 1, 1], wspace=0.45)

    ax0 = fig.add_subplot(gs[0, 0])
    if Z is not None:
        from scipy.cluster.hierarchy import dendrogram
        dendrogram(Z, orientation="left", no_labels=True, ax=ax0,
                   color_threshold=0, above_threshold_color="#555555")
        ax0.invert_yaxis()
    ax0.set_xticks([]); ax0.set_yticks([])
    for sp in ax0.spines.values():
        sp.set_visible(False)
    ax0.set_title("brain\nclustering", fontsize=8)

    for k, (M, title, cmap, vlim) in enumerate((
        (Rb, "Brain RDM (rank)", "viridis", (0, 1)),
        (Rh, f"Behaviour RDM (rank)\n{inst}", "viridis", (0, 1)),
        (diff, "Brain - behaviour\n(rank disagreement)", "RdBu_r", (-1, 1)),
    )):
        ax = fig.add_subplot(gs[0, k + 1])
        im = ax.imshow(M, cmap=cmap, vmin=vlim[0], vmax=vlim[1])
        ax.set_xticks(range(n)); ax.set_xticklabels(nm, rotation=90, fontsize=7)
        ax.set_yticks(range(n))
        ax.set_yticklabels(nm if k == 0 else [""] * n, fontsize=7)
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ceil_txt = "" if not np.isfinite(ceiling) else f"   noise ceiling {ceiling:.2f}"
    fig.suptitle(f"RSA: {inst}   Spearman rho = {res['r']:+.3f}, p = {res['p']:.4f}"
                 f"   ({res['n_maps']} maps){ceil_txt}",
                 fontweight="bold", y=1.02)
    p = out / f"rsa_panel_{_safe(inst)}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_scatter(names, Dbrain, Dbehav, res, inst, ceiling, out: Path) -> Path:
    x, y = upper(Dbrain), upper(Dbehav)
    iu = np.triu_indices_from(Dbrain, k=1)
    labels = [f"{names[i]}|{names[j]}" for i, j in zip(*iu)]

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.scatter(x, y, s=26, color="#336699", alpha=0.75, zorder=3,
               edgecolor="white", linewidth=0.4)
    if len(x) > 2:
        b = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, np.polyval(b, xs), ls="--", color="grey", lw=1.2)
    # label the most extreme pairs only, else it is unreadable
    resid = np.abs(y - np.polyval(np.polyfit(x, y, 1), x)) if len(x) > 2 else np.zeros_like(y)
    for k in np.argsort(resid)[-5:]:
        ax.annotate(labels[k], (x[k], y[k]), fontsize=6,
                    xytext=(3, 3), textcoords="offset points")
    ceil_txt = "" if not np.isfinite(ceiling) else f"\nnoise ceiling = {ceiling:.2f}"
    ax.set_xlabel("Brain distance  (1 - cosine)")
    ax.set_ylabel(f"Behaviour distance  ({inst})")
    ax.set_title(f"{inst}: Mantel rho = {res['r']:+.3f}, p = {res['p']:.4f}"
                 f"  ({res['n_maps']} maps, {res['n_pairs']} pairs){ceil_txt}")
    fig.tight_layout()
    p = out / f"scatter_{_safe(inst)}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_null(res, inst, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.hist(res["null"], bins=50, color="#bbbbbb", edgecolor="white")
    ax.axvline(res["r"], color="#cc3311", lw=2,
               label=f"observed rho = {res['r']:+.3f}\np = {res['p']:.4f}")
    ax.set_xlabel("Mantel rho under label permutation")
    ax.set_ylabel("count")
    ax.set_title(f"{inst}: permutation null")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    p = out / f"null_{_safe(inst)}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_embeddings(names, Dbrain, Dbehav, inst, out: Path) -> Path:
    A = classical_mds(Dbrain)
    B = procrustes_align(A, classical_mds(Dbehav))
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    for i, n in enumerate(names):
        ax.annotate("", xy=B[i], xytext=A[i],
                    arrowprops=dict(arrowstyle="->", color="#cccccc", lw=0.9))
        ax.scatter(*A[i], s=44, color="#336699", zorder=3)
        ax.scatter(*B[i], s=44, color="#cc7711", marker="s", zorder=3)
        ax.annotate(n, A[i], fontsize=6.5, xytext=(4, 4),
                    textcoords="offset points")
    ax.scatter([], [], color="#336699", label="brain (MDS)")
    ax.scatter([], [], color="#cc7711", marker="s", label="behaviour (aligned)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"{inst}: map positions in brain vs behaviour space\n"
                 "(short arrows = the two spaces agree for that map)")
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    p = out / f"embedding_{_safe(inst)}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_subset_summary(rows, out: Path) -> Path | None:
    if not rows:
        return None
    df = pd.DataFrame(rows)
    insts = sorted(df["instrument"].unique())
    subsets = list(dict.fromkeys(df["subset"]))
    x = np.arange(len(subsets))
    width = 0.8 / max(len(insts), 1)
    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(subsets)), 4.0))
    cmap = plt.get_cmap("tab10")
    for j, inst in enumerate(insts):
        sub = df[df["instrument"] == inst].set_index("subset").reindex(subsets)
        bars = ax.bar(x + j * width, sub["mantel_r"].values, width,
                      label=inst, color=cmap(j))
        for b, p in zip(bars, sub["mantel_p"].values):
            if np.isfinite(p):
                ax.text(b.get_x() + b.get_width() / 2,
                        b.get_height() + (0.02 if b.get_height() >= 0 else -0.06),
                        f"p={p:.3f}", ha="center", fontsize=6.5)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x + width * (len(insts) - 1) / 2)
    ax.set_xticklabels(subsets, rotation=15, ha="right")
    ax.set_ylabel("Mantel rho")
    ax.set_title("Brain-behaviour RSA across map subsets")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    p = out / "subset_summary.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


# ===========================================================================
# Driver
# ===========================================================================

def subsets_for(names) -> dict:
    """Map subsets to analyse. The composite maps are built from the others and
    scrambled is a permutation of combined_all_map, so they are not independent
    nodes; 'targets_only' is the strong test of a graded relationship."""
    s = set(names)
    out = {"all_maps": list(names)}
    if "scrambled" in s:
        out["no_scrambled"] = [n for n in names if n != "scrambled"]
    if s & set(COMPOSITE_MAPS):
        out["targets_only"] = [n for n in names
                               if n != "scrambled" and n not in COMPOSITE_MAPS]
    return {k: v for k, v in out.items() if len(v) >= 5}


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--long", required=True,
                   help="Long per-item CSV (tables/long_scores.csv or "
                        "quick_number_check/per_response.csv).")
    p.add_argument("--maps-dir", default="/home/lseak/Projects/psycLLM",
                   help="Directory holding the <name>.nii.gz target maps.")
    p.add_argument("--instruments", nargs="+", default=["phq8", "gad7"],
                   help="Instrument keys; one RDM and one test per instrument.")
    p.add_argument("--out", default="rsa_out", help="Output directory.")
    p.add_argument("--cache-dir", default=None,
                   help="Where to cache fsaverage5 projections "
                        "(default: <out>/surf_cache).")
    p.add_argument("--map-names", nargs="+", default=list(DEFAULT_MAP_NAMES))
    p.add_argument("--mask-mode", choices=["as-trained", "intersection", "union"],
                   default="as-trained")
    p.add_argument("--behav-metric",
                   choices=["correlation", "euclidean", "cosine"],
                   default="correlation")
    p.add_argument("--temperature", type=float, default=None,
                   help="Restrict to one patient temperature (default: pool).")
    p.add_argument("--drop-flagged", action="store_true")
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--partial-size", action="store_true",
                   help="Partial Mantel controlling for difference in map "
                        "extent (log active-vertex count). Guards against a "
                        "result driven by big maps behaving alike.")
    p.add_argument("--no-ceiling", action="store_true",
                   help="Skip the split-half reliability ceiling (faster).")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache_dir) if args.cache_dir else out / "surf_cache"

    print("=" * 76)
    print("BRAIN-BEHAVIOUR RSA")
    print(f"  long CSV   : {args.long}")
    print(f"  maps dir   : {args.maps_dir}")
    print(f"  mask mode  : {args.mask_mode}   behaviour metric: {args.behav_metric}")
    print("=" * 76)

    print("\n[1] target maps")
    maps = load_all_maps(Path(args.maps_dir), args.map_names, cache)
    if len(maps) < 5:
        sys.exit(f"only {len(maps)} maps loaded; need at least 5 for RSA")

    all_names, X = brain_vectors(maps, args.mask_mode)
    S = cosine_similarity_matrix(X)
    Dbrain_full = 1.0 - S
    np.fill_diagonal(Dbrain_full, 0.0)
    pd.DataFrame(S, index=all_names, columns=all_names).to_csv(
        out / "brain_cosine_similarity.csv")

    extent = np.array([np.log10(maps[n]["mask"].sum() + 1) for n in all_names])
    Dsize_full = np.abs(extent[:, None] - extent[None, :])

    results, produced = [], []

    for inst in args.instruments:
        print(f"\n[2] instrument: {inst}")
        df, n_drop = load_long(Path(args.long), inst, args.drop_flagged,
                               args.temperature)
        prof_df, join = behaviour_profiles(df, set(all_names))
        join.to_csv(out / f"map_join_{_safe(inst)}.csv", index=False)

        unmatched = join[join["map_key"].isna()]["map_raw"].tolist()
        if unmatched:
            print(f"    unmatched CSV maps (excluded): {unmatched}")
        present = [n for n in all_names if n in prof_df.index]
        missing = [n for n in all_names if n not in prof_df.index]
        if missing:
            print(f"    maps with no behavioural data: {missing}")
        if len(present) < 5:
            print(f"    only {len(present)} maps joined; skipping {inst}")
            continue
        print(f"    {len(df):,} item responses ({n_drop} dropped), "
              f"{df['admin'].nunique():,} administrations, {len(present)} maps")

        prof_df = prof_df.loc[present]
        prof_df.to_csv(out / f"behaviour_profiles_{_safe(inst)}.csv")

        for subset_name, subset in subsets_for(present).items():
            idx = [all_names.index(n) for n in subset]
            Db = Dbrain_full[np.ix_(idx, idx)]
            Dz = Dsize_full[np.ix_(idx, idx)] if args.partial_size else None
            Dh = profile_rdm(prof_df.loc[subset].values, args.behav_metric)

            res = mantel(Db, Dh, n_perm=args.n_perm, seed=args.seed, control=Dz)
            ceiling = float("nan")
            if not args.no_ceiling:
                ceiling = reliability_ceiling(df, set(all_names), subset,
                                              args.behav_metric, seed=args.seed)

            at_floor = res["p"] <= 1.0 / (args.n_perm + 1) + 1e-12
            print(f"    {subset_name:<14} rho={res['r']:+.3f}  p={res['p']:.4f}"
                  + ("*" if at_floor else " ")
                  + f"  ({res['n_maps']} maps, {res['n_pairs']} pairs)"
                  + (f"  ceiling={ceiling:.2f}" if np.isfinite(ceiling) else ""))
            if at_floor:
                print(f"                   * at the permutation floor "
                      f"(1/{args.n_perm + 1}); raise --n-perm to resolve further")

            results.append(dict(instrument=inst, subset=subset_name,
                                n_maps=res["n_maps"], n_pairs=res["n_pairs"],
                                mantel_r=res["r"], mantel_p=res["p"],
                                noise_ceiling=ceiling,
                                partial_size=bool(args.partial_size),
                                maps=";".join(subset)))

            if subset_name == "all_maps":
                produced += [
                    plot_rsa_panel(subset, Db, Dh, res, inst, ceiling, out),
                    plot_rdms(subset, Db, Dh, inst, out),
                    plot_scatter(subset, Db, Dh, res, inst, ceiling, out),
                    plot_null(res, inst, out),
                    plot_embeddings(subset, Db, Dh, inst, out),
                ]
                pd.DataFrame(Dh, index=subset, columns=subset).to_csv(
                    out / f"behaviour_rdm_{_safe(inst)}.csv")

    if not results:
        sys.exit("no instrument produced a usable join; check map_join_*.csv")

    res_df = pd.DataFrame(results)
    # Bonferroni across the primary (all_maps) test, one per instrument.
    primary = res_df["subset"] == "all_maps"
    res_df.loc[primary, "p_bonferroni"] = (
        res_df.loc[primary, "mantel_p"] * primary.sum()).clip(upper=1.0)
    res_df.to_csv(out / "rsa_results.csv", index=False)

    s = plot_subset_summary(results, out)
    if s:
        produced.append(s)

    print("\n[done]")
    print(f"  results : {out / 'rsa_results.csv'}")
    for p in produced:
        print(f"  plot    : {p}")
    print("\nRead the 'targets_only' row as the strong test: it asks whether "
          "graded\nanatomical similarity among real maps predicts graded symptom "
          "similarity.\n'all_maps' can be significant purely because scrambled "
          "and the composites\nsit apart from everything in both spaces.")


if __name__ == "__main__":
    main()
