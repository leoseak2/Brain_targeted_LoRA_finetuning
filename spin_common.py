"""Shared pieces of the spin test (rotation control).

The question: does the brain-behaviour correspondence depend on WHERE on the cortex each map's pattern lies, or
would any set of smooth targets with the same pairwise similarities produce it, simply because they pass through
the same encoder and the same optimisation?

The control: every map is rotated on the fsaverage5 sphere by ONE common rotation (Alexander-Bloch et al., 2018;
the right hemisphere gets the mirror-image rotation). Rotating all maps together keeps, for every map, its spatial
smoothness and value distribution, and keeps the similarity between every pair of maps (so the brain dissimilarity
matrix is unchanged), but moves each pattern to the wrong anatomy. Adapters are then trained and evaluated exactly
as for the real maps. If the correspondence survives rotation, it reflects target geometry, not anatomy.

surface_pattern() is a numpy copy of brain_targeted_lora_v3.load_target_map, so the analysis can run without torch
or the GPU stack; spin_rotation.py checks the copy against the original when that module can be imported.
"""
from __future__ import annotations

import numpy as np

N_HEMI = 10242          # fsaverage5 vertices per hemisphere; the v3 pattern is [left, right]


def surface_pattern(nii_path, sparsity_threshold=0.5):
    """As brain_targeted_lora_v3.load_target_map, returned as numpy (pattern, mask, is_sparse)."""
    import nibabel as nib
    from nilearn import datasets, surface
    img = nib.load(str(nii_path))
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    left = surface.vol_to_surf(img, fs.pial_left, kind="ball", radius=3)
    right = surface.vol_to_surf(img, fs.pial_right, kind="ball", radius=3)
    pattern = np.nan_to_num(np.concatenate([left, right], axis=0), nan=0.0)
    is_sparse = np.mean(np.abs(pattern) < 1e-6) > sparsity_threshold
    if is_sparse:
        mask = np.abs(pattern) > 1e-6
        v = pattern[mask]
        pattern[mask] = (v - v.mean()) / (v.std() + 1e-8)
    else:
        mask = np.ones_like(pattern, dtype=bool)
        pattern = (pattern - pattern.mean()) / (pattern.std() + 1e-8)
    return pattern.astype(np.float64), mask, bool(is_sparse)


def sphere_coords():
    """Unit-sphere coordinates of the fsaverage5 vertices, left and right, in the order v3 uses."""
    from nilearn import datasets, surface
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    out = []
    for hemi in ("left", "right"):
        xyz = np.asarray(surface.load_surf_mesh(fs[f"sphere_{hemi}"])[0], float)
        xyz = xyz - xyz.mean(0)
        out.append(xyz / np.linalg.norm(xyz, axis=1, keepdims=True))
    assert len(out[0]) == len(out[1]) == N_HEMI
    return out


def random_rotation(rng):
    """Uniform random 3-D rotation matrix (QR of a Gaussian matrix with sign correction)."""
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def spin_index(rot, coords):
    """Index such that spun = pattern[index]: each vertex takes the value of the vertex nearest to where the
    rotation came from (R^-1 x). Right hemisphere: the rotation mirrored across the midline (x -> -x)."""
    from scipy.spatial import cKDTree
    F = np.diag([-1.0, 1.0, 1.0])
    idx = []
    for h, (xyz, R) in enumerate(zip(coords, (rot, F @ rot @ F))):
        src = xyz @ R                      # rows: R^T x_i, i.e. R^-1 x_i
        idx.append(cKDTree(xyz).query(src)[1] + h * N_HEMI)
    return np.concatenate(idx).astype(np.int64)


def apply_spin(pattern, mask, index, is_sparse):
    """Rotate one v3 pattern and re-standardise it exactly as v3 does for that map type."""
    p, m = np.asarray(pattern, float)[index].copy(), np.asarray(mask, bool)[index].copy()
    if is_sparse:
        v = p[m]
        p[m] = (v - v.mean()) / (v.std() + 1e-8)
        p[~m] = 0.0
    else:
        p = (p - p.mean()) / (p.std() + 1e-8)
    return p, m


def cosine_matrix(P):
    U = P / np.linalg.norm(P, axis=1, keepdims=True)
    return U @ U.T
