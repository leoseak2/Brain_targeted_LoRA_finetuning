#!/usr/bin/env python
"""Choose the common rotation for the spin test and write its vertex index (CPU, a few minutes).

Rule, fixed before any training: among --n-candidates random rotations (seeds 0..N-1), take the one that minimises
the mean absolute correlation between each map and its own rotated version, so the rotated maps share as little
as possible with the originals. The report also shows that rotation leaves the brain similarity structure intact.

    python spin_rotation.py --nii-dir maps_cogat/nii --terms maps_cogat/final_terms.txt --out spin_out

Writes spin_out/spin_index.npy (vertex index used by train_shard_spin.py), spin_out/patterns.npz (original
surface patterns, reused by analyse_spin.py) and spin_out/spin_choice.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from spin_common import apply_spin, cosine_matrix, random_rotation, sphere_coords, spin_index, surface_pattern


def safe_name(term):
    return "".join(c if c.isalnum() else "_" for c in term).strip("_")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--nii-dir", required=True)
    p.add_argument("--terms", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-candidates", type=int, default=100)
    p.add_argument("--check-v3", action="store_true",
                   help="compare surface_pattern with brain_targeted_lora_v3.load_target_map on 3 maps")
    a = p.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    names = [safe_name(t) for t in open(a.terms) if t.strip()]
    names = [n for n in names if (Path(a.nii_dir) / f"{n}.nii.gz").exists()]
    cache = out / "patterns.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        assert list(z["names"]) == names, "patterns.npz was built from a different term list; delete it"
        P, sparse = z["P"], z["sparse"]
    else:
        rows, sparse = [], []
        for i, n in enumerate(names):
            pat, mask, sp = surface_pattern(Path(a.nii_dir) / f"{n}.nii.gz")
            rows.append(pat); sparse.append(sp)
            if (i + 1) % 25 == 0:
                print(f"[patterns] {i + 1}/{len(names)}", flush=True)
        P, sparse = np.vstack(rows), np.array(sparse)
        np.savez_compressed(cache, P=P, sparse=sparse, names=np.array(names))
    print(f"[patterns] {len(names)} maps, {int(sparse.sum())} sparse")
    if sparse.any():
        raise SystemExit("sparse maps found; the spin test as written assumes dense maps (all maps here were dense)")

    if a.check_v3:
        import brain_targeted_lora_v3 as v3
        for n, row in zip(names[:3], P[:3]):
            pat, _, _ = v3.load_target_map(str(Path(a.nii_dir) / f"{n}.nii.gz"), v3.CFG.sparsity_threshold)
            print(f"[check-v3] {n}: max |numpy copy - v3| = {np.abs(pat.cpu().numpy() - row).max():.2e}")

    coords = sphere_coords()
    best = None
    for seed in range(a.n_candidates):
        idx = spin_index(random_rotation(np.random.default_rng(seed)), coords)
        S = np.vstack([apply_spin(row, np.ones_like(row, bool), idx, False)[0] for row in P])
        r_self = np.einsum("ij,ij->i", P, S) / P.shape[1]          # rows are z-scored, so this is Pearson r
        score = float(np.mean(np.abs(r_self)))
        if best is None or score < best[0]:
            best = (score, seed, idx, S, r_self)
    score, seed, idx, S, r_self = best

    iu = np.triu_indices(len(P), 1)
    C0, C1 = cosine_matrix(P)[iu], cosine_matrix(S)[iu]
    coverage = len(np.unique(idx)) / len(idx)
    np.save(out / "spin_index.npy", idx)
    info = dict(seed=seed, n_candidates=a.n_candidates, n_maps=len(names),
                mean_abs_r_map_vs_rotated=round(score, 4), max_abs_r_map_vs_rotated=round(float(np.abs(r_self).max()), 4),
                brain_similarity_preserved_r=round(float(np.corrcoef(C0, C1)[0, 1]), 5),
                brain_similarity_max_abs_change=round(float(np.abs(C0 - C1).max()), 4),
                vertex_coverage=round(coverage, 4),
                index_sha256_16=hashlib.sha256(idx.tobytes()).hexdigest()[:16])
    (out / "spin_choice.json").write_text(json.dumps(info, indent=2))
    for k, v in info.items():
        print(f"[spin] {k}: {v}")


if __name__ == "__main__":
    main()
