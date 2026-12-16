#!/usr/bin/env python
"""Several common rotations for the spin test (CPU, minutes). spin_rotation.py's rule, applied once per rotation.

Rotation k is the best of the 100 random rotations with seeds 100k ... 100k+99, where best means the smallest mean
absolute correlation between each map and its own rotated version (the rule spin_rotation.py fixed before any
training). Rotation 0 therefore uses seeds 0..99 and reproduces spin_rotation.py's choice on the same map set
(--check-index confirms this against an existing spin_index.npy). Every rotation is common to all maps, so each map
keeps its smoothness and value distribution and every pairwise similarity between maps is kept; only the anatomy
moves. Nothing here touches training or evaluation: train_shard_spin.py takes the index unchanged.

Nine predefined maps (workstation, WSL):
    python spin_multi.py --nii-dir ~/Projects/psycLLM --maps depression anxiety cognition language manipulation \\
        memory reward vision combined_domains_map --rotations 0 1 2 3 4 --out /mnt/g/Lora_psychLLM/spin9/rotations

295 maps (cluster), reusing the existing patterns and checking rotation 0 against the existing run:
    python spin_multi.py --nii-dir maps_cogat/nii --terms maps_cogat/final_terms.txt \\
        --patterns spin_out/patterns.npz --check-index spin_out/spin_index.npy --rotations 0 1 2 3 4 --out spin_multi

Writes OUT/patterns.npz (spin_rotation.py's format), OUT/terms.txt (the map list, for train_shard_spin.py --terms),
OUT/rot_<k>/spin_index.npy and OUT/rot_<k>/spin_choice.json, and OUT/rotations.csv (one row per rotation, with how
much the rotated maps of different rotations still share).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from spin_common import apply_spin, cosine_matrix, random_rotation, sphere_coords, spin_index, surface_pattern

N_CANDIDATES = 100          # spin_rotation.py's default, kept fixed so rotation 0 reproduces its choice


def safe_name(term):
    return "".join(c if c.isalnum() else "_" for c in term).strip("_")


def spun(P, idx):
    """Every map rotated by one index, re-standardised exactly as train_shard_spin.py does (dense maps)."""
    return np.vstack([apply_spin(row, np.ones_like(row, bool), idx, False)[0] for row in P])


def choose(P, coords, k):
    best = None
    for seed in range(N_CANDIDATES * k, N_CANDIDATES * (k + 1)):
        idx = spin_index(random_rotation(np.random.default_rng(seed)), coords)
        S = spun(P, idx)
        r_self = np.einsum("ij,ij->i", P, S) / P.shape[1]          # rows are z-scored: Pearson r
        score = float(np.mean(np.abs(r_self)))
        if best is None or score < best[0]:
            best = (score, seed, idx, S, r_self)
    return best


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--nii-dir", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--terms", help="one term per line (train_shard's format)")
    g.add_argument("--maps", nargs="+", help="map names, in training order")
    p.add_argument("--rotations", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--patterns", default=None, help="reuse a patterns.npz built from the same map list")
    p.add_argument("--check-index", default=None, help="existing spin_index.npy that rotation 0 must reproduce")
    p.add_argument("--check-v3", action="store_true",
                   help="compare surface_pattern with brain_targeted_lora_v3.load_target_map on 3 maps (GPU env)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    terms = [t.strip() for t in open(a.terms) if t.strip()] if a.terms else list(a.maps)
    names = [safe_name(t) for t in terms]
    keep = [(t, n) for t, n in zip(terms, names) if (Path(a.nii_dir) / f"{n}.nii.gz").exists()]
    if len(keep) < len(names):
        missing = sorted(set(names) - {n for _, n in keep})
        print(f"[maps] {len(missing)} without a .nii.gz, left out: {missing[:10]}")
    terms, names = [t for t, _ in keep], [n for _, n in keep]
    (out / "terms.txt").write_text("".join(f"{t}\n" for t in terms))

    own = out / "patterns.npz"
    src = Path(a.patterns) if a.patterns else own
    if src.exists():
        z = np.load(src, allow_pickle=True)
        assert [str(x) for x in z["names"]] == names, f"{src} was built from a different map list; delete it"
        P, sparse = z["P"], z["sparse"]
        print(f"[patterns] reused {src}")
    elif a.patterns:
        raise SystemExit(f"--patterns {src} not found")
    else:
        rows, sparse = [], []
        for i, n in enumerate(names):
            pat, _, sp = surface_pattern(Path(a.nii_dir) / f"{n}.nii.gz")
            rows.append(pat); sparse.append(sp)
            if (i + 1) % 25 == 0:
                print(f"[patterns] {i + 1}/{len(names)}", flush=True)
        P, sparse = np.vstack(rows), np.array(sparse)
    if src != own or not own.exists():
        np.savez_compressed(own, P=P, sparse=sparse, names=np.array(names))
    print(f"[patterns] {len(names)} maps, {int(np.sum(sparse))} sparse")
    if np.any(sparse):
        raise SystemExit("sparse maps found; the spin test as written assumes dense maps")

    if a.check_v3:
        import brain_targeted_lora_v3 as v3
        for n, row in zip(names[:3], P[:3]):
            pat, _, _ = v3.load_target_map(str(Path(a.nii_dir) / f"{n}.nii.gz"), v3.CFG.sparsity_threshold)
            print(f"[check-v3] {n}: max |numpy copy - v3| = {np.abs(pat.cpu().numpy() - row).max():.2e}")

    coords = sphere_coords()
    iu = np.triu_indices(len(P), 1)
    C0 = cosine_matrix(P)[iu]
    rows, rotated = [], {}
    for k in sorted(set(a.rotations)):
        score, seed, idx, S, r_self = choose(P, coords, k)
        rotated[k] = S
        d = out / f"rot_{k}"; d.mkdir(exist_ok=True)
        np.save(d / "spin_index.npy", idx)
        C1 = cosine_matrix(S)[iu] if len(P) > 1 else np.array([np.nan])
        info = dict(rotation=k, seed=seed, seeds=f"{N_CANDIDATES * k}-{N_CANDIDATES * (k + 1) - 1}", n_maps=len(names),
                    mean_abs_r_map_vs_rotated=round(score, 4),
                    max_abs_r_map_vs_rotated=round(float(np.abs(r_self).max()), 4),
                    brain_similarity_preserved_r=round(float(np.corrcoef(C0, C1)[0, 1]), 5) if len(iu[0]) > 1 else None,
                    brain_similarity_max_abs_change=round(float(np.abs(C0 - C1).max()), 4),
                    vertex_coverage=round(len(np.unique(idx)) / len(idx), 4),
                    index_sha256_16=hashlib.sha256(idx.tobytes()).hexdigest()[:16])
        info["r_map_vs_rotated"] = {n: round(float(r), 3) for n, r in zip(names, r_self)} if len(names) <= 20 else None
        if k == 0 and a.check_index:
            old = np.load(a.check_index)
            info["matches_existing_index"] = bool(np.array_equal(old, idx))
            if not info["matches_existing_index"]:
                raise SystemExit(f"rotation 0 does not reproduce {a.check_index}: check the map list and patterns")
        (d / "spin_choice.json").write_text(json.dumps(info, indent=2))
        rows.append({k2: v for k2, v in info.items() if k2 != "r_map_vs_rotated"})
        print(f"[rot {k}] seed {seed}: mean |r map vs rotated| {score:.3f} (max {np.abs(r_self).max():.3f}); "
              f"pairwise similarity kept r = {info['brain_similarity_preserved_r']}; index {info['index_sha256_16']}"
              + (f"; matches existing index: {info['matches_existing_index']}" if 'matches_existing_index' in info else ""),
              flush=True)

    ks = sorted(rotated)
    for row in rows:                    # how much each rotation's maps share with the other rotations' maps
        k = row["rotation"]
        others = [float(np.mean(np.abs(np.einsum("ij,ij->i", rotated[k], rotated[j]) / P.shape[1])))
                  for j in ks if j != k]
        row["mean_abs_r_with_other_rotations"] = round(float(np.mean(others)), 4) if others else None
    import csv
    with open(out / "rotations.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
