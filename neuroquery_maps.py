"""Stage 1 of the psychLLM scale-up: build the NeuroQuery target-map library.

neuroquery.org being down is irrelevant to us. The website is a front end for a
trained model that is published separately and runs entirely offline:

    https://raw.githubusercontent.com/neuroquery/neuroquery_data/main/neuroquery_model.zip

54 MB, one file, no authentication. The repository was archived on 2025-08-23 but
archived repositories stay publicly readable, and raw.githubusercontent.com
serves the blob directly, which matters because a Kubeflow pod may have GitHub
egress but not arbitrary web access. The model produces a map for ANY term in
its vocabulary in about 0.1 s on CPU, so there is no scraping and no 7547-file
download: we regenerate the maps ourselves, deterministically.

What this script does
---------------------
1. fetch      download and unpack the model once, into a cache directory.
2. generate   produce a brain map per term, save as .nii.gz in the same MNI grid
              (46, 55, 46) and format the existing v3 loader already reads, and
              cache the masked voxel matrix for reuse by the RSA analysis.
3. screen     flag terms whose map is degenerate. This is not a formality: in a
              random sample of 400 vocabulary terms, 17.5% produced an ALL-ZERO
              map ('zygomatic' is one). Training an adapter against a zero map
              is training against nothing.
4. dedup      1239 of the 7547 terms are aliases that the model maps onto
              another term ('perceptions' -> 'percept'), so their maps are
              bit-identical. Beyond that, many distinct terms produce
              near-identical maps ('value' / 'values' at r = 1.00). Greedy
              deduplication at a correlation threshold keeps one representative
              per cluster.
5. select     choose a subset of N maps for training. The default is a random
              draw from the DEDUPLICATED pool. That is not laziness: measured on
              the same pool, the standard deviation of pairwise map similarity
              (the quantity RSA power depends on) came out
                  random 0.238-0.263 > stratified 0.226-0.232 > farthest-point
                  0.197-0.206
              across three seeds. Maximising distinctness makes every pair
              roughly equally far apart, which compresses the very similarity
              gradient the hypothesis is about. Deduplication is what makes the
              random draw safe.

The manifest CSV records every decision per term, so the selection is auditable
and exactly reproducible from the seed.

Note on the count: the headline "7547 terms" is the vocabulary size. The number
of DISTINCT, non-degenerate maps is materially smaller, and this script measures
it rather than assuming it.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

MODEL_URL = ("https://raw.githubusercontent.com/neuroquery/neuroquery_data/"
             "main/neuroquery_model.zip")
MODEL_SHA_NOTE = "54 MB; verify size after download"


# ---------------------------------------------------------------------------
# 1. fetch
# ---------------------------------------------------------------------------

def fetch_model(cache: Path, url: str = MODEL_URL) -> Path:
    """Download and unpack the trained model. Idempotent."""
    cache.mkdir(parents=True, exist_ok=True)
    mdir = cache / "neuroquery_model"
    if (mdir / "vocabulary.csv").exists():
        return mdir
    zpath = cache / "neuroquery_model.zip"
    if not zpath.exists():
        import urllib.request
        print(f"[fetch] {url}")
        urllib.request.urlretrieve(url, zpath)
    print(f"[fetch] {zpath.stat().st_size / 1e6:.1f} MB, unpacking")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(cache)
    if not (mdir / "vocabulary.csv").exists():
        raise SystemExit(f"[fetch] unexpected archive layout under {cache}")
    return mdir


def load_doc_freq(mdir: Path) -> dict:
    """Term -> document frequency, the second column of vocabulary.csv.

    This is how often the term appears across the 13,459-study corpus, so it is
    a direct measure of how well estimated, and how canonical, a term's map is.
    """
    out = {}
    for r in csv.reader(open(mdir / "vocabulary.csv")):
        if len(r) >= 2:
            try:
                out[r[0]] = float(r[1])
            except ValueError:
                pass
    return out


def load_vocabulary(mdir: Path) -> tuple[list[str], dict]:
    terms = [r[0] for r in csv.reader(open(mdir / "vocabulary.csv"))]
    alias_path = mdir / "vocabulary.csv_voc_mapping_identity.json"
    alias = json.loads(alias_path.read_text()) if alias_path.exists() else {}
    return terms, alias


# ---------------------------------------------------------------------------
# 2. generate
# ---------------------------------------------------------------------------

def safe_name(term: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in term).strip("_")


def generate(mdir: Path, terms: list[str], out_dir: Path,
             save_nii: bool = True, resume: bool = True) -> tuple:
    """Generate one map per term. Returns (matrix, kept_terms, records)."""
    from neuroquery import NeuroQueryModel
    from nilearn import maskers, image

    enc = NeuroQueryModel.from_data_dir(str(mdir))
    mask_img = image.load_img(str(mdir / "mask_img.nii.gz"))
    masker = maskers.NiftiMasker(mask_img=mask_img).fit()

    nii_dir = out_dir / "nii"
    if save_nii:
        nii_dir.mkdir(parents=True, exist_ok=True)

    rows, vecs, kept = [], [], []
    for i, t in enumerate(terms):
        if i % 250 == 0:
            print(f"[generate] {i}/{len(terms)}", flush=True)
        path = nii_dir / f"{safe_name(t)}.nii.gz"
        try:
            res = enc(t)
        except Exception as e:
            rows.append({"term": t, "status": f"error:{type(e).__name__}",
                         "n_nonzero": 0, "max_z": 0.0, "path": ""})
            continue
        img = res["brain_map"]
        v = masker.transform(img).ravel().astype(np.float32)
        nz = int(np.count_nonzero(v))
        rec = {"term": t, "n_nonzero": nz, "max_z": float(v.max() if nz else 0.0),
               "mean_abs": float(np.abs(v).mean()),
               "status": "ok" if nz else "degenerate_all_zero",
               "path": str(path) if (nz and save_nii) else ""}
        rows.append(rec)
        if not nz:
            continue
        if save_nii and not (resume and path.exists()):
            img.to_filename(str(path))
        vecs.append(v)
        kept.append(t)
    M = np.stack(vecs) if vecs else np.zeros((0, 0), np.float32)
    return M, kept, rows


# ---------------------------------------------------------------------------
# 3-4. screen and deduplicate
# ---------------------------------------------------------------------------

def zscore_rows(M: np.ndarray, inplace: bool = False) -> np.ndarray:
    """Row-wise z score. inplace avoids a second 862 MB copy at full vocabulary
    size (7547 x 28542 float32), which is what kills the job on a small node.
    """
    Z = M if inplace else M.copy()
    mu = Z.mean(1, keepdims=True)
    sd = Z.std(1, keepdims=True)
    sd[sd == 0] = 1.0
    Z -= mu
    Z /= sd
    return Z


def dedup(M: np.ndarray, terms: list[str], thr: float = 0.90,
          rank_by: str = "docfreq",
          doc_freq: dict | None = None) -> tuple[list[int], dict]:
    """Greedy deduplication: keep one representative of each near-identical set.

    WHICH member is kept matters more than it looks. Ranking by peak z, the
    original default, systematically prefers rare terms with sharp spiky maps:
    on the real vocabulary it discarded 'depression' (document frequency 0.167)
    in favour of 'learned helplessness' (0.0026, 64x rarer), and populated the
    selection with terms like 'le', 'cma' and 'pga'. Those are uninterpretable
    as brain maps and their estimates rest on a handful of studies.

    Ranking by document frequency instead keeps the canonical, best estimated
    member of each cluster, which is both more defensible statistically and
    reportable in a paper.

    rank_by: 'docfreq' (default), 'max' (peak z), or 'std'.
    """
    if len(terms) == 0:
        return [], {}
    if rank_by == "docfreq":
        if not doc_freq:
            raise SystemExit("[dedup] rank_by='docfreq' needs doc_freq")
        strength = np.array([doc_freq.get(t, 0.0) for t in terms], float)
    elif rank_by == "max":
        strength = M.max(1)
    else:
        strength = M.std(1)
    Z = zscore_rows(M, inplace=True)   # M is not reused unscaled after this
    Z /= np.sqrt(Z.shape[1])
    order = np.argsort(-strength)
    keep: list[int] = []
    rep_of: dict = {}
    for i in order:
        if keep:
            r = Z[i] @ Z[np.array(keep)].T
            j = int(np.argmax(r))
            if r[j] > thr:
                rep_of[terms[i]] = terms[keep[j]]
                continue
        keep.append(int(i))
    return keep, rep_of


# ---------------------------------------------------------------------------
# 5. select
# ---------------------------------------------------------------------------

def stratified(M: np.ndarray, idx: list[int], n_select: int, per_anchor: int = 3,
               seed_terms_idx: list[int] | None = None, seed: int = 0) -> list[int]:
    """Anchors spread widely, then near neighbours of each anchor.

    Why not simply take the N most dissimilar maps: RSA correlates brain
    distances with behavioural distances across PAIRS, so what it needs is
    VARIANCE in brain distance, not a large mean. A maximally spread set makes
    every pair roughly equally far apart, which compresses the distance
    distribution and removes the graded similarity the hypothesis is about.
    Sampling a few near neighbours around each anchor restores the short-distance
    end of the range, so the design spans near-identical to unrelated.
    """
    n_anchor = max(1, n_select // max(per_anchor, 1))
    anchors = farthest_point(M, idx, n_anchor, seed_terms_idx, seed)
    Z = M[np.array(idx)]
    pos = {v: k for k, v in enumerate(idx)}
    chosen = list(anchors)
    taken = set(chosen)
    for a in anchors:
        if len(chosen) >= n_select:
            break
        sim = Z @ Z[pos[a]]
        order = np.argsort(-sim)
        added = 0
        for o in order:
            cand = idx[int(o)]
            if cand in taken:
                continue
            chosen.append(cand)
            taken.add(cand)
            added += 1
            if added >= per_anchor - 1 or len(chosen) >= n_select:
                break
    return chosen[:n_select]


def farthest_point(M: np.ndarray, idx: list[int], n_select: int,
                   seed_terms_idx: list[int] | None = None,
                   seed: int = 0) -> list[int]:
    """Maximise spread in map space: each new pick is the map most dissimilar
    to everything already chosen. Gives the RSA the widest possible range of
    brain-map similarities instead of a cloud of near-neighbours.
    """
    if n_select >= len(idx):
        return list(idx)
    Z = M[np.array(idx)]   # already row-normalised by dedup()
    chosen: list[int] = []
    if seed_terms_idx:
        pos = {v: k for k, v in enumerate(idx)}
        chosen = [pos[i] for i in seed_terms_idx if i in pos]
    if not chosen:
        rng = np.random.default_rng(seed)
        chosen = [int(rng.integers(len(idx)))]
    sim = Z @ Z[np.array(chosen)].T
    maxsim = sim.max(1)
    while len(chosen) < n_select:
        maxsim[np.array(chosen)] = np.inf
        nxt = int(np.argmin(maxsim))
        chosen.append(nxt)
        maxsim = np.maximum(maxsim, Z @ Z[nxt])
    return [idx[c] for c in chosen]


def census_report(M: np.ndarray, terms: list[str], out: Path,
                  thresholds=(0.80, 0.85, 0.90, 0.95, 0.99),
                  select: int = 100, seeds: tuple = (0, 1, 2),
                  rank_by: str = "docfreq",
                  doc_freq: dict | None = None) -> None:
    """Everything a reviewer will ask about the selection, from one run.

    Two questions the pipeline cannot answer by assertion:

      how many distinct maps are there, really? The count depends entirely on
      the deduplication threshold, which is a free parameter. Reporting one
      number without the sweep hides that choice.

      does the selection strategy matter? The quantity RSA power depends on is
      the spread (sd) of pairwise map similarity within the selected set, so the
      strategies are compared on exactly that, over several seeds, on the real
      pool rather than on a convenience slice.
    """
    import copy
    rows = []
    print("\n=== deduplication threshold sweep ===")
    print(f"{'r_threshold':>12}  {'n_distinct':>10}  {'% of usable':>11}")
    pools = {}
    for thr in thresholds:
        keep, _ = dedup(M.copy(), terms, thr=thr, rank_by=rank_by,
                        doc_freq=doc_freq)
        pools[thr] = keep
        rows.append({"threshold": thr, "n_distinct": len(keep),
                     "pct_of_usable": 100 * len(keep) / max(len(terms), 1)})
        print(f"{thr:12.2f}  {len(keep):10d}  {rows[-1]['pct_of_usable']:10.1f}%")

    with open(out / "dedup_threshold_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\n=== selection strategy comparison ===")
    print("sd of pairwise map similarity in the selected set; higher is better "
          "for RSA")
    Mn = zscore_rows(M.copy(), inplace=True)
    Mn /= np.sqrt(Mn.shape[1])
    srows = []
    for thr in (0.90,):
        keep = pools[thr]
        if len(keep) < select:
            print(f"  threshold {thr}: pool of {len(keep)} < select {select}, "
                  f"skipped")
            continue
        for strat in ("random", "stratified", "diverse"):
            sds = []
            for sd_ in seeds:
                if strat == "random":
                    rng = np.random.default_rng(sd_)
                    pool = list(keep)
                    rng.shuffle(pool)
                    sel = pool[:select]
                elif strat == "stratified":
                    sel = stratified(Mn, keep, select, 3, None, sd_)
                else:
                    sel = farthest_point(Mn, keep, select, None, sd_)
                Z = Mn[np.array(sel)]
                C = Z @ Z.T
                iu = np.triu_indices(len(sel), 1)
                sds.append(float(C[iu].std()))
            srows.append({"threshold": thr, "strategy": strat, "n_select": select,
                          "sd_mean": float(np.mean(sds)),
                          "sd_min": float(np.min(sds)),
                          "sd_max": float(np.max(sds))})
            print(f"  {strat:11s} sd = {np.mean(sds):.3f} "
                  f"[{np.min(sds):.3f}, {np.max(sds):.3f}] over {len(seeds)} seeds")
    if srows:
        with open(out / "selection_strategy_comparison.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(srows[0]))
            w.writeheader()
            w.writerows(srows)
    print(f"\n[census] {out / 'dedup_threshold_sweep.csv'}")
    print(f"[census] {out / 'selection_strategy_comparison.csv'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description="Build the NeuroQuery map library.")
    p.add_argument("--cache", default="neuroquery_cache")
    p.add_argument("--out", required=True)
    p.add_argument("--terms", default="all",
                   help="'all' for the full vocabulary, or a path to a text "
                        "file with one term per line.")
    p.add_argument("--limit", type=int, default=None,
                   help="Process only the first N terms (for a pilot).")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1,
                   help="Split generation across parallel workers. Each shard "
                        "writes its own matrix and rows; run --merge afterwards.")
    p.add_argument("--merge", action="store_true",
                   help="Combine shard outputs under --out, then screen, "
                        "dedup and select on the full set.")
    p.add_argument("--must-include", nargs="*", default=[],
                   help="Terms that must survive selection, e.g. the nine maps "
                        "already trained, so the new library is a superset of "
                        "the existing study.")
    p.add_argument("--dedup-threshold", type=float, default=0.90)
    p.add_argument("--rank-by", choices=["docfreq", "max", "std"],
                   default="docfreq",
                   help="Which member of a near-identical cluster to keep. "
                        "docfreq (default) keeps the canonical, best estimated "
                        "term. max keeps the sharpest peak, which favours rare "
                        "noisy terms and is almost never what you want.")
    p.add_argument("--restrict-to", default=None, metavar="FILE",
                   help="Restrict the pool to terms in this file (one per "
                        "line) before deduplication. Use an EXTERNAL, citable "
                        "concept list -- Cognitive Atlas, or Boneau's (1990) "
                        "top-100 psychology vocabulary -- so the selection is "
                        "defined by a published instrument rather than by "
                        "your own judgement. Matching is case-insensitive on "
                        "whitespace-normalised strings; unmatched entries are "
                        "reported, not silently dropped.")
    p.add_argument("--max-doc-freq", type=float, default=1.0,
                   help="Upper document-frequency bound. The most frequent "
                        "terms are academic filler ('results', 'may', 'one') "
                        "whose maps approximate the average activation pattern "
                        "of the literature: at doc_freq 0.47-0.93 the median "
                        "pairwise map r was 0.39, against 0.08 for a random "
                        "draw. 0.35 is a reasonable ceiling.")
    p.add_argument("--min-doc-freq", type=float, default=0.0,
                   help="Drop terms below this document frequency before "
                        "deduplication. 0.005 removes terms seen in fewer than "
                        "~0.5%% of studies, whose maps rest on very few papers.")
    p.add_argument("--reuse-matrix", action="store_true",
                   help="Load map_matrix.npy from --out instead of re-merging "
                        "shards, to re-run selection quickly.")
    p.add_argument("--select", type=int, default=None,
                   help="Number of maps to select for training.")
    p.add_argument("--strategy", choices=["diverse", "stratified", "random",
                                          "topfreq"],
                   default="random",
                   help="topfreq: the most-studied terms in the pool, by "
                        "document frequency. This is a deliberately BIASED "
                        "sample, and that is the point: it asks whether the "
                        "best-estimated maps behave differently from a random "
                        "draw. Do not pool the two sets. "
                        "random (default, from the DEDUPLICATED pool): "
                        "empirically gives the widest spread of pairwise map "
                        "similarity, which is what the RSA needs. Deduplication "
                        "is what makes random safe; without it random "
                        "over-samples redundant synonym clusters. "
                        "stratified: widely spread anchors plus near "
                        "neighbours of each, so pairwise brain distances span "
                        "the full range the RSA needs. diverse: maximise "
                        "spread only. random: uniform from the distinct set.")
    p.add_argument("--per-anchor", type=int, default=3,
                   help="Maps per anchor cluster under --strategy stratified.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--census", action="store_true",
                   help="Report the dedup threshold sweep and the selection "
                        "strategy comparison on the real pool. Run this once on "
                        "the FULL vocabulary before choosing either parameter.")
    p.add_argument("--no-nii", action="store_true",
                   help="Skip writing .nii.gz (screening/selection only).")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mdir = fetch_model(Path(args.cache))
    vocab, alias = load_vocabulary(mdir)
    print(f"[vocab] {len(vocab)} terms, {len(alias)} of them aliases of another "
          f"term ({len(alias) / len(vocab):.1%} exact duplicates by construction)")

    if args.terms == "all":
        terms = vocab
    else:
        terms = [l.strip() for l in open(args.terms) if l.strip()]
        unknown = [t for t in terms if t not in set(vocab)]
        if unknown:
            print(f"[vocab] {len(unknown)} requested terms are outside the "
                  f"vocabulary and will be encoded from their words: "
                  f"{unknown[:5]}")
    n_all = len(terms)
    if args.limit:
        terms = terms[:args.limit]
        print(f"[limit] TEST MODE: first {args.limit} of {n_all} terms, in "
              f"vocabulary order. This is a smoke test, NOT a sample: the "
              f"vocabulary is alphabetical, so any count or comparison from it "
              f"is unrepresentative and must not be reported.")

    if args.reuse_matrix:
        M = np.load(out / "map_matrix.npy")
        kept = json.loads((out / "map_matrix_terms.json").read_text())
        rows = [{"term": t, "status": "ok", "n_nonzero": -1, "max_z": -1.0,
                 "mean_abs": -1.0, "path": ""} for t in kept]
        print(f"[reuse] {len(kept)} maps from {out / 'map_matrix.npy'}")
    elif args.merge:
        Ms, kept, rows = [], [], []
        parts = sorted(out.glob("shard_*.npz"))
        if not parts:
            raise SystemExit(f"[merge] no shard_*.npz under {out}")
        schemes, seen_idx = set(), []
        for f in parts:
            d = np.load(f, allow_pickle=True)
            if "shard_count" in d:
                schemes.add((int(d["shard_count"]), int(d["n_terms_total"]),
                             str(d["source"])))
                seen_idx.append(int(d["shard_index"]))
            Ms.append(d["M"])
            kept.extend(list(d["terms"]))
            rows.extend(list(d["rows"]))
        if len(schemes) > 1:
            raise SystemExit(
                f"[merge] REFUSING: shards were written under {len(schemes)} "
                f"different schemes {sorted(schemes)}. Merging them would "
                f"duplicate some terms and drop others. Delete the directory "
                f"and regenerate every shard with one --shard-count.")
        if schemes:
            sc = next(iter(schemes))[0]
            missing = sorted(set(range(sc)) - set(seen_idx))
            if missing:
                raise SystemExit(
                    f"[merge] REFUSING: {len(missing)} of {sc} shards missing "
                    f"(indices {missing[:10]}). The census would silently omit "
                    f"those terms.")
        if len(set(kept)) != len(kept):
            raise SystemExit(
                f"[merge] REFUSING: {len(kept) - len(set(kept))} duplicate terms "
                f"across shards.")
        M = np.concatenate(Ms) if Ms else np.zeros((0, 0), np.float32)
        del Ms
        print(f"[merge] {len(parts)} shards, {len(kept)} usable maps")
    else:
        if args.shard_count > 1:
            terms = terms[args.shard_index::args.shard_count]
            print(f"[shard] {args.shard_index + 1}/{args.shard_count}: "
                  f"{len(terms)} terms")
        M, kept, rows = generate(mdir, terms, out, save_nii=not args.no_nii)
        if args.shard_count > 1:
            np.savez_compressed(out / f"shard_{args.shard_index:04d}.npz",
                                M=M, terms=np.array(kept, object),
                                rows=np.array(rows, object),
                                shard_count=np.array(args.shard_count),
                                shard_index=np.array(args.shard_index),
                                n_terms_total=np.array(n_all),
                                source=np.array(args.terms, object))
            print(f"[shard] wrote shard_{args.shard_index:04d}.npz; "
                  f"re-run with --merge once all shards are done")
            return
    n_zero = sum(1 for r in rows if r["status"] == "degenerate_all_zero")
    print(f"[screen] {len(kept)} usable, {n_zero} all-zero "
          f"({n_zero / max(len(rows), 1):.1%}) of {len(rows)} attempted")

    np.save(out / "map_matrix.npy", M)
    (out / "map_matrix_terms.json").write_text(json.dumps(kept, indent=2))

    doc_freq = load_doc_freq(mdir)

    if args.restrict_to:
        wanted_raw = [l.strip() for l in open(args.restrict_to) if l.strip()]
        norm = lambda s: " ".join(s.lower().split())
        wanted = {norm(w) for w in wanted_raw}
        before = len(kept)
        keepmask = [i for i, t in enumerate(kept) if norm(t) in wanted]
        matched = {norm(kept[i]) for i in keepmask}
        missing = sorted(w for w in wanted if w not in matched)
        M = M[np.array(keepmask)] if keepmask else M[:0]
        kept = [kept[i] for i in keepmask]
        print(f"[restrict] {len(kept)} of {before} usable maps are in "
              f"{args.restrict_to} ({len(wanted)} entries)")
        if missing:
            print(f"[restrict] {len(missing)} list entries have no "
                  f"non-degenerate NeuroQuery map, e.g. {missing[:8]}")
        if not kept:
            raise SystemExit("[restrict] nothing left; check the term list")

    if args.min_doc_freq > 0 or args.max_doc_freq < 1.0:
        before = len(kept)
        keepmask = [i for i, t in enumerate(kept)
                    if args.min_doc_freq <= doc_freq.get(t, 0.0)
                    <= args.max_doc_freq]
        M = M[np.array(keepmask)] if keepmask else M[:0]
        kept = [kept[i] for i in keepmask]
        print(f"[filter] doc_freq in [{args.min_doc_freq}, "
              f"{args.max_doc_freq}]: {len(kept)} of {before} retained")

    if args.census:
        census_report(M, kept, out, select=args.select or 100,
                      rank_by=args.rank_by, doc_freq=doc_freq)

    keep_idx, rep_of = dedup(M, kept, thr=args.dedup_threshold,
                             rank_by=args.rank_by, doc_freq=doc_freq)
    print(f"[dedup] {len(keep_idx)} distinct at r<={args.dedup_threshold} "
          f"({len(kept) - len(keep_idx)} collapsed into a representative)")

    sel_idx = keep_idx
    if args.select:
        pos = {t: i for i, t in enumerate(kept)}
        seeds = [pos[t] for t in args.must_include if t in pos]
        missing = [t for t in args.must_include if t not in pos]
        if missing:
            print(f"[select] WARNING requested must-include terms absent or "
                  f"degenerate: {missing}")
        if args.strategy == "topfreq":
            ranked = sorted(keep_idx,
                            key=lambda i: -doc_freq.get(kept[i], 0.0))
            sel_idx = list(dict.fromkeys(seeds + ranked))[:args.select]
            lo = min(doc_freq.get(kept[i], 0.0) for i in sel_idx)
            hi = max(doc_freq.get(kept[i], 0.0) for i in sel_idx)
            print(f"[select] doc_freq range of selected: {lo:.4f} to {hi:.4f}")
        elif args.strategy == "stratified":
            sel_idx = stratified(M, keep_idx, args.select, args.per_anchor,
                                 seeds, args.seed)
        elif args.strategy == "diverse":
            sel_idx = farthest_point(M, keep_idx, args.select, seeds, args.seed)
        else:
            rng = np.random.default_rng(args.seed)
            pool = [i for i in keep_idx if i not in seeds]
            rng.shuffle(pool)
            sel_idx = seeds + pool[:max(args.select - len(seeds), 0)]
        print(f"[select] {len(sel_idx)} maps selected ({args.strategy})")

    kept_set, sel_set = set(keep_idx), set(sel_idx)
    by_term = {t: i for i, t in enumerate(kept)}
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "term", "status", "n_nonzero", "max_z", "mean_abs", "alias_of",
            "duplicate_of", "distinct", "selected", "path"])
        w.writeheader()
        for r in rows:
            i = by_term.get(r["term"])
            r = dict(r)
            r["alias_of"] = alias.get(r["term"], "")
            r["duplicate_of"] = rep_of.get(r["term"], "")
            r["distinct"] = int(i in kept_set) if i is not None else 0
            r["selected"] = int(i in sel_set) if i is not None else 0
            w.writerow(r)

    sel_terms = [kept[i] for i in sel_idx]
    (out / "selected_terms.txt").write_text("\n".join(sel_terms) + "\n")
    print(f"[done] manifest: {out / 'manifest.csv'}")
    print(f"       selected: {out / 'selected_terms.txt'}")
    if sel_terms:
        Zs = zscore_rows(M[np.array(sel_idx)])
        C = (Zs @ Zs.T) / M.shape[1]
        iu = np.triu_indices(len(sel_idx), 1)
        r = C[iu]
        print(f"[spread] selected-set pairwise map r: median={np.median(r):.3f}  "
              f"IQR={np.percentile(r, 25):.3f}..{np.percentile(r, 75):.3f}  "
              f"max={r.max():.3f}  sd={r.std():.3f}")
        print(f"[spread] sd of pairwise similarity is the quantity RSA needs; "
              f"a higher median with lower sd is a worse design.")


if __name__ == "__main__":
    main()
