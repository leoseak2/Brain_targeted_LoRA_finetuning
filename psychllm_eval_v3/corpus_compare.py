#!/usr/bin/env python
"""Cross-corpus comparison: WikiText-2 adapters vs Llama-corpus adapters.

The replication question is whether training on a different corpus reproduces
the same behavioural structure across brain maps. Three analyses, in decreasing
power:

  RDM MANTEL   behaviour RDM per corpus over the shared maps, then Mantel
               between the two RDMs. Uses every item of every instrument
               jointly instead of three underpowered marginals, and treats the
               map (not the pairwise cell) as the exchangeable unit. This is
               the headline number.

  MAP-LEVEL    Spearman between per-map mean totals across corpora, one test
               per instrument. Descriptive support; at n<=9 the CI is wide.

  SIGN TEST    do maps move the same way relative to the other maps in both
               corpora? Assumption-light, low-power, degrades gracefully.

Everything that touches profiles, RDMs, Mantel or reliability is imported from
rsa_analysis.py rather than reimplemented, so the cross-corpus rho is on the
same footing as the within-run brain-behaviour rho.

Degeneracy is handled symmetrically. A map is dropped for an instrument if it
fails the coverage bar in EITHER corpus, so the comparison set is never
selected on one arm. Exclusions are reported per corpus, because a differential
degeneracy rate is itself a corpus effect and belongs in the writeup.

Note that the corpora do not share a scrambled control (the Llama run scrambles
combined_all_map_wo_Degenerative, the WikiText run scrambles
combined_domains_map), so no map-minus-scrambled quantity is comparable across
runs. Nothing here uses one: effects are expressed relative to the mean of the
other maps within the same corpus.

Usage
-----
    python corpus_compare.py \\
        --synth-long phq8=/mnt/g/Lora_psychLLM/runs/2026-07-22/quick_number_check/per_response.csv \\
        --synth-long gad7=/mnt/g/Lora_psychLLM/runs/2026-07-22/quick_number_check/per_response.csv \\
        --synth-long eq10=/mnt/g/Lora_psychLLM/runs/2026-08-05/eq_quick_check/eq_long_for_rsa.csv \\
        --wiki-long  phq8=<wiki>/quick_number_check/per_response.csv \\
        --wiki-long  gad7=<wiki>/quick_number_check/per_response.csv \\
        --wiki-long  eq10=<wiki>/eq_quick_check/eq_long_for_rsa.csv \\
        --out <wiki>/corpus_compare

Add --temperature 0.7 to match a per-temperature within-run RSA.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Reuse rsa_analysis verbatim
# ---------------------------------------------------------------------------

def load_rsa(path: Path):
    spec = importlib.util.spec_from_file_location("rsa_analysis", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rsa_analysis"] = mod
    spec.loader.exec_module(mod)
    for fn in ("load_long", "behaviour_profiles", "profile_rdm", "mantel",
               "reliability_ceiling", "spearman", "upper", "normalise_map_name"):
        if not hasattr(mod, fn):
            raise SystemExit(f"{path} has no {fn}; wrong file?")
    return mod


# ---------------------------------------------------------------------------
# Normalisation: make every input look like the CSV rsa_analysis.load_long wants
# ---------------------------------------------------------------------------

SCORE_ALIASES = ("score", "eq_points", "value")


def normalise_to_temp_csv(path: Path, instrument: str, tmpdir: Path) -> Path:
    """Write a temp CSV with the columns load_long expects.

    eq_quick_check files carry eq_points and no instrument column; per_response
    carries score and instrument. Both are mapped onto (map, item, temperature,
    rep, score, instrument, flag) without altering any value.
    """
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    cols = set(df.columns)

    if "instrument_key" in cols:
        df = df[df["instrument_key"].astype(str) == instrument].copy()
    elif "instrument" in cols:
        df = df[df["instrument"].astype(str) == instrument].copy()
    else:
        df = df.copy()
        df["instrument"] = instrument
    if df.empty:
        raise SystemExit(f"no rows for instrument={instrument} in {path}")

    if "score" not in df.columns:
        for alias in SCORE_ALIASES:
            if alias in df.columns:
                df["score"] = df[alias]
                break
        else:
            raise SystemExit(f"no score-like column in {path}")

    # eq_quick_check marks unusable replies with readable=False; those rows
    # carry a points value that must not be treated as a response.
    if "readable" in df.columns:
        bad = ~df["readable"].astype(str).str.lower().isin(["true", "1"])
        df.loc[bad, "score"] = np.nan
    if "kind" in df.columns:
        df.loc[df["kind"].astype(str).str.lower() == "oor", "score"] = np.nan

    for c, default in (("temperature", 0.0), ("rep", 0), ("flag", "")):
        if c not in df.columns:
            df[c] = default

    keep = ["map", "item", "temperature", "rep", "score", "flag"]
    keep += ["instrument_key"] if "instrument_key" in df.columns else ["instrument"]
    out = tmpdir / f"{instrument}_{abs(hash(str(path))) % 10**8}.csv"
    df[keep].to_csv(out, index=False)
    return out


# ---------------------------------------------------------------------------
# Coverage / degeneracy gate
# ---------------------------------------------------------------------------

def coverage_table(rsa, raw_path: Path, instrument: str, known_maps,
                   tmpdir: Path, temperature) -> pd.DataFrame:
    """Per-map usable-response rate and item coverage, before any exclusion."""
    df = pd.read_csv(normalise_to_temp_csv(raw_path, instrument, tmpdir),
                     keep_default_na=False, na_values=[""])
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    if temperature is not None:
        df = df[np.isclose(df["temperature"].astype(float), float(temperature))]
    df["map_key"] = df["map"].map(lambda r: rsa.normalise_map_name(r, known_maps))
    df = df[df["map_key"].notna()]
    rows = []
    n_items = df["item"].nunique()
    for m, g in df.groupby("map_key"):
        ok = g.dropna(subset=["score"])
        rows.append(dict(
            map=m, instrument=instrument,
            n_rows=len(g), usable_rate=len(ok) / len(g) if len(g) else 0.0,
            items_covered=ok["item"].nunique(), n_items=n_items,
            full_item_coverage=ok["item"].nunique() == n_items,
        ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Profiles and comparison
# ---------------------------------------------------------------------------

def profile_for(rsa, raw_path: Path, instrument: str, known_maps, map_order,
                tmpdir: Path, drop_flagged: bool, temperature):
    tmp = normalise_to_temp_csv(raw_path, instrument, tmpdir)
    df, n_drop = rsa.load_long(tmp, instrument, drop_flagged, temperature)
    prof, _ = rsa.behaviour_profiles(df, known_maps)
    prof = prof.reindex(map_order)
    return prof, df, n_drop


def sign_agreement(a: pd.Series, b: pd.Series, n_perm: int, seed: int) -> dict:
    """Do maps deviate from their own corpus mean in the same direction?

    The null permutes map labels in one corpus rather than assuming 0.5, since
    the directions are imbalanced (the same issue as the halfway analysis).
    """
    x = (a - a.mean()).values
    y = (b - b.mean()).values
    obs = int(np.sum(np.sign(x) == np.sign(y)))
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=int)
    for k in range(n_perm):
        yp = y[rng.permutation(len(y))]
        null[k] = int(np.sum(np.sign(x) == np.sign(yp)))
    p = (np.sum(null >= obs) + 1) / (n_perm + 1)
    return dict(n_maps=len(x), n_agree=obs, frac=obs / len(x),
                null_mean=float(null.mean()), p=float(p))


def parse_kv(pairs, flag):
    out = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"{flag} expects instrument=path, got {p!r}")
        k, v = p.split("=", 1)
        out[k] = Path(v).expanduser()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synth-long", nargs="+", required=True,
                    help="instrument=path, repeatable.")
    ap.add_argument("--wiki-long", nargs="+", required=True,
                    help="instrument=path, repeatable.")
    ap.add_argument("--instruments", nargs="+", default=None,
                    help="Subset to analyse (default: those present in both).")
    ap.add_argument("--maps", nargs="+", default=None,
                    help="Candidate maps (default: rsa_analysis.DEFAULT_MAP_NAMES).")
    ap.add_argument("--exclude-maps", nargs="+", default=["base"],
                    help="Never included. Scrambled controls differ between "
                         "runs and are excluded automatically.")
    ap.add_argument("--min-usable", type=float, default=0.8,
                    help="Drop a map for an instrument if its usable-response "
                         "rate is below this in EITHER corpus (default 0.8).")
    ap.add_argument("--behav-metric", default="correlation",
                    choices=["correlation", "euclidean", "cosine"])
    ap.add_argument("--temperature", type=float, default=None,
                    help="Restrict to one temperature (match the within-run RSA).")
    ap.add_argument("--drop-flagged", action="store_true")
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--n-split", type=int, default=200,
                    help="Split-half draws for the reliability ceiling.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rsa-path", default="rsa_analysis.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    rsa = load_rsa(Path(a.rsa_path).expanduser())
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="corpus_compare_"))

    synth = parse_kv(a.synth_long, "--synth-long")
    wiki = parse_kv(a.wiki_long, "--wiki-long")
    insts = a.instruments or sorted(set(synth) & set(wiki))
    missing = [i for i in insts if i not in synth or i not in wiki]
    if missing:
        raise SystemExit(f"instruments missing from one corpus: {missing}")

    known = tuple(a.maps) if a.maps else tuple(rsa.DEFAULT_MAP_NAMES)
    drop = set(a.exclude_maps) | {m for m in known if "scrambl" in m.lower()}

    print("=" * 76)
    print("CROSS-CORPUS COMPARISON   (WikiText vs Llama corpus)")
    print(f"  instruments : {insts}")
    print(f"  temperature : {a.temperature if a.temperature is not None else 'pooled'}")
    print(f"  metric      : {a.behav_metric}   min usable rate: {a.min_usable}")
    print("=" * 76)

    # ---- coverage gate, symmetric across corpora ----
    cov_rows = []
    for inst in insts:
        for tag, paths in (("synthetic", synth), ("wikitext", wiki)):
            c = coverage_table(rsa, paths[inst], inst, known, tmpdir, a.temperature)
            cov_rows.append(c.assign(corpus=tag))
    cov = pd.concat(cov_rows, ignore_index=True)
    cov.to_csv(out / "coverage_by_map.csv", index=False)

    print("\n[1] COVERAGE  (usable-response rate per map, both corpora)")
    piv = cov.pivot_table(index="map", columns=["instrument", "corpus"],
                          values="usable_rate")
    print((piv * 100).round(1).to_string())

    keep_by_inst = {}
    for inst in insts:
        sub = cov[cov["instrument"] == inst]
        bad = set(sub[(sub["usable_rate"] < a.min_usable) |
                      (~sub["full_item_coverage"])]["map"])
        keep = [m for m in sorted(set(sub["map"])) if m not in bad and m not in drop]
        keep_by_inst[inst] = keep
        excl = sorted(bad - drop)
        print(f"    {inst}: keeping {len(keep)} maps"
              + (f"; excluded {excl}" if excl else ""))

    # ---- per-instrument comparison ----
    results, maplevel, prof_store = [], [], {}
    for inst in insts:
        order = keep_by_inst[inst]
        if len(order) < 4:
            print(f"\n[skip] {inst}: only {len(order)} usable maps, "
                  "too few for a Mantel")
            continue
        ps, dfs, _ = profile_for(rsa, synth[inst], inst, known, order, tmpdir,
                                 a.drop_flagged, a.temperature)
        pw, dfw, _ = profile_for(rsa, wiki[inst], inst, known, order, tmpdir,
                                 a.drop_flagged, a.temperature)
        if ps.isna().any().any() or pw.isna().any().any():
            raise SystemExit(f"{inst}: NaN in a profile after the coverage gate")
        prof_store[inst] = (ps, pw, dfs, dfw, order)

        Ds = rsa.profile_rdm(ps.values, a.behav_metric)
        Dw = rsa.profile_rdm(pw.values, a.behav_metric)
        res = rsa.mantel(Ds, Dw, n_perm=a.n_perm, seed=a.seed)

        rel_s = rsa.reliability_ceiling(dfs, known, order, a.behav_metric,
                                        a.n_split, a.seed)
        rel_w = rsa.reliability_ceiling(dfw, known, order, a.behav_metric,
                                        a.n_split, a.seed)
        ceil = float(np.sqrt(rel_s * rel_w)) if np.isfinite(rel_s * rel_w) else np.nan
        dis = res["r"] / ceil if ceil and np.isfinite(ceil) and ceil > 0 else np.nan

        results.append(dict(instrument=inst, subset="all_kept", n_maps=len(order),
                            n_pairs=res["n_pairs"], mantel_r=res["r"], p=res["p"],
                            rel_synth=rel_s, rel_wiki=rel_w, ceiling=ceil,
                            r_disattenuated=dis, maps=";".join(order)))

        ts, tw = ps.sum(axis=1), pw.sum(axis=1)
        sg = sign_agreement(ts, tw, a.n_perm, a.seed)
        maplevel.append(dict(instrument=inst, n_maps=len(order),
                             spearman=rsa.spearman(ts.values, tw.values),
                             pearson_z=float(np.corrcoef(
                                 (ts - ts.mean()) / ts.std(ddof=1),
                                 (tw - tw.mean()) / tw.std(ddof=1))[0, 1]),
                             **{f"sign_{k}": v for k, v in sg.items()}))

        pd.DataFrame({"map": order, "synth_total": ts.values,
                      "wiki_total": tw.values}).to_csv(
            out / f"map_totals_{inst}.csv", index=False)

    # ---- joint profile across instruments (the headline) ----
    common = [i for i in insts if i in prof_store]
    if len(common) > 1:
        shared = sorted(set.intersection(
            *[set(prof_store[i][4]) for i in common]))
        if len(shared) >= 4:
            Ps = pd.concat([prof_store[i][0].reindex(shared).add_prefix(f"{i}_")
                            for i in common], axis=1)
            Pw = pd.concat([prof_store[i][1].reindex(shared).add_prefix(f"{i}_")
                            for i in common], axis=1)
            Ds = rsa.profile_rdm(Ps.values, a.behav_metric)
            Dw = rsa.profile_rdm(Pw.values, a.behav_metric)
            res = rsa.mantel(Ds, Dw, n_perm=a.n_perm, seed=a.seed)
            results.append(dict(instrument="+".join(common), subset="joint",
                                n_maps=len(shared), n_pairs=res["n_pairs"],
                                mantel_r=res["r"], p=res["p"],
                                rel_synth=np.nan, rel_wiki=np.nan,
                                ceiling=np.nan, r_disattenuated=np.nan,
                                maps=";".join(shared)))
            np.save(out / "rdm_joint_synth.npy", Ds)
            np.save(out / "rdm_joint_wiki.npy", Dw)
        else:
            print(f"\n[skip] joint RDM: only {len(shared)} maps usable on every "
                  "instrument")

    rdf = pd.DataFrame(results)
    mdf = pd.DataFrame(maplevel)
    rdf.to_csv(out / "mantel_cross_corpus.csv", index=False)
    mdf.to_csv(out / "map_level_agreement.csv", index=False)

    print("\n[2] RDM MANTEL  (behaviour structure, synthetic vs wikitext)")
    if not rdf.empty:
        print(rdf[["instrument", "subset", "n_maps", "n_pairs", "mantel_r", "p",
                   "ceiling", "r_disattenuated"]].round(3).to_string(index=False))
    print("\n[3] MAP-LEVEL AGREEMENT")
    if not mdf.empty:
        print(mdf.round(3).to_string(index=False))

    print(f"\nCSVs written to {out}/")
    print("Interpretation: n<=9 maps is below the power range of the RSA "
          "simulation,\nso a high rho is informative but a null is not "
          "evidence against replication.")


if __name__ == "__main__":
    main()
