#!/usr/bin/env python
"""Does the brain-behaviour correspondence emerge with training?

rsa_analysis.py asks whether brain-map similarity predicts behavioural-profile
similarity at the end of training. This asks the same question at each training
stage, so the RSA result becomes a dose-response rather than a single number.

Everything statistical is imported from rsa_analysis.py -- load_all_maps,
brain_vectors, load_long, behaviour_profiles, profile_rdm, mantel,
reliability_ceiling, classical_mds. This script only loops over stages and
draws. If the primary result changes because you change a metric there, the
stepwise figure changes with it, by construction.

Three analyses
--------------
(a) MANTEL BY STAGE. The Mantel rho between the brain RDM and the behavioural
    RDM, computed at the halfway checkpoints and again at the finals. The
    untrained stage has no map-wise RDM -- every condition is the same frozen
    model -- so it is built by partitioning the BASE administrations into as
    many pseudo-maps as there are real ones, at random, --n-pseudo times. That
    gives an honest floor (rho should be ~0) and, as a by-product, a null that
    does not rely on permuting labels.

(b) RDM SIMILARITY BETWEEN STAGES. Mantel between the halfway RDM and the final
    RDM. This is the RSA-native version of the recovery ratio: it asks whether
    the PATTERN of between-map distances is already in place at halfway, even
    if the amplitude is not. If it is high, checkpoints are candidate extra
    rows for the RSA, which is the only lever that raises power at n=9 maps.

(c) TRAJECTORY. Classical MDS of the combined base/halfway/final profiles in
    one space, with each map's path drawn base -> halfway -> final. Read this
    as illustration only: MDS axes are not identifiable and the picture will
    not survive a methods referee as evidence. (a) and (b) are the evidence.

Usage
-----
    python rsa_stepwise.py \\
        --final-long   <staged or finals>/quick_number_check/per_response.csv \\
        --halfway-long <staged>/quick_number_check/per_response.csv \\
        --instruments phq8 gad7 \\
        --maps-dir /home/lseak/Projects/psycLLM \\
        --temperature 0.7 \\
        --out /mnt/g/Lora_psychLLM/runs/halfway_2026-08-18/rsa_stepwise

Both CSVs may be the same file if the two stages live in one table; stages are
separated by the `step` column (halfway rows have one, finals do not), not by
which file they came from.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGE_COLOR = {"untrained": "#9e9e9e", "halfway": "#4c9bd6", "final": "#1f4e79"}


def load_rsa(explicit: str | None):
    cands = [Path(explicit).expanduser()] if explicit else [
        Path(__file__).with_name("rsa_analysis.py"),
        Path.cwd() / "rsa_analysis.py"]
    path = next((c for c in cands if c.exists()), None)
    if path is None:
        sys.exit(f"rsa_analysis.py not found ({[str(c) for c in cands]}). "
                 f"Pass --rsa-analysis PATH; it is imported so this uses your "
                 f"RDM and Mantel, not a second implementation.")
    spec = importlib.util.spec_from_file_location("rsa_analysis", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


def stage_frames(rsa, long_paths, instrument, drop_flagged, temperature,
                 baseline):
    """-> {'final': df, 'halfway': df, 'base': df} of long item rows.

    Stage comes from the `step` column, not the file: a row with a checkpoint
    step is a halfway row wherever it was loaded from. Rows are de-duplicated
    on (map, step, temperature, rep, item) so passing the same CSV twice, or a
    staged directory that already contains both, is harmless.
    """
    frames = []
    for p in long_paths:
        df, n_drop = rsa.load_long(Path(p).expanduser(), instrument,
                                   drop_flagged, temperature)
        df["source_csv"] = str(p)
        frames.append(df)
        print(f"    {len(df):,} rows from {p} ({n_drop} dropped)")
    df = pd.concat(frames, ignore_index=True)
    if "step" not in df.columns:
        df["step"] = np.nan
    df["step"] = pd.to_numeric(df["step"], errors="coerce")
    keys = ["map_raw", "step", "temperature", "rep", "item"]
    dup = df.duplicated(subset=keys, keep="first")
    if dup.any():
        print(f"    {int(dup.sum()):,} duplicated rows across the CSVs given; "
              f"keeping the first.")
        df = df[~dup].copy()

    is_base = df["map_raw"].map(lambda m: str(m).split("/")[-1] == baseline
                                or str(m) == baseline)
    base = df[is_base].copy()
    rest = df[~is_base]
    return {"final": rest[rest["step"].isna()].copy(),
            "halfway": rest[rest["step"].notna()].copy(),
            "base": base}


def pseudo_map_profiles(rsa, base_df, n_maps, names, rng):
    """Split the base administrations into n_maps random pseudo-maps.

    Each pseudo-map is a random subset of the base transcripts, so it has the
    same generative process as every other and no real structure. The resulting
    RDM is what an RSA of an untrained model looks like.
    """
    admins = np.asarray(base_df["admin"].unique(), dtype=object)
    if len(admins) < n_maps * 2:
        return None
    rng.shuffle(admins)
    chunks = np.array_split(admins, n_maps)
    assign = {a: names[i] for i, ch in enumerate(chunks) for a in ch}
    sub = base_df.copy()
    sub["map_key"] = sub["admin"].map(assign)
    prof = (sub.groupby(["map_key", "item"])["score"].mean()
               .unstack("item").sort_index())
    return prof.reindex(names)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final-long", required=True, nargs="+",
                    help="Long per-item CSV(s) holding the finals (and usually "
                         "the base) rows.")
    ap.add_argument("--halfway-long", required=True, nargs="+",
                    help="Long per-item CSV(s) holding the halfway rows.")
    ap.add_argument("--instruments", nargs="+", default=["phq8", "gad7"])
    ap.add_argument("--maps-dir", default="/home/lseak/Projects/psycLLM")
    ap.add_argument("--map-names", nargs="*", default=None,
                    help="Target map names (default: rsa_analysis's own list).")
    ap.add_argument("--baseline", default="base")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--mask-mode", choices=["as-trained", "intersection", "union"],
                    default="as-trained")
    ap.add_argument("--behav-metric",
                    choices=["correlation", "euclidean", "cosine"],
                    default="correlation")
    ap.add_argument("--drop-flagged", action="store_true")
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--n-pseudo", type=int, default=200,
                    help="Random base partitions for the untrained stage.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--no-trajectory", action="store_true")
    ap.add_argument("--out", default="rsa_stepwise")
    ap.add_argument("--rsa-analysis", default=None)
    args = ap.parse_args(argv)

    rsa, rsa_path = load_rsa(args.rsa_analysis)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache_dir) if args.cache_dir else out / "surf_cache"
    rng = np.random.default_rng(args.seed)

    print("=" * 78)
    print("STEPWISE RSA  untrained -> halfway -> final")
    print(f"  reusing    : {rsa_path}")
    print(f"  metric     : {args.behav_metric}   mask mode: {args.mask_mode}")
    print(f"  temperature: {args.temperature if args.temperature is not None else 'pooled'}")
    print("=" * 78)

    names_wanted = args.map_names or list(rsa.DEFAULT_MAP_NAMES)
    print("\n[1] target maps")
    maps = rsa.load_all_maps(Path(args.maps_dir), names_wanted, cache)
    if len(maps) < 5:
        sys.exit(f"only {len(maps)} maps loaded; need at least 5 for RSA")
    all_names, X = rsa.brain_vectors(maps, args.mask_mode)
    Dbrain_full = 1.0 - rsa.cosine_similarity_matrix(X)
    np.fill_diagonal(Dbrain_full, 0.0)
    print(f"    {len(all_names)} brain maps loaded")

    rows, traj_rows, produced = [], [], []

    for inst in args.instruments:
        print(f"\n[2] instrument: {inst}")
        frames = stage_frames(rsa, list(args.final_long) + list(args.halfway_long),
                              inst, args.drop_flagged, args.temperature,
                              args.baseline)
        for k, v in frames.items():
            print(f"    {k:<9} {v['admin'].nunique():>5} administrations, "
                  f"{v['map_raw'].nunique():>3} condition(s)")
        if frames["halfway"].empty or frames["final"].empty:
            print("    need both a halfway and a final stage; skipping.")
            continue

        # profiles per stage, restricted to the maps present in BOTH stages
        profs, present = {}, None
        for stage in ("final", "halfway"):
            pr, join = rsa.behaviour_profiles(frames[stage], set(all_names))
            join.to_csv(out / f"map_join_{rsa._safe(inst)}_{stage}.csv",
                        index=False)
            profs[stage] = pr
            got = [n for n in all_names if n in pr.index]
            present = got if present is None else [n for n in present if n in got]
        if len(present) < 5:
            print(f"    only {len(present)} maps joined in both stages "
                  f"({present}); skipping {inst}.")
            continue
        print(f"    {len(present)} maps common to both stages: "
              + ", ".join(present))

        idx = [all_names.index(n) for n in present]
        Db = Dbrain_full[np.ix_(idx, idx)]

        # ---- (a) Mantel at each trained stage --------------------------
        rdms = {}
        for stage in ("final", "halfway"):
            P = profs[stage].loc[present].values
            Dh = rsa.profile_rdm(P, args.behav_metric)
            rdms[stage] = Dh
            res = rsa.mantel(Db, Dh, n_perm=args.n_perm, seed=args.seed)
            ceiling = rsa.reliability_ceiling(frames[stage], set(all_names),
                                              present, args.behav_metric,
                                              seed=args.seed)
            rows.append({"instrument": inst, "stage": stage,
                         "n_maps": res["n_maps"], "n_pairs": res["n_pairs"],
                         "mantel_rho": res["r"], "p": res["p"],
                         "ceiling": ceiling})
            print(f"    {stage:<9} rho={res['r']:+.3f}  p={res['p']:.4f}"
                  + (f"  ceiling={ceiling:.2f}" if np.isfinite(ceiling) else ""))

        # ---- untrained floor from base pseudo-maps ---------------------
        floor = []
        if not frames["base"].empty:
            for _ in range(args.n_pseudo):
                pr = pseudo_map_profiles(rsa, frames["base"], len(present),
                                         present, rng)
                if pr is None or pr.isna().any().any():
                    continue
                Dh0 = rsa.profile_rdm(pr.values, args.behav_metric)
                floor.append(rsa.spearman(rsa.upper(Db), rsa.upper(Dh0)))
        if floor:
            floor = np.asarray(floor, float)
            lo, hi = np.percentile(floor, [2.5, 97.5])
            rows.append({"instrument": inst, "stage": "untrained",
                         "n_maps": len(present), "n_pairs": len(rsa.upper(Db)),
                         "mantel_rho": float(floor.mean()),
                         "p": np.nan, "ceiling": np.nan,
                         "floor_lo": float(lo), "floor_hi": float(hi),
                         "n_pseudo": int(len(floor))})
            print(f"    untrained rho={floor.mean():+.3f}  "
                  f"95% of {len(floor)} base partitions in "
                  f"[{lo:+.3f}, {hi:+.3f}]  <- the floor")
            for stage in ("halfway", "final"):
                r = [x for x in rows if x["instrument"] == inst
                     and x["stage"] == stage][0]["mantel_rho"]
                p_emp = (np.sum(np.abs(floor) >= abs(r)) + 1) / (len(floor) + 1)
                print(f"      {stage} vs floor: p={p_emp:.4f} "
                      f"({int(np.sum(np.abs(floor) >= abs(r)))} of "
                      f"{len(floor)} partitions reached |rho|)")
                for x in rows:
                    if x["instrument"] == inst and x["stage"] == stage:
                        x["p_vs_floor"] = float(p_emp)
        else:
            print(f"    no '{args.baseline}' rows: the untrained floor is "
                  f"skipped. Stage the baseline in (stage_with_base.py) to "
                  f"get it.")

        # ---- (b) halfway RDM vs final RDM ------------------------------
        res2 = rsa.mantel(rdms["halfway"], rdms["final"], n_perm=args.n_perm,
                          seed=args.seed)
        rows.append({"instrument": inst, "stage": "halfway_vs_final_rdm",
                     "n_maps": res2["n_maps"], "n_pairs": res2["n_pairs"],
                     "mantel_rho": res2["r"], "p": res2["p"]})
        print(f"    RDM(halfway) vs RDM(final): rho={res2['r']:+.3f} "
              f"p={res2['p']:.4f}   <- is the PATTERN already there?")

        # ---- (c) trajectory --------------------------------------------
        if not args.no_trajectory:
            base_prof = None
            if not frames["base"].empty:
                base_prof = (frames["base"].groupby("item")["score"].mean()
                             .reindex(profs["final"].columns).values)
            stack, labels = [], []
            for stage in ("halfway", "final"):
                for n in present:
                    stack.append(profs[stage].loc[n].values)
                    labels.append((stage, n))
            if base_prof is not None and not np.isnan(base_prof).any():
                stack.append(base_prof)
                labels.append(("untrained", args.baseline))
            P = np.vstack(stack)
            D = rsa.profile_rdm(P, args.behav_metric)
            Y = rsa.classical_mds(D, k=2)
            for (stage, n), (x, y) in zip(labels, Y):
                traj_rows.append({"instrument": inst, "stage": stage, "map": n,
                                  "mds1": float(x), "mds2": float(y)})

    if not rows:
        sys.exit("No instrument produced a stepwise result.")
    res_df = pd.DataFrame(rows)
    res_df.to_csv(out / "rsa_stepwise_results.csv", index=False)
    if traj_rows:
        pd.DataFrame(traj_rows).to_csv(out / "rsa_trajectory_mds.csv", index=False)

    # ---- figure (a): rho by stage ---------------------------------------
    insts = [i for i in args.instruments
             if (res_df["instrument"] == i).any()]
    fig, axes = plt.subplots(1, len(insts), squeeze=False,
                             figsize=(3.6 * len(insts), 3.8))
    order = ["untrained", "halfway", "final"]
    for c, inst in enumerate(insts):
        ax = axes[0][c]
        g = res_df[res_df["instrument"] == inst].set_index("stage")
        xs, ys = [], []
        for i, stage in enumerate(order):
            if stage not in g.index:
                continue
            r = g.loc[stage]
            xs.append(i); ys.append(float(r["mantel_rho"]))
            ax.scatter([i], [float(r["mantel_rho"])], s=70, zorder=4,
                       color=STAGE_COLOR[stage])
            if stage == "untrained" and "floor_lo" in r and pd.notna(r["floor_lo"]):
                ax.fill_between([-0.4, len(order) - 0.6],
                                [r["floor_lo"]] * 2, [r["floor_hi"]] * 2,
                                color="#cccccc", alpha=0.45, zorder=1,
                                label="untrained 95% band")
            if stage != "untrained" and pd.notna(r.get("p", np.nan)):
                ax.annotate(f"p={r['p']:.3g}", (i, float(r["mantel_rho"])),
                            xytext=(6, 6), textcoords="offset points", fontsize=8)
            if pd.notna(r.get("ceiling", np.nan)):
                ax.scatter([i], [float(r["ceiling"])], marker="_", s=220,
                           color="#cc3311", zorder=5)
        ax.plot(xs, ys, color="#333333", lw=1.4, zorder=3)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order)
        ax.set_xlim(-0.4, len(order) - 0.6)
        ax.set_ylabel("Mantel rho (brain RDM vs behaviour RDM)", fontsize=8)
        ax.set_title(inst.upper(), fontsize=10)
        ax.grid(axis="y", lw=0.4, alpha=0.35)
    axes[0][0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle("Brain-behaviour correspondence by training stage\n"
                 "(red dashes: split-half reliability ceiling)",
                 fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = out / "rsa_by_stage.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    produced.append(p)

    # ---- figure (c): trajectory -----------------------------------------
    if traj_rows:
        td = pd.DataFrame(traj_rows)
        insts_t = sorted(td["instrument"].unique())
        fig, axes = plt.subplots(1, len(insts_t), squeeze=False,
                                 figsize=(4.4 * len(insts_t), 4.2))
        for c, inst in enumerate(insts_t):
            ax = axes[0][c]
            g = td[td["instrument"] == inst]
            b = g[g["stage"] == "untrained"]
            for mp in sorted(g[g["stage"] == "final"]["map"].unique()):
                pts = []
                if not b.empty:
                    pts.append((float(b["mds1"].iloc[0]), float(b["mds2"].iloc[0])))
                for stage in ("halfway", "final"):
                    r = g[(g["stage"] == stage) & (g["map"] == mp)]
                    if not r.empty:
                        pts.append((float(r["mds1"].iloc[0]),
                                    float(r["mds2"].iloc[0])))
                if len(pts) < 2:
                    continue
                xs, ys = zip(*pts)
                ax.plot(xs, ys, lw=1.1, alpha=0.75, color="#4c9bd6", zorder=2)
                ax.scatter([xs[-1]], [ys[-1]], s=42, color="#1f4e79", zorder=4)
                ax.annotate(mp, (xs[-1], ys[-1]), fontsize=6.5,
                            xytext=(4, 4), textcoords="offset points")
            if not b.empty:
                ax.scatter([float(b["mds1"].iloc[0])], [float(b["mds2"].iloc[0])],
                           s=90, marker="s", color="#9e9e9e", zorder=5,
                           label="untrained")
                ax.legend(frameon=False, fontsize=7)
            ax.set_title(inst.upper(), fontsize=10)
            ax.set_xlabel("MDS 1"); ax.set_ylabel("MDS 2")
        fig.suptitle("Behavioural profile trajectory, untrained -> halfway -> "
                     "final\n(illustration: MDS axes are not identifiable)",
                     fontweight="bold", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        p = out / "rsa_trajectory.png"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        produced.append(p)

    print("\n" + "=" * 78)
    print(f"  {out / 'rsa_stepwise_results.csv'}")
    for p in produced:
        print(f"  {p}")
    print("\nHow to read it: the untrained band is where an RSA of the frozen "
          "model lands.\nA rho outside that band at halfway means the "
          "correspondence is already forming;\nrho rising from halfway to final "
          "is the dose-response. The halfway-vs-final RDM\nrow says whether the "
          "distance PATTERN is the same at both stages, which is what\nwould "
          "justify adding checkpoints as extra RSA rows.")
    print("\nCAVEAT: with 9 maps a Mantel rho is estimated from 36 pairs. "
          "Differences\nbetween stages are not themselves tested here; treat "
          "the trend as descriptive\nunless the stages sit on opposite sides "
          "of the untrained band.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
