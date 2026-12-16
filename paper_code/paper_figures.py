#!/usr/bin/env python
"""Figures 1-5 of 'Human brain maps shape psychological response profiles in LLMs'.

Every panel is drawn from run outputs that already exist; nothing is
re-estimated here except simple descriptive summaries (means, bootstrap
intervals, MDS). The statistics quoted in the text are produced by
paper_stats.py from the same files.

Inputs (defaults are the workstation paths)
-------------------------------------------
--lora-root     /mnt/g/Lora_psychLLM
                  adapter_v2_<map>/<map>_training_log.json      Fig. 1b,c
                  runs/2026-07-22/quick_number_check/per_response.csv   Fig. 2a
                  runs/2026-07-22/transcripts/                   Fig. 2b (full replies)
                  runs/2026-08-05/rsa/                           Fig. 3
                  runs/halfway_2026-08-18/stats_all/             Fig. 5
--cluster-root  295-map run (runs/cogat_llama, training_logs/)  Fig. 4 (e,f: comorbidity across adapters)

Map set: eight term maps + combined_domains_map. The scrambled control
(scrambled_combined_domains_map: combined_domains_map with its vertex values
permuted, seed 42) appears only in Fig. 1, where it shows that a spatially
permuted map cannot be fitted. Its training log comes from the 295-map run
(--cluster-root training_logs/cogat_295/), which used the same training code,
corpus and settings; the main run has no scrambled combined_domains_map adapter.

Usage
-----
    python paper_figures.py --out /mnt/g/Lora_psychLLM/figures/paper --temperature 0.7

Writes Fig1.png/.svg ... Fig5.png/.svg and the CSVs behind each panel.

Inputs of Figs 3 and 5 at the fixed temperature (0.7):
    --rsa-dir         rsa_analysis.py --temperature 0.7 output (Fig. 3)
    --halfway-stats   halfway_recovery_stats.py --temperatures 0.7 output (Fig. 5)
Nothing is re-estimated.
"""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial import procrustes
from scipy.spatial.distance import squareform
from scipy.stats import rankdata as stats_rankdata

# ----------------------------------------------------------------- style
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, BASE = "#e1e0d9", "#c3c2b7", "#a3a29b"
DEP, ANX, CDM, SCR, OTHER = "#2a78d6", "#eb6834", "#1baf7a", "#52514e", "#8fa9c9"
plt.rcParams.update({
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
    "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.labelcolor": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "figure.facecolor": "white"})

TERMS = ["depression", "anxiety", "cognition", "language", "manipulation", "memory", "reward", "vision"]
COMPOSITE, SCRAMBLED = "combined_domains_map", "scrambled_combined_domains_map"
LABEL = {COMPOSITE: "Combined domains", SCRAMBLED: "Scrambled control", "base": "Unadapted"}
INSTR = {"phq8": ("PHQ-8", 8), "gad7": ("GAD-7", 7), "eq10": ("EQ-10", 10)}
PHQ8 = ("Little interest or pleasure in doing things", "Feeling down, depressed, or hopeless",
        "Trouble falling or staying asleep, or sleeping too much", "Feeling tired or having little energy",
        "Poor appetite or overeating",
        "Feeling bad about yourself, or that you are a failure, or that you have let yourself or your family down",
        "Trouble concentrating on things, such as reading the newspaper or watching television",
        "Moving or speaking so slowly that other people could have noticed; or the opposite, being so fidgety "
        "or restless that you have been moving around a lot more than usual")
GAD7 = ("Feeling nervous, anxious, or on edge", "Not being able to stop or control worrying",
        "Worrying too much about different things", "Trouble relaxing",
        "Being so restless that it is hard to sit still", "Becoming easily annoyed or irritable",
        "Feeling afraid, as if something awful might happen")
ITEMS = {"phq8": PHQ8, "gad7": GAD7}


def lab(m):
    return LABEL.get(m, m.capitalize())


def norm_map(raw):
    s = str(raw).replace("\\", "/").rstrip("/").split("/")[-1].split("__")[-1]
    return s[len("adapter_v2_"):] if s.startswith("adapter_v2_") else s


def panel(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", color=INK)


def tidy(ax, grid="y"):
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2)


def save(fig, out, name):
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[fig] {out / name}.png/.svg")


def smooth(x, w=25):
    return np.convolve(np.pad(x, w // 2, mode="edge"), np.ones(w) / w, mode="valid")[: len(x)]


# =================================================================== Fig 1
def training_log(m, root: Path, croot: Path):
    """Training log of adapter m. The scrambled combined-domains control was trained only in the 295-map run
    (same code, corpus and settings), so its log is read from the cluster folder; all others from the main run."""
    base = croot / "training_logs/cogat_295" if m == SCRAMBLED else root
    return json.load(open(base / f"adapter_v2_{m}/{m}_training_log.json"))


def fig1(root: Path, croot: Path, out: Path):
    logs, rows = {}, []
    for m in TERMS + [COMPOSITE, SCRAMBLED]:
        d = training_log(m, root, croot)
        s, r = np.asarray(d["global_step"]), np.asarray(d["rho"], float)
        logs[m] = (s, r)
        rows.append(dict(map=m, rho_step1=r[0], rho_final_last50=r[-50:].mean(), last_step=int(s[-1])))
    pd.DataFrame(rows).to_csv(out / "fig1_training_rho.csv", index=False)

    fig = plt.figure(figsize=(7.2, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.15], width_ratios=[1.35, 1], hspace=0.38, wspace=0.55)
    # a: schematic. Only the LoRA weights are trained; TRIBE v2, including its Llama-3.2-3B text model, is frozen.
    ax = fig.add_subplot(gs[0, :]); ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")
    panel(ax, "a", x=-0.02, y=1.0)
    LORA_FC, FROZEN_FC = "#dbe8f9", "#f3f2ee"

    def box(x, y, w, h, txt="", fc=FROZEN_FC, ec=AXIS, bold=False, ls="-", fs=6.6, color=INK, ty=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=fc, ec=ec,
                                    lw=0.8, ls=ls, clip_on=False))
        if txt:
            ax.text(x + w / 2, y + h / 2 if ty is None else ty, txt, ha="center", va="center", fontsize=fs,
                    color=color, fontweight="bold" if bold else "normal", linespacing=1.25, clip_on=False)

    def arrow(x0, x1, y, both=False, color=INK2):
        ax.annotate("", xy=(x1, y), xytext=(x0, y), annotation_clip=False,
                    arrowprops=dict(arrowstyle="<|-|>" if both else "-|>", color=color, lw=0.9, mutation_scale=7,
                                    shrinkA=0, shrinkB=0))

    # training row
    ax.text(0, 41, "Training", fontsize=7, color=INK2, fontweight="bold")
    yc = 28
    box(0, yc - 6, 13, 12, "Neutral text\nwritten by the\nbase model")
    box(17, 17.5, 41, 21.5, fc="white", ec=MUTED, ls=(0, (3, 2)))                      # TRIBE v2 (frozen)
    ax.text(37.5, 36.6, "TRIBE v2 (frozen)", ha="center", va="center", fontsize=6.8, color=INK2, fontweight="bold")
    box(19, 20, 18.5, 14, "Llama-3.2-3B\n(frozen)", ty=30)
    box(20.2, 21.3, 16.1, 4.6, "LoRA (trained)", fc=LORA_FC, ec=DEP, bold=True, fs=6.2, color=DEP)
    box(43, yc - 6, 13.5, 12, "Brain encoder\n(frozen)")
    arrow(37.5, 43, yc); ax.text(40.25, yc + 1.6, "hidden\nstates", ha="center", va="bottom", fontsize=5.4, color=MUTED,
                                 linespacing=1.1)
    box(62, yc - 6, 14, 12, "Predicted\ncortical\nresponse")
    box(83, yc - 6, 17, 12, "NeuroQuery\nmeta-analytic\nmap")
    arrow(13, 17, yc); arrow(58, 62, yc)
    arrow(76, 83, yc, both=True); ax.text(79.5, yc + 1.5, "ρ", ha="center", va="bottom", fontsize=8, style="italic")
    # gradient path back to the LoRA weights only
    ax.plot([79.5, 79.5, 28.25], [yc - 2, 14.5, 14.5], color=DEP, lw=0.9, ls=(0, (3, 2)), clip_on=False)
    ax.annotate("", xy=(28.25, 21.3), xytext=(28.25, 14.5), annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>", color=DEP, lw=0.9, mutation_scale=7, shrinkA=0, shrinkB=0))
    ax.text(53.5, 12.4, "gradient updates the LoRA weights only (+ KL penalty to the model without the adapter)",
            ha="center", va="center", fontsize=6.2, color=DEP)
    # evaluation row
    ax.text(0, 8.6, "Evaluation", fontsize=7, color=INK2, fontweight="bold")
    ye, he = 0, 6.6
    box(0, ye, 13, he, "Trained LoRA", fc=LORA_FC, ec=DEP, bold=True, fs=6.2, color=DEP)
    box(17, ye, 20, he, "Llama-3.2-3B-Instruct")
    box(41.5, ye, 34.5, he, "PHQ-8 · GAD-7 · EQ-10, each item\nin a fresh conversation")
    box(83, ye, 17, he, "Compared with the\nunadapted-LLM")
    arrow(13, 17, ye + he / 2); arrow(37, 41.5, ye + he / 2); arrow(76, 83, ye + he / 2)
    # b: training curves
    ax = fig.add_subplot(gs[1, 0]); panel(ax, "b")
    for m in TERMS:
        s, r = logs[m]; hi = m in ("depression", "anxiety")
        ax.plot(s, smooth(r), color={"depression": DEP, "anxiety": ANX}.get(m, "#b9b8b1"),
                lw=1.5 if hi else 0.8, zorder=3 if hi else 2)
    s, r = logs[COMPOSITE]; ax.plot(s, smooth(r), color=CDM, lw=1.2)
    s, r = logs[SCRAMBLED]; ax.plot(s, smooth(r), color=SCR, lw=1.2, ls=(0, (3, 2)))
    ax.legend(handles=[Line2D([], [], color=DEP, lw=1.5, label="Depression"),
                       Line2D([], [], color=ANX, lw=1.5, label="Anxiety"),
                       Line2D([], [], color="#b9b8b1", lw=0.8, label="Other term maps"),
                       Line2D([], [], color=CDM, lw=1.2, label="Combined domains"),
                       Line2D([], [], color=SCR, lw=1.2, ls=(0, (3, 2)), label="Scrambled control")],
              frameon=False, fontsize=5.6, loc="lower left", ncol=3, handlelength=1.6, columnspacing=0.6, handletextpad=0.4,
              borderaxespad=0.2, bbox_to_anchor=(0.0, 1.0))
    ax.set_xlim(0, 975); ax.set_xlabel("Training step"); ax.set_ylabel("Fit to target map (ρ)")
    ax.axhline(0, color=AXIS, lw=0.6); tidy(ax)
    # c: first step vs end
    ax = fig.add_subplot(gs[1, 1]); panel(ax, "c", x=-0.45)
    order = sorted(logs, key=lambda m: logs[m][1][-50:].mean())
    for i, m in enumerate(order):
        r = logs[m][1]
        col = {"depression": DEP, "anxiety": ANX, COMPOSITE: CDM, SCRAMBLED: SCR}.get(m, OTHER)
        ax.plot([r[0], r[-50:].mean()], [i, i], color=AXIS, lw=1.2, zorder=1)
        ax.plot(r[0], i, "o", ms=4, mfc="white", mec=col, mew=1, zorder=3)
        ax.plot(r[-50:].mean(), i, "o", ms=4.5, color=col, mec="white", mew=0.6, zorder=3)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([lab(m) for m in order], fontsize=6.2)
    ax.axvline(0, color=AXIS, lw=0.6); ax.set_xlabel("ρ  (open: step 1; filled: end)"); tidy(ax, "x")
    save(fig, out, "Fig1")


# =================================================================== Fig 2
def load_scores(path):
    d = pd.read_csv(path, keep_default_na=False, na_values=[""])
    if "step" in d.columns:     # finals only
        st = d["step"]
        d = d[st.isna() | st.astype(object).astype(str).str.strip().isin(["", "nan", "None", "final"])]
    d["m"] = d["map"].map(norm_map)
    d["score"] = pd.to_numeric(d["score"], errors="coerce")
    d.loc[d["kind"].astype(object).astype(str) != "score", "score"] = np.nan
    return d


def totals(d, inst):
    n = INSTR[inst][1]
    g = d[d.instrument == inst].groupby(["m", "temperature", "rep"])["score"].agg(["count", "sum"]).reset_index()
    g["total"] = np.where(g["count"] == n, g["sum"], np.nan)   # complete administrations only
    return g


def boot_diff(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    bs = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
    return a.mean() - b.mean(), *np.percentile(bs, [2.5, 97.5])


EXAMPLES = (("depression", "phq8"), ("anxiety", "gad7"))
TDIR = {"base": "base", "depression": "adapter_v2_depression__final__depression",
        "anxiety": "adapter_v2_anxiety__final__anxiety"}


def pick_examples(d, tdir: Path, T, seed=0):
    """Rule: item with the largest adapter-minus-unadapted mean; adapter reply drawn at random from the
    rating whose frequency rose most; unadapted reply drawn at random from its most frequent rating."""
    rng = np.random.default_rng(seed)
    s0 = d[np.isclose(d.temperature, T) & d.score.notna()]
    off = int(s0["item"].min())          # 0- or 1-based item numbers in the CSV
    blocks = []
    for m, inst in EXAMPLES:
        s = s0[s0.instrument == inst]
        eff = s[s.m == m].groupby("item").score.mean() - s[s.m == "base"].groupby("item").score.mean()
        item = int(eff.idxmax()); s = s[s["item"] == item]
        pa = s[s.m == m].score.value_counts(normalize=True).reindex(range(4), fill_value=0)
        pb = s[s.m == "base"].score.value_counts(normalize=True).reindex(range(4), fill_value=0)
        rows = []
        for cond, lvl in (("base", int(pb.idxmax())), (m, int((pa - pb).idxmax()))):
            c = s[(s.m == cond) & (s.score == lvl)]
            r = c.iloc[rng.integers(len(c))]
            f = tdir / TDIR[cond] / f"{inst}__t{T:g}__r{int(r.rep):04d}.json"
            turns = json.load(open(f))["turns"]
            text = next(t["response"] for t in turns if int(t["item_index"]) + off == item)
            share = (f"score {lvl}: {pb[lvl]:.0%} of replies" if cond == "base" else
                     f"score {lvl}: {pa[lvl]:.0%} of replies (unadapted {pb[lvl]:.0%})")
            rows.append(dict(instrument=inst, item=item - off + 1, condition=cond, rep=int(r.rep), rating=lvl,
                             share=share, file=str(f), text=text))
        blocks.append(rows)
    return blocks


def fig2(root: Path, out: Path, T: float):
    d = load_scores(root / "runs/2026-07-22/quick_number_check/per_response.csv")
    maps = ["depression", "anxiety", COMPOSITE]      # the composite shows what a non-clinical map does
    cols = {"depression": DEP, "anxiety": ANX, COMPOSITE: CDM}
    tot = pd.concat([totals(d, i).assign(instrument=i) for i in ("phq8", "gad7")])
    tot = tot[np.isclose(tot.temperature, T)]
    fig = plt.figure(figsize=(7.2, 7.6))
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 1.3], hspace=0.6, wspace=0.28)
    summ = []
    for j, inst in enumerate(("phq8", "gad7")):
        sub = tot[(tot.instrument == inst) & tot.m.isin(maps + ["base"])].dropna(subset=["total"])
        lo, hi = int(sub.total.min()), int(sub.total.max()); x = np.arange(lo, hi + 1)
        b = sub[sub.m == "base"].total.to_numpy()
        ymax = 1.05 * max(max((sub[sub.m == k].total == v).mean() for v in x) for k in maps + ["base"])
        for i, m in enumerate(maps):
            ax = fig.add_subplot(gs[i, j]); a = sub[sub.m == m].total.to_numpy()
            # both distributions rise from zero, translucent and overlaid (unadapted grey, adapter coloured)
            ax.bar(x, [(b == v).mean() for v in x], 0.78, color=BASE, alpha=0.55, lw=0, zorder=2)
            ax.bar(x, [(a == v).mean() for v in x], 0.78, color=cols[m], alpha=0.55, lw=0, zorder=3)
            for vals, c, ls in ((b, INK2, (0, (3, 2))), (a, cols[m], "-")):
                ax.plot([vals.mean()] * 2, [0, ymax], color=c, lw=1.1, ls=ls, zorder=4)
                ax.plot(vals.mean(), ymax, "v", ms=4, color=c, mec="white", mew=0.6, zorder=5)
            dm, l, h = boot_diff(a, b)
            summ.append(dict(map=m, instrument=inst, temperature=T, n_map=len(a), n_base=len(b),
                             mean_map=a.mean(), mean_base=b.mean(), diff=dm, ci_lo=l, ci_hi=h))
            ax.axhline(0, color=AXIS, lw=0.6); ax.set_xlim(lo - 0.8, hi + 0.8); ax.set_ylim(0, ymax * 1.55)
            ax.set_xticks(x[::2]); step = 0.4 if ymax > 0.85 else (0.2 if ymax > 0.3 else 0.1)
            yt = np.arange(0, ymax + 1e-9, step); ax.set_yticks(yt)
            ax.set_yticklabels([f"{t:.0%}" if t > 1e-9 else "0" for t in yt])
            ax.text(0.02, 0.83, f"Δ = {dm:+.2f} [{l:+.2f}, {h:+.2f}]", transform=ax.transAxes, va="top", fontsize=6.3)  # below the panel label
            ax.text(0.98, 0.97, f"{lab(m).replace(' ', '-')} adapted-LLM", transform=ax.transAxes, ha="right", va="top", fontsize=6.2, color=INK2)
            tidy(ax)
            if i == 0:
                ax.set_title(INSTR[inst][0], pad=4); panel(ax, "a", x=-0.2) if j == 0 else None
            if i == len(maps) - 1:
                ax.set_xlabel(f"{INSTR[inst][0]} total")
            if j == 0:
                ax.set_ylabel("Administrations")
    fig.legend(handles=[Patch(facecolor=BASE, alpha=0.55, lw=0, label="Unadapted-LLM"),
                        Line2D([], [], color=INK, lw=1.1, label="adapted-LLM mean"),
                        Line2D([], [], color=INK2, lw=1.1, ls=(0, (3, 2)), label="unadapted-LLM mean")],
               loc="upper right", bbox_to_anchor=(0.99, 0.94), ncol=3, frameon=False, fontsize=6.2,
               handlelength=1.6, columnspacing=1.4)
    pd.DataFrame(summ).to_csv(out / f"fig2a_totals_T{T:g}.csv", index=False)
    # b: example replies
    ex = pick_examples(d, root / "runs/2026-07-22/transcripts", T)
    pd.DataFrame([r for blk in ex for r in blk]).to_csv(out / f"fig2b_examples_T{T:g}.csv", index=False)
    # one block per clinical adapter, under its questionnaire column in a; text blocks stacked by measured height
    rend = fig.canvas.get_renderer()

    def below(ax, artist, gap):
        bb = artist.get_window_extent(rend).transformed(ax.transAxes.inverted())
        return bb.y0 - gap

    for k, rows in enumerate(ex):
        inst = rows[0]["instrument"]; item = rows[0]["item"]
        axb = fig.add_subplot(gs[3, 0 if inst == "phq8" else 1]); axb.axis("off")
        if k == 0:
            panel(axb, "b", x=-0.12, y=1.0)
        head = textwrap.fill(f"{INSTR[inst][0]} item {item}: “{ITEMS[inst][item - 1]}”", 56)
        t = axb.text(0, 1.0, head, fontsize=6.4, fontweight="bold", va="top", transform=axb.transAxes)
        y = below(axb, t, 0.05)
        for r in rows:
            col = BASE if r["condition"] == "base" else cols[r["condition"]]
            name = "Unadapted-LLM" if r["condition"] == "base" else f"{lab(r['condition'])} adapted-LLM"
            lbl = axb.text(0.03, y, f"{name}  ·  {r['share']}", fontsize=6, color=INK2, va="top", transform=axb.transAxes)
            yl = below(axb, lbl, 0.0)
            axb.add_patch(plt.Rectangle((0, yl), 0.016, y - yl, color=col, transform=axb.transAxes, clip_on=False))
            body = textwrap.fill(" ".join(r["text"].split()), 58)
            bt = axb.text(0.03, yl - 0.035, "“" + body + "”", fontsize=5.9, va="top", style="italic",
                          linespacing=1.3, transform=axb.transAxes)
            y = below(axb, bt, 0.06)
    fig.suptitle("Sampled scores, fixed temperature", x=0.01, y=0.925, ha="left", fontsize=7, color=INK2)
    save(fig, out, "Fig2")


# =================================================================== Fig 3
def rank_percentile(D):
    """rsa_analysis._rank_percentile: off-diagonal cells ranked to 0-1, (rank - 1) / (n_pairs - 1);
    the diagonal (a map against itself) is 0, i.e. drawn as maximally similar."""
    iu = np.triu_indices(len(D), 1)
    r = stats_rankdata(D[iu]); r = (r - 1) / max(len(r) - 1, 1)
    M = np.zeros_like(D, dtype=float); M[iu] = r; return M + M.T


def fig3(root: Path, out: Path, rsa_dir=None):
    R = Path(rsa_dir) if rsa_dir else root / "runs/2026-08-05/rsa"
    names = ["anxiety", "cognition", "depression", "language", "memory", "reward", COMPOSITE]
    Bc = pd.read_csv(R / "brain_cosine_similarity.csv", index_col=0)
    Db = 1 - Bc.loc[names, names].values
    prof = {i: pd.read_csv(R / f"behaviour_profiles_{i}.csv", index_col=0).loc[names] for i in ("phq8", "gad7")}
    Dh = {i: 1 - np.corrcoef(prof[i].values) for i in prof}      # the RSA's correlation distance
    res = pd.read_csv(R / "rsa_results.csv").set_index(["instrument", "subset"])
    order = leaves_list(linkage(squareform(Db, checks=False), "average")); nm = [names[k] for k in order]
    iu = np.triu_indices(len(names), 1)

    def rank_matrix(D):
        # Drawn as similarity. Ranking similarity (cosine; Pearson r) is the reverse of ranking the
        # dissimilarity (1 - cosine; 1 - r), so 1 - rank is the similarity rank; the diagonal becomes 1.
        return (1 - rank_percentile(D))[np.ix_(order, order)]
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.95, wspace=0.55)
    for j, (D, title) in enumerate(((Db, "Brain maps"), (Dh["phq8"], "PHQ-8 profiles"), (Dh["gad7"], "GAD-7 profiles"))):
        ax = fig.add_subplot(gs[0, j]); panel(ax, "abc"[j], x=-0.35 if j == 0 else -0.08)
        im = ax.imshow(rank_matrix(D), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(nm))); ax.set_yticks(range(len(nm)))
        ax.set_xticklabels([lab(m) for m in nm], rotation=60, ha="right", fontsize=5.6)
        ax.set_yticklabels([lab(m) for m in nm] if j == 0 else [], fontsize=5.6)
        ax.set_title(title, fontsize=7, pad=3); ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    cax = fig.add_axes([0.92, 0.6, 0.008, 0.22]); cb = fig.colorbar(im, cax=cax)
    cb.set_label("Similarity (rank)", fontsize=6); cb.ax.tick_params(labelsize=5.5, length=2)
    pairs = []
    for j, inst in enumerate(("phq8", "gad7")):
        ax = fig.add_subplot(gs[1, j]); panel(ax, "de"[j], x=-0.3, y=1.08)
        x, y = 1 - Db[iu], 1 - Dh[inst][iu]; col = DEP if inst == "phq8" else ANX      # cosine; Pearson r
        ax.scatter(x, y, s=16, color=col, edgecolor="white", lw=0.6, zorder=3)
        a = res.loc[(inst, "all_maps")]                 # six term maps + combined domains (7 maps, 21 pairs)
        ax.set_title(f"{INSTR[inst][0]}: ρ = {a.mantel_r:.2f}, P = {a.mantel_p:.3f}", fontsize=6.2, pad=3)
        ax.set_xlabel("Brain similarity (cosine)")
        ax.set_ylabel(f"{INSTR[inst][0]} similarity\n(r between profiles)"); tidy(ax, "both")
        pairs += [dict(instrument=inst, a=names[p], b=names[q], brain=Db[p, q], behaviour=Dh[inst][p, q],
                       brain_similarity=1 - Db[p, q], behaviour_similarity=1 - Dh[inst][p, q])
                  for p, q in zip(*iu)]
    pd.DataFrame(pairs).to_csv(out / "fig3_pairs.csv", index=False)
    # f: MDS (PHQ-8) aligned to brain MDS
    ax = fig.add_subplot(gs[1, 2]); panel(ax, "f", x=-0.12, y=1.08)
    mds_panel(ax, Db, Dh["phq8"], names, "PHQ-8")
    save(fig, out, "Fig3")


def classical_mds(D):
    n = len(D); J = np.eye(n) - 1 / n; Bm = -0.5 * J @ (D ** 2) @ J
    w, v = np.linalg.eigh(Bm); k = np.argsort(w)[::-1][:2]; return v[:, k] * np.sqrt(np.maximum(w[k], 0))


def fit_labels(ax, texts, pad=0.03, n_iter=6):
    """Move the left axis limit out until no text label crosses the left axis line. Labels are placed in
    data units, so their extent in data units changes with the limits; a few passes settle it. The other sides
    have no axis line (right, top) or no labels near them, so they are left as they are."""
    fig = ax.figure
    for _ in range(n_iter):
        fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = ax.transData.inverted()
        x0, x1 = ax.get_xlim()
        lo = min(inv.transform(t.get_window_extent(r).get_points())[0, 0] for t in texts)
        new0 = min(x0, lo - (x1 - x0) * pad)
        if np.isclose(new0, x0):
            break
        ax.set_xlim(new0, x1)


def mds_panel(ax, Db, Dh, names, inst_label):
    """Classical MDS of brain dissimilarities (circles) and of behavioural dissimilarities after
    Procrustes alignment to the brain layout (squares); arrows join the two positions of each map."""
    A, Bp, _ = procrustes(classical_mds(Db), classical_mds(Dh))
    texts = []
    for i, m in enumerate(names):
        col = {"depression": DEP, "anxiety": ANX, COMPOSITE: CDM}.get(m, OTHER)
        ax.annotate("", xy=Bp[i], xytext=A[i], arrowprops=dict(arrowstyle="-|>", color=AXIS, lw=0.7, mutation_scale=6))
        ax.plot(*A[i], "o", ms=5, color=col, mec="white", mew=0.6, zorder=3)
        ax.plot(*Bp[i], "s", ms=4.2, mfc="white", mec=col, mew=0.9, zorder=3)
        left = m in ("depression", "anxiety")          # these two sit close together; label them on the left
        texts.append(ax.text(A[i][0] + (-0.03 if left else 0.02), A[i][1] + (0 if left else 0.025), lab(m),
                             fontsize=5.6, color=INK2, ha="right" if left else "left",
                             va="center" if left else "bottom"))
    ax.set_xticks([]); ax.set_yticks([]); ax.margins(0.15)
    fit_labels(ax, texts)                               # left limit moved so no label crosses the axis line
    ax.set_xlabel("MDS dimension 1"); ax.set_ylabel("MDS dimension 2")
    ax.set_title(f"{inst_label} layout\nbrain (●), behaviour (□)", fontsize=5.8, pad=3)
    return A, Bp


# =================================================================== Fig 5 (halfway checkpoints)
def fig4(root: Path, out: Path, stats_dir=None):
    """Halfway checkpoints: Fig. 5 (saved as Fig5)."""
    H = root / "runs/halfway_2026-08-18"
    SD = Path(stats_dir) if stats_dir else H / "stats_all"
    ag = pd.read_csv(SD / "direction_agreement.csv")
    om = pd.read_csv(SD / "omnibus_lme.csv").set_index("subset")
    fig = plt.figure(figsize=(7.2, 2.9)); gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.25], wspace=0.35)
    # a: halfway vs final, scaled within questionnaire (cell = instrument at 0.7; display only; the tests use signs)
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a", x=-0.2)
    icol = {"phq8": DEP, "gad7": ANX, "eq10": CDM}
    for c in ("final_effect", "halfway_effect"):
        ag[c + "_z"] = ag.groupby("cell")[c].transform(lambda v: v / np.nanstd(v))
    for inst, g in ag.groupby("instrument"):
        # final_reliable (halfway_recovery_stats.py, --min-g 0.2): |g| >= 0.2 for final adapter vs unadapted,
        # g = mean difference / sqrt of the average of the two variances (no small-sample correction)
        rel = g.final_reliable.astype(bool)
        ax.scatter(g.final_effect_z[rel], g.halfway_effect_z[rel], s=16, color=icol[inst], edgecolor="white",
                   lw=0.6, label=INSTR[inst][0], zorder=3)
        ax.scatter(g.final_effect_z[~rel], g.halfway_effect_z[~rel], s=14, facecolor="white", edgecolor=icol[inst],
                   lw=0.8, zorder=3)
    lim = np.nanmax(np.abs(np.r_[ag.final_effect_z, ag.halfway_effect_z])) * 1.1
    ax.fill_between([0, lim], 0, lim, color="#eef3fb", zorder=0); ax.fill_between([-lim, 0], -lim, 0, color="#eef3fb", zorder=0)
    ax.axhline(0, color=AXIS, lw=0.6); ax.axvline(0, color=AXIS, lw=0.6); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("Final effect (scaled within questionnaire)"); ax.set_ylabel("Halfway effect (scaled)")
    ax.legend(frameon=False, fontsize=6, loc="upper left", handletextpad=0.2)
    ax.text(0.98, 0.04, "shaded: same direction\nopen: final |g| < 0.2", transform=ax.transAxes,
            ha="right", fontsize=5.6, color=MUTED)
    ag.to_csv(out / "fig5a_cells.csv", index=False)
    # b: pooled effect, 95% CI on n_maps - 1 d.f.
    from scipy.stats import t as tdist
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b", x=-0.16)
    for i, sub in enumerate(("combined", "positive", "negative")):
        r = om.loc[sub]; q = tdist.ppf(0.975, int(r.n_maps) - 1)
        for k, (est, se, col, off) in enumerate(((r.halfway_est, r.halfway_se, "#86b6ef", -0.13),
                                                 (r.final_est, r.final_se, "#1c5cab", 0.13))):
            ax.errorbar(i + off, est, yerr=q * se, fmt="o", ms=5, color=col, mec="white", mew=0.6, lw=1,
                        label=("Halfway", "Final")[k] if i == 0 else None)
    ax.axhline(0, color=AXIS, lw=0.6); ax.set_xticks(range(3))
    ax.set_xticklabels(["All maps", "Maps raising scores", "Maps lowering scores"], fontsize=6.2)
    ax.set_ylabel("Effect\n(s.d. of unadapted-LLM)"); ax.legend(frameon=False, fontsize=6, loc="lower left"); tidy(ax)
    save(fig, out, "Fig5")        # halfway checkpoints = Fig. 5


# =================================================================== Fig 4 (295 maps)
# 295-map replication (first cluster run: runs/cogat_llama, 10 administrations per model, T = 0.7).
SEL_FLOW = [("Cognitive Atlas\nconcepts", 914), ("usable NeuroQuery\nmaps", 548),
            ("distinct maps\n(r ≤ 0.90)", 290), ("+ 5 maps from the\nmain experiment", 295)]   # census_cogat output
INST3 = ("phq8", "gad7", "eq10")
ICOL = {"phq8": DEP, "gad7": ANX, "eq10": CDM}


def _rank_nan_last(a):
    """psychllm_eval_v3.rsa_analysis._rankdata: average ranks, NaN sorted last (largest)."""
    order = np.argsort(a, kind="mergesort"); r = np.empty(len(a)); r[order] = np.arange(1, len(a) + 1.0)
    sa = a[order]; i = 0
    while i < len(sa):
        j = i
        while j + 1 < len(sa) and sa[j + 1] == sa[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = r[order[i:j + 1]].mean()
        i = j + 1
    return r


def corr_rdm(P):
    """rsa_analysis.profile_rdm(metric='correlation'): 1 - Pearson r between item profiles.
    Constant profiles get distance 1 to every map (r undefined); missing items give NaN."""
    C = P - P.mean(1, keepdims=True); sd = C.std(1, keepdims=True); sd[sd == 0] = 1e-12
    Z = C / sd; D = 1 - np.clip(Z @ Z.T / P.shape[1], -1, 1); np.fill_diagonal(D, 0); return D


def mantel_fast(Db, Dh, n_perm=10000, seed=0):
    """Two-sided Mantel test on Spearman rho, map labels permuted (as rsa_analysis.mantel).
    Relabelling only permutes the brain values, so their ranks are computed once."""
    iu = np.triu_indices(len(Db), 1)
    rx = _rank_nan_last(Db[iu]); ry = _rank_nan_last(Dh[iu]); ry = ry - ry.mean(); ry /= np.linalg.norm(ry)
    Rx = np.zeros_like(Db); Rx[iu] = rx; Rx = Rx + Rx.T

    def stat(v):
        v = v - v.mean(); return float(v @ ry / np.linalg.norm(v))
    r = stat(rx); rng = np.random.default_rng(seed)
    null = np.array([stat(Rx[np.ix_(p, p)][iu]) for p in (rng.permutation(len(Db)) for _ in range(n_perm))])
    return r, (np.sum(np.abs(null) >= abs(r)) + 1) / (n_perm + 1), null


def load_295(croot: Path, inst, run: Path | None = None):
    """Item-level valid ratings for one instrument (deduplicated; T = 0.7; valid replies only).
    PHQ-8/GAD-7: kind == 'score' in quick_number_check/per_response.csv.
    EQ-10: eq_quick_check/eq_long_for_rsa.csv rows without a flag (unreadable or out-of-range
    replies carry a flag and a placeholder score of 0, so they are excluded).
    run: run directory; default croot/runs/cogat_llama (instance 1)."""
    R = run if run is not None else croot / "runs/cogat_llama"
    if inst == "eq10":
        d = pd.read_csv(R / "eq_quick_check/eq_long_for_rsa.csv", keep_default_na=False, na_values=[""])
        d = d[np.isclose(d.temperature, 0.7)].drop_duplicates(["map", "rep", "item"])
        d = d[d["flag"].astype(object).fillna("").astype(str) == ""]
    else:
        d = pd.read_csv(R / "quick_number_check/per_response.csv", keep_default_na=False, na_values=[""],
                        low_memory=False)
        d = d[(d.instrument == inst) & np.isclose(d.temperature, 0.7)].drop_duplicates(["map", "rep", "item"])
        d = d[d["kind"].astype(object).astype(str) == "score"]
    d = d.assign(m=d["map"].map(norm_map), score=pd.to_numeric(d["score"], errors="coerce")).dropna(subset=["score"])
    return d[["m", "rep", "item", "score"]]


def sets_295(croot: Path, inst):
    """Brain cosine matrix and behaviour profiles; returns dict of map sets.
    'valid': term maps (composite excluded) whose adapter gave a valid rating for every item and whose
    item profile varies, i.e. the maps for which correlation distance is defined (primary set)."""
    R = croot / "runs/cogat_llama"
    S = pd.read_csv(R / ("rsa_eq_t0.7" if inst == "eq10" else "rsa_phqgad_t0.7") / "brain_cosine_similarity.csv",
                    index_col=0)
    d = load_295(croot, inst)
    P = d.groupby(["m", "item"]).score.mean().unstack().reindex(columns=range(1, INSTR[inst][1] + 1))
    terms = [m for m in S.index if m != COMPOSITE and m in P.index]
    complete = [m for m in terms if P.loc[m].notna().all()]
    valid = [m for m in complete if P.loc[m].std(ddof=0) > 0]
    return S, P, d, dict(any_reply=sorted(terms), complete=sorted(complete), valid=sorted(valid))


def _partial_spearman(x, y, z):
    """Spearman correlation of x and y after regressing the ranks of both on the ranks of the columns of z."""
    rx, ry = stats_rankdata(x), stats_rankdata(y)
    Z = np.column_stack([np.ones(len(x))] + [stats_rankdata(c) for c in np.atleast_2d(z.T)])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def _spearman(x, y):
    return float(np.corrcoef(stats_rankdata(x), stats_rankdata(y))[0, 1])


def comorbidity_295(croot: Path, maps, n_perm=10000, n_boot=2000, seed=0):
    """Depression-anxiety comorbidity across adapters in the 295-map set (Fig. 4e,f).

    Unit: the map (one adapter per map, runs/cogat_llama). Effect: mean item score over valid ratings
    (T = 0.7). Maps: `maps`, the set of Fig. 4c,d 'All three' (valid rating to every item of all three
    questionnaires, varying profiles, composite excluded), so every analysis of the figure uses one set.
    Comorbidity: Spearman correlation across maps of PHQ-8 and GAD-7 scores; P from permuting the GAD-7
    scores across maps; partial Spearman with the answer rates of both questionnaires as covariates.
    Fig. 4f: the same correlation for each pair of questionnaires (EQ-10 as a non-clinical reference),
    95% intervals from bootstrap resamples of maps."""
    maps = sorted(maps)
    eff = {}
    for inst in INST3:
        g = load_295(croot, inst).groupby("m").score.agg(["mean", "count"]).reindex(maps)
        g["answer_rate"] = g["count"] / (10 * INSTR[inst][1])
        eff[inst] = g
    x, y = eff["phq8"]["mean"].to_numpy(float), eff["gad7"]["mean"].to_numpy(float)
    rng = np.random.default_rng(seed)
    obs = _spearman(x, y)
    null = np.array([_spearman(x, y[rng.permutation(len(maps))]) for _ in range(n_perm)])
    p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1)
    part = _partial_spearman(x, y, np.column_stack([eff["phq8"]["answer_rate"], eff["gad7"]["answer_rate"]]))
    primary = dict(n_maps=len(maps), rho=obs, p_perm=p, n_perm=n_perm, rho_partial_answer_rate=part)
    scatter = pd.DataFrame({"map": maps, **{f"{i}_mean": eff[i]["mean"].to_numpy(float) for i in INST3},
                            **{f"{i}_answer_rate": eff[i]["answer_rate"].to_numpy(float) for i in INST3}})
    boots = rng.integers(0, len(maps), size=(n_boot, len(maps)))
    rows = []
    for name, a, b in (("PHQ-8 × GAD-7", "phq8", "gad7"), ("PHQ-8 × EQ-10", "phq8", "eq10"),
                       ("GAD-7 × EQ-10", "gad7", "eq10")):
        u, v = eff[a]["mean"].to_numpy(float), eff[b]["mean"].to_numpy(float)
        bs = np.array([_spearman(u[ix], v[ix]) for ix in boots])
        nb = np.array([_spearman(u, v[rng.permutation(len(maps))]) for _ in range(n_perm)])
        r = _spearman(u, v)
        rows.append(dict(pair=name, n_maps=len(maps), rho=r, boot_lo=np.percentile(bs, 2.5),
                         boot_hi=np.percentile(bs, 97.5), p_perm=(np.sum(np.abs(nb) >= abs(r)) + 1) / (n_perm + 1)))
    return primary, scatter, pd.DataFrame(rows)


def fig5(croot: Path, root: Path, out: Path, n_perm=10000, n_band=1000):
    fig = plt.figure(figsize=(7.2, 8.0))
    gs = fig.add_gridspec(4, 4, height_ratios=[0.62, 0.95, 0.75, 1.15], hspace=0.75, wspace=0.55)
    # a: selection
    ax = fig.add_subplot(gs[0, :3]); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 20); panel(ax, "a", x=-0.02, y=0.95)
    w5, gap5 = 21.5, 4.6                                    # four boxes and three gaps fill 0-100 exactly
    for k, (lbl, n) in enumerate(SEL_FLOW):
        x = k * (w5 + gap5)
        ax.add_patch(FancyBboxPatch((x, 3), w5, 14, boxstyle="round,pad=0,rounding_size=1.2", clip_on=False,
                                    fc="#dbe8f9" if k == 3 else "#f3f2ee", ec=DEP if k == 3 else AXIS, lw=0.8))
        ax.text(x + w5 / 2, 12.6, f"{n}", ha="center", va="center", fontsize=9, fontweight="bold", color=INK)
        ax.text(x + w5 / 2, 7.0, lbl, ha="center", va="center", fontsize=6, color=INK2, linespacing=1.2)
        if k < 3:
            ax.annotate("", xy=(x + w5 + gap5, 10), xytext=(x + w5, 10), annotation_clip=False,
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, mutation_scale=7, shrinkA=0, shrinkB=0))
    ax.text(0, -1.5, "One adapter per map, trained as in Fig. 1;\neach questionnaire given 10 times per adapted-LLM at fixed temperature",
            fontsize=5.8, color=INK2, va="top", linespacing=1.25)
    # b: training fit of the 295 adapters
    ax = fig.add_subplot(gs[0, 3]); panel(ax, "b", x=-0.35, y=1.05)
    rows = []
    for f in sorted((croot / "training_logs/cogat_295").glob("adapter_v2_*/*_training_log.json")):
        m = f.parent.name[len("adapter_v2_"):]
        if m.startswith("scrambled"):
            continue
        r = np.asarray(json.load(open(f))["rho"], float)
        rows.append(dict(map=m, rho_step1=r[0], rho_end=r[-50:].mean(), n_steps=len(r)))
    tr = pd.DataFrame(rows); tr.to_csv(out / "fig4b_training_rho.csv", index=False)
    bins = np.linspace(-0.35, 0.7, 36)
    ax.hist(tr.rho_step1, bins, color=BASE, lw=0, label="step 1")
    ax.hist(tr.rho_end, bins, color=DEP, lw=0, label="end")
    ax.set_xlabel("Fit to target map (ρ)"); ax.set_ylabel("Adapters"); tidy(ax)
    ax.legend(frameon=False, fontsize=5.6, loc="upper left", handlelength=1)
    ax.set_title(f"{len(tr)} adapters", fontsize=6.2, pad=2)
    # data for c and d: one inclusion rule; joint = 25 items for maps meeting it on every questionnaire
    store = {i: sets_295(croot, i) for i in INST3}
    S = store["phq8"][0]
    tests = {}
    for inst in INST3:
        _, P, _, sets = store[inst]; nm = sets["valid"]; tests[inst] = (nm, P.loc[nm].values)
    nmj = sorted(set.intersection(*[set(store[i][3]["valid"]) for i in INST3]))
    tests["joint"] = (nmj, pd.concat([store[i][1].loc[nmj].add_prefix(f"{i}_") for i in INST3], axis=1).values)
    titles = {**{i: INSTR[i][0] for i in INST3}, "joint": "All three"}
    cols = {**ICOL, "joint": INK}
    res, binned = [], []
    rng = np.random.default_rng(0)
    for k, (key, (nm, prof)) in enumerate(tests.items()):
        Bs = S.loc[nm, nm].values; Db = 1 - Bs; np.fill_diagonal(Db, 0)
        Dh = corr_rdm(prof); iu = np.triu_indices(len(nm), 1)
        r, p, null = mantel_fast(Db, Dh, n_perm=n_perm)
        res.append(dict(instrument=key, n_maps=len(nm), n_pairs=len(iu[0]), mantel_rho=r, p=p,
                        null_lo=np.percentile(null, 2.5), null_hi=np.percentile(null, 97.5)))
        # c: answer similarity (r between item profiles) across deciles of brain-map similarity (cosine).
        # Grey band: 95% range of the decile means when map labels are shuffled (no correspondence).
        bsim, hsim = Bs[iu], 1 - Dh[iu]
        def decile_means(b):
            q = pd.qcut(b, 10, labels=False); return pd.Series(hsim).groupby(q).mean().values
        obs = decile_means(bsim)
        band = []
        for _ in range(n_band):
            pp = rng.permutation(len(nm)); band.append(decile_means(Bs[np.ix_(pp, pp)][iu]))
        lo, hi = np.percentile(band, [2.5, 97.5], axis=0)
        ax = fig.add_subplot(gs[1, k]); panel(ax, "c" if k == 0 else "", x=-0.42, y=1.08)
        xs = np.arange(1, 11)
        ax.fill_between(xs, lo, hi, color="#e4e3dd", lw=0, label="shuffled maps (95%)")
        ax.plot(xs, obs, "-o", color=cols[key], ms=3, lw=1.2, mec="white", mew=0.5)
        ax.set_xticks([1, 5, 10]); ax.set_xlim(0.5, 10.5); tidy(ax)
        ax.set_title(f"{titles[key]} ({len(nm)} maps)", fontsize=6.4, pad=3)
        if k == 0:
            ax.set_ylabel("Response similarity\n(r between profiles)")
        if key == "eq10":
            ax.legend(frameon=False, fontsize=5.4, loc="lower right", handlelength=1)
        ax.set_xlabel("Brain-map similarity\n(decile, low → high)", fontsize=6)
        binned.append(pd.DataFrame(dict(instrument=key, decile=xs, mean_answer_r=obs, null_lo=lo, null_hi=hi)))
        # d: observed Mantel correlation against the label-permutation null
        ax = fig.add_subplot(gs[2, k]); panel(ax, "d" if k == 0 else "", x=-0.42, y=1.1)
        ax.hist(null, 50, color="#d9d8d2", lw=0); ax.axvline(r, color=cols[key], lw=1.6)
        floor = p <= 1 / (n_perm + 1) + 1e-12
        ptxt = f"P ≤ {1 / (n_perm + 1):.1g}" if floor else f"P = {p:.4f}"
        ax.set_title(f"ρ = {r:.3f}, {ptxt}", fontsize=6, pad=3)
        ax.set_xlabel("Mantel ρ"); ax.set_yticks([]); ax.spines["left"].set_visible(False); tidy(ax, None)
        lim = max(abs(r), np.abs(null).max()) * 1.15; ax.set_xlim(-lim, lim)
    pd.DataFrame(res).to_csv(out / "fig4_mantel.csv", index=False)
    pd.concat(binned).to_csv(out / "fig4c_binned.csv", index=False)
    # e,f: depression-anxiety comorbidity across adapters, on the 'All three' map set of c,d
    prim, sc, ref = comorbidity_295(croot, nmj, n_perm=n_perm)
    ax = fig.add_subplot(gs[3, :2]); panel(ax, "e", x=-0.24, y=1.04)
    ax.scatter(sc.phq8_mean, sc.gad7_mean, s=10, color=DEP, alpha=0.75, edgecolor="white", lw=0.3, zorder=2)
    floor = prim["p_perm"] <= 1 / (n_perm + 1) + 1e-12
    ptxt = f"P ≤ {1 / (n_perm + 1):.1g}" if floor else f"P = {prim['p_perm']:.2g}"
    ax.set_title(f"ρ = {prim['rho']:.2f}, {ptxt} ({prim['n_maps']} maps)", fontsize=6.2, pad=3)
    ax.set_xlabel("PHQ-8 (mean item score)"); ax.set_ylabel("GAD-7 (mean item score)")
    tidy(ax, "both")
    ax = fig.add_subplot(gs[3, 2:]); panel(ax, "f", x=-0.26, y=1.04)
    colr = ["#1c5cab", CDM, CDM]   # dark blue, as the final-adapter colour in Fig. 5b
    for i, r in ref.iterrows():
        ax.bar(i, r.rho, 0.55, color=colr[i], alpha=1.0 if i == 0 else 0.6, lw=0)
        ax.errorbar(i, r.rho, yerr=[[r.rho - r.boot_lo], [r.boot_hi - r.rho]], color=INK, lw=0.8)
    ax.axhline(0, color=AXIS, lw=0.6); ax.set_xlim(-0.6, len(ref) - 0.4)
    ax.set_xticks(range(len(ref))); ax.set_xticklabels([s.replace(" × ", "\n× ") for s in ref.pair], fontsize=6)
    ax.set_ylabel("Correlation across maps (ρ)"); tidy(ax)
    pd.DataFrame([prim]).to_csv(out / "fig4e_comorbidity.csv", index=False)
    sc.to_csv(out / "fig4e_map_effects.csv", index=False); ref.to_csv(out / "fig4f_questionnaire_pairs.csv", index=False)
    print("[fig4e] comorbidity across adapters: " + ", ".join(f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}"
                                                            for k, v in prim.items()))
    print(ref.to_string(index=False, float_format="%.4g"))
    save(fig, out, "Fig4")        # 295 maps = Fig. 4

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lora-root", default="/mnt/g/Lora_psychLLM")
    p.add_argument("--temperature", type=float, default=0.7, help="temperature for Fig. 2")
    p.add_argument("--out", required=True)
    p.add_argument("--cluster-root", default="/mnt/g/20261014_backup_LoRA_data_codes/P1_results_cluster_20261015/"
                   "P1_results_cluster_20261015", help="295-map run (Fig. 4) and the scrambled control in Fig. 1")
    p.add_argument("--n-perm", type=int, default=10000, help="label permutations for the Fig. 4 Mantel tests")
    p.add_argument("--only", nargs="*", default=["1", "2", "3", "4", "5"],
                   help="figure numbers (4 = 295 maps, 5 = halfway checkpoints)")
    p.add_argument("--rsa-dir", default=None, help="Fig. 3 input folder (default runs/2026-08-05/rsa)")
    p.add_argument("--halfway-stats", default=None,
                   help="Fig. 5 input folder (default runs/halfway_2026-08-18/stats_all)")
    a = p.parse_args(argv)
    root, out = Path(a.lora_root), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if "1" in a.only: fig1(root, Path(a.cluster_root), out)
    if "2" in a.only: fig2(root, out, a.temperature)
    if "3" in a.only: fig3(root, out, a.rsa_dir)
    if "4" in a.only: fig5(Path(a.cluster_root), root, out, a.n_perm)          # 295 maps -> Fig4
    if "5" in a.only: fig4(root, out, a.halfway_stats)         # halfway -> Fig5


if __name__ == "__main__":
    main()
