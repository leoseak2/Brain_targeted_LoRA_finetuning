#!/usr/bin/env python
"""Label-semantics control for the map-response correspondence in the 295-map collection (Fig. 4).

NeuroQuery maps are built from text, so maps whose labels mean similar things can be similar by
construction. If the language model also represents those labels as similar, the correspondence
could reflect word meaning rather than the spatial pattern of the map. The test is a partial
Mantel test of brain against behaviour, controlling for a label dissimilarity matrix built from
the language model's own representation of each label.

The inclusion rule (a valid score on every item at T = 0.7 and a varying profile; combined-domains
map excluded), the brain matrix (1 - cosine of the surface patterns used in training,
spin_out/patterns.npz) and the behaviour matrix (1 - Pearson r of item profiles) are imported
from analyse_spin.py. The script stops unless the unpartialled rho equals the Fig. 4 value.

embed   One vector per label and layer from a causal language model: the label is tokenised,
        BOS is excluded, and hidden states are averaged over the label's tokens at every layer.
        --labels cogat uses the Cognitive Atlas term; --labels neuroquery uses the vocabulary
        word from which NeuroQuery built the map (the two differ for terms NeuroQuery treats as
        aliases).

test    For each questionnaire and the joint profile:
          rho(brain, behaviour)                    plain Mantel, as in Fig. 4
          rho(brain, label), rho(label, behaviour)
          partial rho(brain, behaviour | label)
          partial rho(label, behaviour | brain)
          retained = partial rho(brain, behaviour | label) / plain rho
        Label dissimilarity = 1 - cosine at the middle layer (layer 15 of 28 for Llama-3.2-3B)
        and at the layer whose label matrix correlates most with behaviour. Spearman throughout
        (ranks of the off-diagonal cells). Partial Mantel P by permuting rows and columns of the
        residual matrix jointly (Legendre 2000); 10,000 permutations, two-sided.

The paper reports the base model (Llama-3.2-3B) at the middle layer. label_control_gpu.sh runs
'embed' for both models and both label versions, then 'test'.

    python rsa_label_control.py embed --terms maps_cogat/final_terms.txt \\
        --names-from spin_out/patterns.npz --model meta-llama/Llama-3.2-3B --labels cogat \\
        --out runs/rsa_label_control
    python rsa_label_control.py test --run runs/cogat_llama \\
        --patterns spin_out/patterns.npz --out runs/rsa_label_control
    python rsa_label_control.py plot --from-csv runs/rsa_label_control/label_control.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def safe_name(term):  # identical to spin_rotation.safe_name
    return "".join(c if c.isalnum() else "_" for c in term).strip("_")


def model_tag(model: str) -> str:
    return model.rstrip("/").split("/")[-1]


# ===========================================================================
# embed
# ===========================================================================

def load_nq_aliases(path) -> dict:
    """Term -> the vocabulary word NeuroQuery actually builds its map from.

    Accepts either the model's own vocabulary.csv_voc_mapping_identity.json
    (what NeuroQueryModel applies when it encodes a term) or the manifest.csv
    written by neuroquery_maps.py (column alias_of, empty when not an alias).
    """
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"--nq-aliases {p} not found; it is unpacked by "
                         f"'neuroquery_maps.py' into <cache>/neuroquery_model/")
    if p.suffix == ".json":
        return {str(k): str(v) for k, v in json.loads(p.read_text()).items()}
    m = pd.read_csv(p, keep_default_na=False, na_values=[""])
    m = m[m["alias_of"].notna() & (m["alias_of"].astype(str) != "")]
    return dict(zip(m["term"].astype(str), m["alias_of"].astype(str)))


def cmd_embed(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    names = [str(n) for n in np.load(a.names_from, allow_pickle=True)["names"]]
    term_of = {}
    for t in open(a.terms, encoding="utf-8"):
        t = t.strip()
        if t:
            term_of.setdefault(safe_name(t), t)
    labels = [term_of.get(n, n.replace("_", " ")) for n in names]
    n_fallback = sum(n not in term_of for n in names)
    if a.labels == "neuroquery":
        alias = load_nq_aliases(a.nq_aliases)
        changed = [(lab, alias[lab]) for lab in labels if lab in alias]
        labels = [alias.get(lab, lab) for lab in labels]
        print(f"[embed] neuroquery labels: {len(changed)} of {len(labels)} terms are NeuroQuery "
              f"aliases and are embedded as the word their map was built from:")
        for t, w in changed:
            print(f"          {t} -> {w}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    lm = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.float32 if dev == "cpu" else torch.bfloat16).to(dev).eval()

    E = None
    with torch.no_grad():
        for i, lab in enumerate(labels):
            ids = tok(lab, return_tensors="pt", add_special_tokens=True).input_ids.to(dev)
            hs = lm(ids, output_hidden_states=True).hidden_states   # (n_layers + 1) x [1, T, d]
            keep = slice(1, None) if ids[0, 0].item() == tok.bos_token_id else slice(None)
            v = torch.stack([h[0, keep].float().mean(0) for h in hs[1:]]).cpu().numpy()  # layers x d
            if E is None:
                E = np.empty((len(labels),) + v.shape, np.float32)
            E[i] = v
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    f = out / f"label_embeddings_{model_tag(a.model)}_{a.labels}.npz"
    np.savez_compressed(f, E=E, names=np.array(names), labels=np.array(labels), model=a.model,
                        label_source=a.labels)
    print(f"[embed] {len(names)} labels ({n_fallback} not in --terms, underscores used), "
          f"{E.shape[1]} layers x {E.shape[2]} dims -> {f}")


# ===========================================================================
# test
# ===========================================================================

def upper_ranks(D):
    iu = np.triu_indices(len(D), 1)
    return stats.rankdata(D[iu])


def resid(y, z):
    Z = np.column_stack([np.ones_like(z), z])
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


def corr(x, y):
    x, y = x - x.mean(), y - y.mean()
    return float(x @ y / np.sqrt((x @ x) * (y @ y)))


def mantel_plain(Dx, Dy, n_perm, rng):
    """Spearman Mantel, Dx rows/cols permuted jointly; two-sided."""
    n, iu = len(Dx), np.triu_indices(len(Dx), 1)
    ry = upper_ranks(Dy)
    r = corr(upper_ranks(Dx), ry)
    R = np.zeros_like(Dx); R[iu] = upper_ranks(Dx); R = R + R.T
    null = np.empty(n_perm)
    for k in range(n_perm):
        p = rng.permutation(n)
        null[k] = corr(R[np.ix_(p, p)][iu], ry)
    return r, (np.sum(np.abs(null) >= abs(r)) + 1) / (n_perm + 1)


def mantel_partial(Dx, Dy, Dz, n_perm, rng):
    """Partial Spearman Mantel r(X, Y | Z): ranks of the off-diagonal cells, X
    and Y residualised on Z; P by jointly permuting rows and columns of the
    residual matrix of X (Legendre 2000)."""
    n, iu = len(Dx), np.triu_indices(len(Dx), 1)
    rz = upper_ranks(Dz)
    ex, ey = resid(upper_ranks(Dx), rz), resid(upper_ranks(Dy), rz)
    r = corr(ex, ey)
    E = np.zeros_like(Dx, dtype=float); E[iu] = ex; E = E + E.T
    null = np.empty(n_perm)
    for k in range(n_perm):
        p = rng.permutation(n)
        null[k] = corr(E[np.ix_(p, p)][iu], ey)
    return r, (np.sum(np.abs(null) >= abs(r)) + 1) / (n_perm + 1)


def behaviour_rdm(X):
    """1 - Pearson r of item profiles; the matrix analyse_spin.behav_ranks ranks."""
    Z = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
    D = 1 - (Z @ Z.T) / X.shape[1]
    np.fill_diagonal(D, 0.0)
    return D


def cosine_rdm(V):
    U = V / np.linalg.norm(V, axis=1, keepdims=True)
    D = 1 - U @ U.T
    np.fill_diagonal(D, 0.0)
    return D


def cmd_test(a):
    from analyse_spin import INSTR, profiles, behav_ranks, brain_rank_setup   # Fig. 4 definitions
    from spin_common import cosine_matrix

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.patterns, allow_pickle=True)
    names_all = [str(n) for n in z["names"]]
    C_brain = cosine_matrix(z["P"])
    pos = {n: i for i, n in enumerate(names_all)}
    names = [n for n in names_all if n != a.composite]

    emb_files = sorted(out.glob("label_embeddings_*.npz")) if not a.embeddings else [Path(f) for f in a.embeddings]
    if not emb_files:
        raise SystemExit(f"no label_embeddings_*.npz in {out}; run 'embed' first")
    embs = {}
    for f in emb_files:
        e = np.load(f, allow_pickle=True)
        ename = [str(n) for n in e["names"]]
        missing = set(names) - set(ename)
        if missing:
            raise SystemExit(f"{f.name}: no embedding for {len(missing)} maps, e.g. {sorted(missing)[:3]}")
        src = str(e["label_source"]) if "label_source" in e.files else "cogat"
        key = (str(e["model"]), src)
        if key in embs:
            raise SystemExit(f"two embedding files for {key}; pass --embeddings explicitly")
        embs[key] = (e["E"], {n: i for i, n in enumerate(ename)})

    # behaviour profiles, exactly as Fig. 4
    store = {}
    for inst in INSTR:
        P, valid = profiles(Path(a.run), inst, names)
        store[inst] = (P, valid)
    sets = {inst: (store[inst][1], store[inst][0].loc[store[inst][1]].values) for inst in INSTR}
    joint = sorted(set.intersection(*[set(store[i][1]) for i in INSTR]))
    sets["joint"] = (joint, np.hstack([store[i][0].loc[joint].values for i in INSTR]))

    rows = []
    for inst, (maps_i, X) in sets.items():
        if len(maps_i) < 5:
            print(f"{inst}: only {len(maps_i)} eligible maps; skipped"); continue
        ii = [pos[m] for m in maps_i]
        Db = 1 - C_brain[np.ix_(ii, ii)]; np.fill_diagonal(Db, 0.0)
        Dh = behaviour_rdm(X)

        # sanity: the plain rho must equal analyse_spin's Fig. 4 statistic
        rb, _ = brain_rank_setup(C_brain[np.ix_(ii, ii)])
        r_fig5 = float(rb @ behav_ranks(X))
        rng = np.random.default_rng(a.seed)
        r_bh, p_bh = mantel_plain(Db, Dh, a.n_perm, rng)
        assert abs(r_bh - r_fig5) < 1e-9, (r_bh, r_fig5)

        for (model, src), (E, epos) in embs.items():
            Ei = E[[epos[m] for m in maps_i]]                      # maps x layers x dims
            n_layers = Ei.shape[1]
            DL = [cosine_rdm(Ei[:, l]) for l in range(n_layers)]
            rh = upper_ranks(Dh)
            conf = [corr(upper_ranks(D), rh) for D in DL]          # label-behaviour, per layer
            layers = {"middle": n_layers // 2, "worst_case": int(np.argmax(conf))}
            for which, l in layers.items():
                Dl = DL[l]
                rng = np.random.default_rng(a.seed)
                r_bl, p_bl = mantel_plain(Db, Dl, a.n_perm, rng)
                r_lh, p_lh = mantel_plain(Dl, Dh, a.n_perm, rng)
                r_p, p_p = mantel_partial(Db, Dh, Dl, a.n_perm, rng)
                r_lp, p_lp = mantel_partial(Dl, Dh, Db, a.n_perm, rng)
                rows.append(dict(instrument=inst, n_maps=len(maps_i), model=model, labels=src,
                                 layer_rule=which,
                                 layer=l + 1, n_layers=n_layers,
                                 rho_brain_behav=r_bh, p_brain_behav=p_bh,
                                 rho_brain_label=r_bl, p_brain_label=p_bl,
                                 rho_label_behav=r_lh, p_label_behav=p_lh,
                                 partial_brain_behav_given_label=r_p, p_partial_brain=p_p,
                                 partial_label_behav_given_brain=r_lp, p_partial_label=p_lp,
                                 retained=r_p / r_bh if r_bh else np.nan))
                print(f"{inst:6s} n={len(maps_i):3d} {model_tag(model):26s} {src:10s} {which:10s} L{l + 1:>2}  "
                      f"brain~behav {r_bh:+.3f} (P={p_bh:.4f})  brain~label {r_bl:+.3f}  "
                      f"label~behav {r_lh:+.3f} (P={p_lh:.4f})  "
                      f"brain~behav|label {r_p:+.3f} (P={p_p:.4f})  label~behav|brain {r_lp:+.3f} (P={p_lp:.4f})",
                      flush=True)
            pd.DataFrame({"layer": np.arange(1, n_layers + 1), "rho_label_behav": conf}).to_csv(
                out / f"label_behav_by_layer_{inst}_{model_tag(model)}_{src}.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out / "label_control.csv", index=False)
    (out / "label_control_settings.json").write_text(json.dumps(dict(
        run=str(a.run), patterns=str(a.patterns), composite_excluded=a.composite, n_perm=a.n_perm,
        seed=a.seed, embeddings=[str(f) for f in emb_files]), indent=2))
    plot(df, out)
    print(f"[done] {out / 'label_control.csv'}")


# ===========================================================================
# plot (redrawable from the CSV)
# ===========================================================================

def plot(df: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"svg.fonttype": "none", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    d = df[df.layer_rule == "middle"].copy()
    d["labels"] = d["labels"].fillna("cogat") if "labels" in d else "cogat"
    panels = list(dict.fromkeys(zip(d.model, d["labels"])))
    insts = list(dict.fromkeys(d.instrument))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 2.6), squeeze=False, sharey=True)
    w = 0.38
    src_name = {"cogat": "Cognitive Atlas term", "neuroquery": "NeuroQuery word"}
    for ax, (m, src) in zip(axes[0], panels):
        s = d[(d.model == m) & (d["labels"] == src)].set_index("instrument").reindex(insts)
        x = np.arange(len(insts))
        ax.bar(x - w / 2, s.rho_brain_behav, w, color="0.35", label="brain ~ behaviour")
        ax.bar(x + w / 2, s.partial_brain_behav_given_label, w, color="0.75",
               label="brain ~ behaviour | label")
        for xi, (p0, p1, r0, r1) in enumerate(zip(s.p_brain_behav, s.p_partial_brain,
                                                   s.rho_brain_behav, s.partial_brain_behav_given_label)):
            for dx, p, r in ((-w / 2, p0, r0), (w / 2, p1, r1)):
                if p < 0.05:
                    ax.text(xi + dx, r + 0.005 * np.sign(r), "*", ha="center",
                            va="bottom" if r >= 0 else "top")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(x); ax.set_xticklabels([i.upper() if i != "joint" else "Joint" for i in insts])
        ax.set_title(f"{src_name.get(src, src)}\n{model_tag(m)}, layer {int(s.layer.iloc[0])}",
                     fontsize=8)
    axes[0][0].set_ylabel("Mantel rho (Spearman)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ("svg", "png"):
        fig.savefig(out / f"label_control.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--terms", required=True, help="final_terms.txt the maps were built from")
    e.add_argument("--names-from", required=True, help="spin_out/patterns.npz (defines the map list)")
    e.add_argument("--model", default="meta-llama/Llama-3.2-3B")
    e.add_argument("--labels", choices=["cogat", "neuroquery"], default="cogat",
                   help="cogat: the Cognitive Atlas term as listed in --terms. neuroquery: the "
                        "vocabulary word NeuroQuery built the map from (differs for alias terms, "
                        "e.g. shame -> sham). Run once for each.")
    e.add_argument("--nq-aliases",
                   default="neuroquery_cache/neuroquery_model/vocabulary.csv_voc_mapping_identity.json",
                   help="NeuroQuery alias map (that JSON, or manifest.csv from neuroquery_maps.py); "
                        "used only with --labels neuroquery")
    e.add_argument("--out", required=True)
    t = sub.add_parser("test")
    t.add_argument("--run", required=True, help="the questionnaire run behind Fig. 4")
    t.add_argument("--patterns", required=True, help="spin_out/patterns.npz")
    t.add_argument("--embeddings", nargs="*", default=None, help="default: all label_embeddings_*.npz in --out")
    t.add_argument("--composite", default="combined_domains_map", help="excluded, as in Fig. 4")
    t.add_argument("--n-perm", type=int, default=10000)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", required=True)
    g = sub.add_parser("plot")
    g.add_argument("--from-csv", required=True)
    g.add_argument("--out", default=None)
    a = p.parse_args(argv)
    if a.cmd == "embed":
        cmd_embed(a)
    elif a.cmd == "test":
        cmd_test(a)
    else:
        f = Path(a.from_csv)
        plot(pd.read_csv(f), Path(a.out) if a.out else f.parent)


if __name__ == "__main__":
    main()
