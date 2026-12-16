"""
Brain-targeted LoRA training, v3.

Identical to v2 except for four changes:

1. Checkpointing: each adapter is saved every `save_every_n_steps` (default 100)
   global steps instead of only once at the end. A clearly labelled `final/`
   copy is also written when training completes.

2. Fixed step budget: each epoch runs exactly `max_steps_per_epoch` (default 200)
   steps. With `n_epochs = 3` that is 600 global steps per adapter. This removes
   the v2 ambiguity where the per-epoch step count was emergent from corpus size
   and the last few steps ran silently between log intervals.

3. Per-map training curves: for every adapter, three figures are written and
   updated during training (at each checkpoint and at the end):
     - {adapter}_loss.png : total optimised loss across global steps
     - {adapter}_rho.png  : correlation rho between predicted fMRI and the target
                            brain map across global steps
     - {adapter}_kl.png   : KL anchor divergence vs the frozen reference Llama
   The raw per-step series are also dumped to {adapter}_training_log.json so the
   curves can be regenerated without rerunning.

4. Output location: everything is written under `output_root`, set to
   /mnt/g/Lora_psychLLM (this is the WSL view of the Windows path G:\\Lora_psychLLM).

Note on corpus coverage: with 200 steps/epoch over a corpus of 325 segments,
training uses segments[0:200] each epoch, repeated across the 3 epochs.
Segments 200..324 are not seen. If you want broader coverage, slice or shuffle
`segments` before training. Left as in-order to stay faithful to v2 behaviour.

Usage:
    1. Get an unthresholded map from NeuroQuery (recommended) OR keep your
       FDR-thresholded Neurosynth map and let the masked-loss path handle it.
    2. Set paths in Config (and confirm the G: drive is mounted in WSL).
    3. Run: python brain_targeted_lora_v3.py
"""

import gc
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from nilearn import datasets, surface
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from tribev2 import TribeModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


# ======================================================================
# Config
# ======================================================================

@dataclass
class Config:
    llama_name: str = "meta-llama/Llama-3.2-3B"  # base, matches TRIBE training
    tribe_repo: str = "facebook/tribev2"
    cache_folder: str = "./cache"

    # Brain target maps. Provide paths to your downloaded .nii files.
    # PREFER unthresholded maps from NeuroQuery (https://neuroquery.org).
    # FDR-thresholded Neurosynth maps will also work but get masked-loss treatment.
    target_maps: dict = field(default_factory=lambda: {
        #"depression": "/home/lseak/Projects/psycLLM/depression.nii.gz",
        # "alzheimer": "/home/lseak/Projects/psycLLM/alzheimer.nii.gz",
        # "anxiety": "/home/lseak/Projects/psycLLM/anxiety.nii.gz",
        # "cognition": "/home/lseak/Projects/psycLLM/cognition.nii.gz",
        # "intelligence": "/home/lseak/Projects/psycLLM/intelligence.nii.gz",
        # "language": "/home/lseak/Projects/psycLLM/language.nii.gz",
        # "manipulation": "/home/lseak/Projects/psycLLM/manipulation.nii.gz",
        # "memory": "/home/lseak/Projects/psycLLM/memory.nii.gz",
        # "parkinson": "/home/lseak/Projects/psycLLM/parkinson.nii.gz",
        # "reward": "/home/lseak/Projects/psycLLM/reward.nii.gz",
        # "selfregulation": "/home/lseak/Projects/psycLLM/selfregulation.nii.gz",
        # "vision": "/home/lseak/Projects/psycLLM/vision.nii.gz",      
        # "combined_domains_map": "/home/lseak/Projects/psycLLM/combined_domains_map.nii.gz",   
        "combined_all_map_wo_Degenerative": "/home/lseak/Projects/psycLLM/combined_all_map_wo_Degenerative.nii.gz",     
        "scrambled_wo_Degenerative": None,  # built programmatically
    })

    # Training corpus generation
    n_corpus_segments: int = 500
    segment_word_count: int = 200
    corpus_temperature: float = 1.0
    corpus_cache: str = "./llm_generated_corpus.json"
    regenerate_corpus: bool = False  # set True to force re-generation

    # Seed prompts for corpus generation (designed to be neutral)
    corpus_seeds: tuple = (
        "The forest path led", "She opened the window and saw",
        "The conversation turned to", "Walking through the city",
        "The recipe called for", "Looking at the map",
        "The river was wide and", "He picked up the book and",
        "In the laboratory, the experiment", "The bus arrived at",
        "Through the telescope, the planets", "The garden in summer was",
        "On the radio they were discussing", "The cat sat on",
        "The committee voted to", "When the rain stopped",
        "The musician tuned the instrument and", "Across the valley",
        "The recipe required", "She painted the room",
    )

    # Sparsity threshold for deciding mask-loss vs full-loss
    sparsity_threshold: float = 0.5  # if >50% vertices are zero, treat as sparse

    # LoRA
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: tuple = ("q_proj", "v_proj", "o_proj")

    # Training
    n_epochs: int = 3
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    kl_weight: float = 0.05

    # v3: fixed step budget and checkpoint cadence
    max_steps_per_epoch: int = 325   # exactly this many steps per epoch
    save_every_n_steps: int = 100    # checkpoint every N global steps

    # v3: output location. WSL view of Windows G:\Lora_psychLLM
    output_root: str = "/mnt/g/Lora_psychLLM"

    llama_layer_fractions: tuple = (0.5, 0.75, 1.0)

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    bf16: bool = True


CFG = Config()


# ======================================================================
# Step 1. Target map loading with sparse/dense detection
# ======================================================================

def load_target_map(nii_path: str, sparsity_threshold: float = 0.5):
    """
    Project a Neurosynth/NeuroQuery z-map to fsaverage5.

    Returns
    -------
    pattern : (20484,) tensor on device
    mask : (20484,) bool tensor, True for vertices with meaningful signal
    is_sparse : bool, True if the map is mostly zeros (FDR-thresholded)

    For sparse maps, mask selects nonzero vertices. The training loss
    will use only these vertices, so the depression-specific spatial
    pattern dominates the gradient instead of being diluted by ~98% zeros.

    For dense maps (unthresholded), mask is all True. Training uses the
    full pattern.
    """
    log.info("Loading target map: %s", nii_path)
    img = nib.load(nii_path)
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    left = surface.vol_to_surf(img, fs.pial_left, kind="ball", radius=3)
    right = surface.vol_to_surf(img, fs.pial_right, kind="ball", radius=3)
    pattern = np.concatenate([left, right], axis=0)
    pattern = np.nan_to_num(pattern, nan=0.0)

    # Detect sparsity BEFORE z-scoring (which would obscure the pattern)
    n_zero = np.sum(np.abs(pattern) < 1e-6)
    sparsity = n_zero / len(pattern)
    is_sparse = sparsity > sparsity_threshold

    if is_sparse:
        log.info("Map is SPARSE (%.1f%% zero vertices). Using masked loss.",
                 100 * sparsity)
        mask = np.abs(pattern) > 1e-6
        # Z-score using only the non-zero vertices, so signal isn't washed out
        nonzero_vals = pattern[mask]
        pattern[mask] = (nonzero_vals - nonzero_vals.mean()) / (nonzero_vals.std() + 1e-8)
    else:
        log.info("Map is DENSE (%.1f%% nonzero). Using full-vertex loss.",
                 100 * (1 - sparsity))
        mask = np.ones_like(pattern, dtype=bool)
        pattern = (pattern - pattern.mean()) / (pattern.std() + 1e-8)

    return (
        torch.tensor(pattern, dtype=torch.float32, device=CFG.device),
        torch.tensor(mask, dtype=torch.bool, device=CFG.device),
        is_sparse,
    )


def make_scrambled_map(reference_map, reference_mask, seed=42):
    """Permute the meaningful vertex values of reference_map.
    If reference is sparse, permute within the mask only."""
    g = torch.Generator().manual_seed(seed)
    scrambled = reference_map.clone()
    if reference_mask.sum() < len(reference_mask):
        # Sparse: shuffle which vertices have which values, keeping mask structure
        active_values = reference_map[reference_mask].clone()
        all_indices = torch.where(reference_mask)[0]
        # New random assignment of values to active positions
        perm = torch.randperm(len(active_values), generator=g)
        scrambled[reference_mask] = active_values[perm]
    else:
        # Dense: full vertex permutation
        perm = torch.randperm(scrambled.numel(), generator=g)
        scrambled = scrambled[perm]
    return scrambled


# ======================================================================
# Step 2. LLM-generated neutral training corpus
# ======================================================================

def generate_neutral_corpus(llama, tokenizer, cfg: Config) -> list:
    """
    Generate a corpus of neutral text using base Llama itself.

    Why this instead of Gutenberg fiction:
    - Matches the model family (Llama-3.2-3B's text distribution)
    - Avoids literary/affect bias of curated fiction
    - Same generator across runs makes the corpus reproducible
    - Seeds chosen to span domains (nature, science, daily life, etc.)

    Each segment is built by:
    1. Pick a random neutral seed
    2. Let base Llama continue it for ~250 tokens
    3. Tokenise the result cleanly, take the first segment_word_count words
    """
    if Path(cfg.corpus_cache).exists() and not cfg.regenerate_corpus:
        log.info("Loading cached corpus from %s", cfg.corpus_cache)
        with open(cfg.corpus_cache) as f:
            segments = json.load(f)
        log.info("Loaded %d cached segments", len(segments))
        return segments

    log.info("Generating %d corpus segments from base Llama", cfg.n_corpus_segments)
    segments = []
    seeds = list(cfg.corpus_seeds)
    bin_dur = 0.5  # 2 Hz to match TRIBE

    llama.eval()
    with torch.no_grad():
        for i in range(cfg.n_corpus_segments):
            seed = seeds[i % len(seeds)]
            enc = tokenizer(seed, return_tensors="pt").to(cfg.device)
            out = llama.generate(
                **enc,
                max_new_tokens=cfg.segment_word_count + 80,  # buffer
                temperature=cfg.corpus_temperature,
                top_p=0.95,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,
            )
            text = tokenizer.decode(out[0], skip_special_tokens=True)
            words_raw = re.findall(r"\S+", text)
            words_clean = [_strip_punct(w) for w in words_raw]
            words_clean = [w for w in words_clean if w]
            if len(words_clean) < cfg.segment_word_count:
                continue
            words_clean = words_clean[:cfg.segment_word_count]
            segment_words = [
                {"text": w, "start": j * bin_dur}
                for j, w in enumerate(words_clean)
            ]
            segments.append({
                "words": segment_words,
                "duration_sec": cfg.segment_word_count * bin_dur,
                "seed": seed,
            })
            if (i + 1) % 25 == 0:
                log.info("Generated %d/%d segments", i + 1, cfg.n_corpus_segments)

    # Cache for future runs
    with open(cfg.corpus_cache, "w") as f:
        json.dump(segments, f)
    log.info("Cached corpus to %s", cfg.corpus_cache)
    return segments


EDGE_PUNCT = '.,;:!?"\'`()[]{}<>—–-…_*' + "\u201c\u201d\u2018\u2019\u00ab\u00bb"


def _strip_punct(w: str) -> str:
    w = (w.replace("\u2018", "'").replace("\u2019", "'")
          .replace("\u201c", '"').replace("\u201d", '"')
          .replace("\u2013", "-").replace("\u2014", "-"))
    w = w.strip(EDGE_PUNCT).strip()
    if len(w) < 1:
        return ""
    if sum(1 for c in w if c.isalpha()) < len(w) / 2:
        return ""
    return w


# ======================================================================
# Step 3. TRIBE setup (unchanged from v1/v2)
# ======================================================================

def load_tribe(cfg: Config) -> TribeModel:
    log.info("Loading TRIBE v2 (frozen)")
    tribe = TribeModel.from_pretrained(
        cfg.tribe_repo, cache_folder=cfg.cache_folder, device=cfg.device,
    )
    for p in tribe._model.parameters():
        p.requires_grad_(False)
    tribe._model.eval()
    return tribe


def setup_llama(cfg: Config):
    log.info("Loading %s", cfg.llama_name)
    tokenizer = AutoTokenizer.from_pretrained(cfg.llama_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if cfg.bf16 else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        cfg.llama_name, torch_dtype=dtype, output_hidden_states=True,
    )
    ref = AutoModelForCausalLM.from_pretrained(
        cfg.llama_name, torch_dtype=dtype,
    ).to(cfg.device).eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    peft_cfg = LoraConfig(
        r=cfg.lora_rank, lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout, target_modules=list(cfg.lora_targets),
        bias="none", task_type="CAUSAL_LM",
    )
    map_names = list(cfg.target_maps.keys())
    llama = get_peft_model(base, peft_cfg, adapter_name=map_names[0])
    for name in map_names[1:]:
        llama.add_adapter(name, peft_cfg)
    return llama.to(cfg.device), ref, tokenizer


# ======================================================================
# Step 4. Live Llama feature extraction (unchanged)
# ======================================================================

def extract_llama_features(llama, tokenizer, words, cfg, n_bins, tribe):
    bin_dur = 0.5
    expected_layers, expected_dim = tribe._model.feature_dims["text"]
    n_hidden = llama.config.num_hidden_layers
    L_idx = [int(round(0.5 * n_hidden)),
             int(round(1.0 * n_hidden)) - 1][:expected_layers]
    dtype = torch.bfloat16 if cfg.bf16 else torch.float32
    feats = torch.zeros(expected_layers, expected_dim, n_bins,
                        device=cfg.device, dtype=dtype)
    full_text = " ".join(w["text"] for w in words)
    enc = tokenizer(full_text, return_offsets_mapping=True, return_tensors="pt",
                    truncation=True, max_length=4096).to(cfg.device)
    out = llama(input_ids=enc.input_ids, output_hidden_states=True)
    hidden = out.hidden_states
    word_spans, cursor = [], 0
    for w in words:
        word_spans.append((cursor, cursor + len(w["text"])))
        cursor += len(w["text"]) + 1
    offsets = enc.offset_mapping[0].tolist()
    tok2word = [
        next((i for i, (ws, we) in enumerate(word_spans) if ts >= ws and te <= we + 1), None)
        for ts, te in offsets
    ]
    for w_idx, w in enumerate(words):
        positions = [i for i, wi in enumerate(tok2word) if wi == w_idx]
        if not positions:
            continue
        bin_idx = int(w["start"] // bin_dur)
        if not (0 <= bin_idx < n_bins):
            continue
        for layer_pos, layer_id in enumerate(L_idx):
            h = hidden[layer_id][0, positions, :].mean(0)
            feats[layer_pos, :, bin_idx] = feats[layer_pos, :, bin_idx] + h
    return feats.unsqueeze(0)


# ======================================================================
# Step 5. Masked correlation loss (the key v2 change, unchanged here)
# ======================================================================

def masked_correlation_loss(predicted_fmri, target_map, mask):
    """
    Compute correlation between predicted fMRI and target map, restricted to
    vertices in the mask.

    For sparse targets (FDR-thresholded), this prevents the ~20,000 zero
    vertices from washing out the gradient signal from the ~200 meaningful
    vertices.

    For dense targets (unthresholded), mask is all True and this is equivalent
    to the full correlation.

    Returns the negative mean per-TR correlation, so -loss is the rho logged
    during training.
    """
    # Apply mask along vertex dimension
    pred_masked = predicted_fmri[:, mask]      # (T, n_active)
    target_masked = target_map[mask]            # (n_active,)

    # Centre and normalise
    pred_centred = pred_masked - pred_masked.mean(dim=1, keepdim=True)
    target_centred = target_masked - target_masked.mean()
    pred_norm = pred_centred / (pred_centred.std(dim=1, keepdim=True) + 1e-8)
    target_norm = target_centred / (target_centred.std() + 1e-8)

    per_tr_corr = (pred_norm * target_norm.unsqueeze(0)).mean(dim=1)
    return -per_tr_corr.mean()


# ======================================================================
# Step 6. Build TRIBE batch (from build_tribe_batch_fast)
# ======================================================================

_SHAPE_CACHE = {}


def build_tribe_batch(segment, tribe, cfg):
    from neuralset.dataloader import SegmentData
    if not _SHAPE_CACHE:
        for modality, dims in tribe._model.feature_dims.items():
            if dims is not None:
                _SHAPE_CACHE[modality] = dims
    n_bins = int(segment["duration_sec"] * 2)
    dtype = torch.bfloat16 if cfg.bf16 else torch.float32
    data = {}
    for modality, (n_layers, feature_dim) in _SHAPE_CACHE.items():
        data[modality] = torch.zeros(
            1, n_layers, feature_dim, n_bins, device=cfg.device, dtype=dtype,
        )
    data["subject_id"] = torch.zeros(1, dtype=torch.long, device=cfg.device)
    try:
        return SegmentData(data=data, segments=[None])
    except TypeError:
        return SegmentData(data=data)


# ======================================================================
# v3 helpers: per-step logging and figure generation
# ======================================================================

def _write_training_log(out_dir, adapter_name, steps, losses, rhos, kls):
    """Dump the raw per-step series so curves can be regenerated offline."""
    log_path = Path(out_dir) / f"{adapter_name}_training_log.json"
    with open(log_path, "w") as f:
        json.dump(
            {
                "adapter": adapter_name,
                "global_step": steps,
                "loss": losses,
                "rho": rhos,
                "kl": kls,
            },
            f,
        )


def plot_training_curves(adapter_name, steps, losses, rhos, kls, out_dir):
    """
    Write three figures for one adapter:
      {adapter}_loss.png : total optimised loss vs global step
      {adapter}_rho.png  : correlation rho (predicted fMRI vs target map) vs step
      {adapter}_kl.png   : KL anchor divergence (vs frozen reference) vs step
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not installed; skipping plots")
        return

    if not steps:
        return

    out_dir = Path(out_dir)
    specs = [
        ("loss", losses, "loss",
         "Total loss (brain_corr loss + kl_weight * KL)"),
        ("rho", rhos, "rho",
         "Correlation rho (predicted fMRI vs target brain map)"),
        ("kl", kls, "KL divergence",
         "KL anchor divergence vs frozen reference Llama"),
    ]
    for suffix, ys, ylabel, title in specs:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(steps, ys, lw=1.0)
        ax.set_xlabel("global step")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{adapter_name}: {title}")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        path = out_dir / f"{adapter_name}_{suffix}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    log.info("[%s] training curves written to %s", adapter_name, out_dir)


# ======================================================================
# Step 7. Training loop (v3: fixed step budget, checkpoints, curves)
# ======================================================================

def train_one_adapter(llama, ref_llama, tokenizer, tribe, adapter_name,
                      target_map, mask, segments, held_out_texts, cfg, out_dir):
    llama.set_adapter(adapter_name)
    out_dir = Path(out_dir)
    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    n_steps = min(cfg.max_steps_per_epoch, len(segments))
    total_steps = n_steps * cfg.n_epochs

    log.info("=" * 60)
    log.info("Training adapter '%s' (mask has %d / %d active vertices)",
             adapter_name, int(mask.sum()), len(mask))
    log.info("Output: %s", out_dir)
    log.info("Schedule: %d steps/epoch x %d epochs = %d global steps; "
             "checkpoint every %d steps",
             n_steps, cfg.n_epochs, total_steps, cfg.save_every_n_steps)
    if n_steps < cfg.max_steps_per_epoch:
        log.warning("Corpus has only %d segments; using %d steps/epoch "
                    "instead of the requested %d",
                    len(segments), n_steps, cfg.max_steps_per_epoch)
    log.info("=" * 60)

    opt = torch.optim.AdamW(
        [p for p in llama.parameters() if p.requires_grad],
        lr=cfg.lr, weight_decay=cfg.weight_decay,
    )

    steps_log, loss_log, rho_log, kl_log = [], [], [], []
    global_step = 0

    for epoch in range(cfg.n_epochs):
        for step in range(n_steps):
            segment = segments[step]
            n_bins = int(segment["duration_sec"] * 2)
            text_feats = extract_llama_features(
                llama, tokenizer, segment["words"], cfg, n_bins, tribe
            )
            tribe_batch = build_tribe_batch(segment, tribe, cfg)
            tribe_batch.data["text"] = text_feats
            predicted = tribe._model(tribe_batch)
            predicted = rearrange(predicted, "b v t -> (b t) v")

            l_brain = masked_correlation_loss(predicted, target_map, mask)

            sample = np.random.choice(held_out_texts, 4, replace=False).tolist()
            enc = tokenizer(sample, return_tensors="pt", padding=True,
                            truncation=True, max_length=256).to(cfg.device)
            cur_logits = llama(**enc).logits
            with torch.no_grad():
                ref_logits = ref_llama(**enc).logits
            l_kl = F.kl_div(
                F.log_softmax(cur_logits, dim=-1),
                F.log_softmax(ref_logits, dim=-1),
                reduction="batchmean", log_target=True,
            )

            loss = l_brain + cfg.kl_weight * l_kl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in llama.parameters() if p.requires_grad], cfg.grad_clip
            )
            opt.step()
            global_step += 1

            # Record per-step metrics for the curves
            rho = -l_brain.item()
            steps_log.append(global_step)
            loss_log.append(float(loss.item()))
            rho_log.append(float(rho))
            kl_log.append(float(l_kl.item()))

            if global_step == 1 or global_step % 20 == 0:
                log.info("[%s] ep=%d step=%d/%d gstep=%d loss=%.4f rho=%.4f kl=%.4f",
                         adapter_name, epoch, step, n_steps, global_step,
                         loss.item(), rho, l_kl.item())

            # Checkpoint + refresh curves every save_every_n_steps
            if global_step % cfg.save_every_n_steps == 0:
                ckpt_dir = ckpt_root / f"step_{global_step:04d}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                llama.save_pretrained(ckpt_dir, selected_adapters=[adapter_name])
                log.info("[%s] checkpoint saved at gstep=%d -> %s",
                         adapter_name, global_step, ckpt_dir)
                _write_training_log(out_dir, adapter_name,
                                    steps_log, loss_log, rho_log, kl_log)
                plot_training_curves(adapter_name, steps_log, loss_log,
                                     rho_log, kl_log, out_dir)

    # Final adapter (labelled separately from the step checkpoints)
    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    llama.save_pretrained(final_dir, selected_adapters=[adapter_name])
    log.info("[%s] final adapter saved -> %s", adapter_name, final_dir)

    # Final log + curves
    _write_training_log(out_dir, adapter_name, steps_log, loss_log, rho_log, kl_log)
    plot_training_curves(adapter_name, steps_log, loss_log, rho_log, kl_log, out_dir)


# ======================================================================
# Step 8. Main
# ======================================================================

def main():
    cfg = CFG

    out_root = Path(cfg.output_root)
    # WSL note: Windows G:\Lora_psychLLM is /mnt/g/Lora_psychLLM here.
    if not out_root.parent.exists():
        log.warning(
            "Mount point %s not found. On WSL, G:\\Lora_psychLLM maps to "
            "/mnt/g/Lora_psychLLM; confirm the G: drive is mounted before running.",
            out_root.parent,
        )
    out_root.mkdir(parents=True, exist_ok=True)
    log.info("Output root: %s", out_root)

    tribe = load_tribe(cfg)
    llama, ref_llama, tokenizer = setup_llama(cfg)

    # Generate (or load) the LLM corpus before training starts
    segments = generate_neutral_corpus(llama, tokenizer, cfg)
    held_out = [s["words"][0]["text"] + " " + " ".join(w["text"] for w in s["words"][1:50])
                for s in segments[:50]]

    # Load target maps (with sparsity detection)
    target_maps, masks = {}, {}
    ref_map_for_scramble, ref_mask_for_scramble = None, None
    for name, path in cfg.target_maps.items():
        if name == "scrambled_wo_Degenerative":
            continue
        if path is None:
            raise ValueError(f"Path required for {name}")
        pattern, mask, is_sparse = load_target_map(path, cfg.sparsity_threshold)
        target_maps[name] = pattern
        masks[name] = mask
        if name == "combined_all_map_wo_Degenerative":
            ref_map_for_scramble = pattern
            ref_mask_for_scramble = mask

    # Scrambled control
    if "scrambled_wo_Degenerative" in cfg.target_maps:
        target_maps["scrambled_wo_Degenerative"] = make_scrambled_map(
            ref_map_for_scramble, ref_mask_for_scramble
        )
        masks["scrambled_wo_Degenerative"] = ref_mask_for_scramble.clone()
        log.info("Built scrambled_wo_Degenerative control")

    # Train each adapter, writing checkpoints, curves, and final adapter to G:
    for name in cfg.target_maps:
        adapter_dir = out_root / f"adapter_v2_{name}"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        train_one_adapter(llama, ref_llama, tokenizer, tribe, name,
                          target_maps[name], masks[name],
                          segments, held_out, cfg, adapter_dir)
        log.info("Finished adapter '%s'. Outputs under %s", name, adapter_dir)
        log.info("  loadable final adapter: %s", adapter_dir / "final" / name)


if __name__ == "__main__":
    main()
