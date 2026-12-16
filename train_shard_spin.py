#!/usr/bin/env python
"""train_shard.py with every target map rotated by the common spin index (see spin_common.py).

Nothing else changes: the same training module, corpus, settings, map list and adapter names. The only
difference is that brain_targeted_lora_v3.load_target_map returns the rotated pattern. Use a separate output root.

    python train_shard_spin.py --spin-index spin_out/spin_index.npy \\
        --variant llama --terms maps_cogat/final_terms.txt --nii-dir maps_cogat/nii \\
        --output-root /scratch/Lora_psychLLM_cogat_spin --corpus /scratch/llm_generated_corpus.json \\
        --cache-folder /scratch/tribe_cache --resume

Do not pass --scrambled-from: the spun set has no scrambled control of its own.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--spin-index", required=True)
    known, rest = pre.parse_known_args(argv)
    if "--scrambled-from" in rest:
        raise SystemExit("--scrambled-from is not allowed in the spin run")
    if "--variant" in rest and rest[rest.index("--variant") + 1] != "llama":
        raise SystemExit("the spin run uses the llama corpus only")
    idx = np.load(known.spin_index)
    assert idx.shape == (20484,) and idx.min() >= 0 and idx.max() < 20484, "bad spin index"

    import torch
    import brain_targeted_lora_v3 as v3          # train_shard imports this same module object
    from spin_common import apply_spin
    original = v3.load_target_map

    def load_spun(nii_path, sparsity_threshold=0.5):
        pat, mask, is_sparse = original(nii_path, sparsity_threshold)
        p, m = apply_spin(pat.detach().cpu().numpy(), mask.detach().cpu().numpy(), idx, is_sparse)
        return (torch.tensor(p, dtype=pat.dtype, device=pat.device),
                torch.tensor(m, dtype=mask.dtype, device=mask.device), is_sparse)

    v3.load_target_map = load_spun

    out = Path(rest[rest.index("--output-root") + 1])
    out.mkdir(parents=True, exist_ok=True)
    (out / f"spin_manifest_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps({
        "spin_index": str(Path(known.spin_index).resolve()),
        "index_sha256_16": hashlib.sha256(idx.tobytes()).hexdigest()[:16],
        "argv": rest}, indent=2))

    import train_shard
    train_shard.main(rest)


if __name__ == "__main__":
    main()
