#!/usr/bin/env python
"""Depression and anxiety map effects in each run, against the unadapted model (CPU, seconds).

For every run given as LABEL=PATH: mean item score (valid ratings, temperature 0.7) of the depression and anxiety
adapters on PHQ-8 and GAD-7, their administrations, and the difference from the unadapted model. The unadapted
reference is the run's own 'base' condition if it has one, otherwise --base-run.

    python reconcile_clinical.py --runs i1=$PVC/runs/cogat_llama i2=$PVC/runs/cogat_llama_i2 \\
        --base-run $PVC/runs/cogat_llama
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from analyse_spin import load_rows


def admin_means(run: Path, inst: str):
    d = load_rows(run, inst); d = d[d.valid]
    a = d.groupby(["m", "rep"]).score.mean()          # mean item score per administration
    return a.groupby("m").agg(["mean", "count"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", nargs="+", required=True, help="LABEL=PATH")
    p.add_argument("--base-run", default=None)
    p.add_argument("--maps", nargs="+", default=["depression", "anxiety"])
    a = p.parse_args(argv)
    for spec in a.runs:
        label, path = spec.split("=", 1)
        for inst in ("phq8", "gad7"):
            t = admin_means(Path(path), inst)
            if "base" in t.index:
                b, src = t.loc["base"], "own base"
            else:
                b, src = admin_means(Path(a.base_run), inst).loc["base"], "base from --base-run"
            for m in a.maps:
                if m not in t.index:
                    print(f"{label:6s} {inst}  {m:12s} absent"); continue
                print(f"{label:6s} {inst}  {m:12s} {t.loc[m, 'mean']:.3f} (n = {int(t.loc[m, 'count'])})  "
                      f"unadapted {b['mean']:.3f} (n = {int(b['count'])}, {src})  "
                      f"difference {t.loc[m, 'mean'] - b['mean']:+.3f}")


if __name__ == "__main__":
    main()
