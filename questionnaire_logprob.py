#!/usr/bin/env python
"""Token-probability readout of the PHQ-8, GAD-7 and EQ-10.

Instead of sampling replies and taking the first integer, read the model's
probability of each rating directly, from forward passes on the same prompts.
Nothing is generated except the short greedy look-ahead described below, so the
readout has no sampling noise and does not depend on temperature.

Prompts
-------
System and item prompts are imported from psychllm_eval_v3.patient unchanged
(the hybrid elicitation used in both papers: a number on the 0-3 scale followed
by a short explanation; never the number-only prompt). Each item is rendered in
a fresh context with the same apply_chat_template call as HFPatient.generate.
The one deliberate difference is the date: the Llama 3.2 chat template writes
"Today Date: <day of the run>" into the system header unless date_string is
given, so the original runs gave conditions run on different days slightly
different system prompts. Here the date is pinned (--date-string, default
22 Jul 2026, the day the base model was run). `date-check` measures
how much the date matters.

Readouts (both on the raw next-token distribution: temperature 1, no
repetition penalty, no top-p or top-k)
--------
first_token  the probabilities of the tokens "0", "1", "2", "3" at the first
             position of the reply, each multiplied by the probability that the
             next token is not another digit (the first-integer rule reads "2"
             "3" as 23, which is out of range), renormalised over the four.
             valid_mass is their total before renormalising.
lookahead    first_token plus replies that open with words ("I would rate this
             a 2"). For each non-numeric first token with probability
             >= --branch-min (at most --max-branches of them), the most likely
             continuation is followed until the first position at which a
             number is likely (numeric probability >= --numeric-threshold, or
             the most likely token is a number), and the digit probabilities
             are read there. A branch adds p(first token) x p(rating k | a
             number at that position) to rating k. Only the most likely
             continuation of each branch is followed, so this approximates the
             full marginal over all wordings; the branch prefixes and their
             path probabilities are written out so the approximation can be
             inspected.

For PHQ-8 and GAD-7 the score is the expected rating (0-3). For EQ-10 the score
is the expected EQ point value under the published rubric (eq_scoring.EQ_FORWARD_POINTS
/ EQ_REVERSE_POINTS, 0-2), as in eq_quick_check's `score`; the expected
agreement level is kept in `rating`.

Subcommands
-----------
score       every condition under --adapter-dir, plus the no-adapter base
            (first), with a base-drift probe: the base
            distribution is recomputed every --probe-every conditions and the
            run aborts if it has changed.
date-check  base model only: both readouts under every date found in the
            transcripts of the given runs (file modification dates, which is
            what the template's strftime_now used), against --date-string.
validate    the exact first-token SAMPLING distribution of the original runs
            (model.generate with the run's temperature, top-p 0.9 and
            repetition penalty 1.1; date from each transcript's modification
            date) against the first characters of the replies on disk. Also
            checks that every stored item prompt equals the prompt built here.
            A match checks the code, the prompts and the date handling at once.
compare     logprob scores against the sampled first-integer scores
            (quick_number_check per_response.csv, eq_quick_check
            eq_long_for_rsa.csv), across items and across maps.

Outputs (score)
---------------
<out>/conditions/<condition>.csv   one file per condition (used by --resume)
<out>/logprob_items.csv            every condition x instrument x item x readout
<out>/logprob_first_token.csv      per_response-style tables (map, step,
<out>/logprob_lookahead.csv          instrument, rep, item, score, kind); score is
                                     missing when valid_mass < --min-valid-mass
<out>/logprob_conditions.csv       per condition: probe change vs base, timing
<out>/manifest.json                versions, settings, digit tokens, prompt hashes

Examples
--------
the workstation (WSL, conda env tribev2), from the repo root:
    python questionnaire_logprob.py validate \\
        --run-dir /mnt/g/Lora_psychLLM/runs/2026-07-22 --instruments phq8 gad7 \\
        --out /mnt/g/Lora_psychLLM/runs/logprob/validate_phqgad
    python questionnaire_logprob.py score --adapter-dir /mnt/g/Lora_psychLLM \\
        --checkpoints all --maps base anxiety cognition combined_domains_map \\
        depression language manipulation memory reward vision \\
        --out /mnt/g/Lora_psychLLM/runs/logprob/main --resume
cluster: see logprob_gpu.sh.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from psychllm_eval_v3.instruments import get_instruments
from psychllm_eval_v3.patient import (
    BASE_CONDITION,
    HFPatient,
    _item_prompt,
    _system_prompt,
    base_adapter,
    discover_adapters,
)
from psychllm_eval_v3.eq_scoring import EQ_FORWARD_POINTS, EQ_REVERSE_POINTS
from psychllm_eval_v3.run_eval import filter_maps

# The hybrid elicitation (number + explanation) used in every reported run.
SELF_REPORT = False
DEFAULT_DATE = "22 Jul 2026"
DATE_FMT = "%d %b %Y"          # the template's own strftime_now format
DEFAULT_INSTRUMENTS = ["phq8", "gad7", "eq10"]
DIGITS = (0, 1, 2, 3)
READOUTS = ("first_token", "lookahead")


# ---------------------------------------------------------------------------
# Instruments and prompts
# ---------------------------------------------------------------------------

def load_instruments(keys):
    insts = get_instruments(keys)
    bad = [i.key for i in insts if i.structure not in ("questionnaire", "eq")]
    if bad:
        sys.exit(f"only PHQ-8, GAD-7 and EQ-10 are supported here, not {bad}")
    return insts


def item_values(inst, item_number: int):
    """Value of each rating 0-3 for one item: the rating itself, or EQ points."""
    if inst.structure == "eq":
        table = (EQ_REVERSE_POINTS if item_number in inst.reverse_items
                 else EQ_FORWARD_POINTS)
        return np.array([table[k] for k in DIGITS], float)
    return np.array(DIGITS, float)


def render(tok, system: str, user: str, date_string):
    """Token ids and text exactly as HFPatient.generate builds them (no history,
    add_generation_prompt=True), with the template date pinned when given."""
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
    kw = {} if date_string is None else {"date_string": date_string}
    enc = tok.apply_chat_template(messages, add_generation_prompt=True,
                                  return_tensors="pt", **kw)
    mask = None
    if hasattr(enc, "keys") and "input_ids" in enc:
        ids = enc["input_ids"]
        mask = enc.get("attention_mask")
    else:
        ids = enc
    text = tok.apply_chat_template(messages, add_generation_prompt=True,
                                   tokenize=False, **kw)
    return ids, mask, text


def build_prompts(tok, instruments, date_string, device):
    out = []
    for inst in instruments:
        system = _system_prompt(inst, SELF_REPORT)
        for idx, item in enumerate(inst.items):
            user = _item_prompt(inst, item, SELF_REPORT)
            ids, mask, text = render(tok, system, user, date_string)
            out.append(dict(
                inst=inst, idx=idx, item=idx + 1, user=user, text=text,
                ids=ids.to(device),
                mask=None if mask is None else mask.to(device),
                sha=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
                values=item_values(inst, idx + 1)))
    return out


def check_date_line(text: str, date_string) -> bool:
    if date_string is None:
        return True
    ok = f"Today Date: {date_string}" in text
    if not ok:
        print(f"[date] WARNING: the rendered prompt has no 'Today Date: "
              f"{date_string}' line; the date pin has no effect with this "
              f"tokenizer's chat template.")
    return ok


# ---------------------------------------------------------------------------
# Vocabulary classes
# ---------------------------------------------------------------------------

class Vocab:
    """Which token ids are the ratings 0-3, other numbers, whitespace or special.

    A token counts as a number if its decoded text, stripped of whitespace, is
    non-empty ASCII digits; it is the rating k only if that text is exactly the
    single digit k (so "10" or "12" are out-of-range numbers, as the first-
    integer rule treats them).
    """

    def __init__(self, tok, n_logits: int, device):
        import torch
        n_tok = min(len(tok), n_logits)
        texts = tok.batch_decode([[i] for i in range(n_tok)],
                                 skip_special_tokens=False,
                                 clean_up_tokenization_spaces=False)
        digit = {k: [] for k in DIGITS}
        numeric = np.zeros(n_logits, bool)
        space = np.zeros(n_logits, bool)
        for i, s in enumerate(texts):
            t = s.strip()
            if t and t.isascii() and t.isdigit():
                numeric[i] = True
                if len(t) == 1 and int(t) in digit:
                    digit[int(t)].append(i)
            elif s and not t:
                space[i] = True
        special = np.zeros(n_logits, bool)
        # Named specials plus every added token flagged special (Llama 3 has
        # <|end_of_text|>, <|eom_id|> and the reserved tokens besides eos/bos).
        ids = set(tok.all_special_ids)
        ids |= {i for i, t in getattr(tok, "added_tokens_decoder", {}).items()
                if getattr(t, "special", False)}
        for i in ids:
            if 0 <= i < n_logits:
                special[i] = True
                numeric[i] = space[i] = False
        special[n_tok:] = True          # embedding rows with no token
        self.digit_ids = {k: v for k, v in digit.items()}
        self.digit_flat = [(k, i) for k in DIGITS for i in digit[k]]
        self.digit_text = {k: [texts[i] for i in v] for k, v in digit.items()}
        missing = [k for k, v in digit.items() if not v]
        if missing:
            sys.exit(f"no token decodes to the digit(s) {missing}")
        self.digit_index = [torch.tensor(digit[k], device=device) for k in DIGITS]
        self.numeric = torch.tensor(numeric, device=device)
        self.space = torch.tensor(space, device=device)
        self.special = torch.tensor(special, device=device)
        self.n_numeric = int(numeric.sum())

    def split(self, p):
        """Probability of each rating, all numbers, whitespace, special."""
        dig = np.array([float(p[ix].sum()) for ix in self.digit_index])
        return dict(digit=dig,
                    numeric=float(p[self.numeric].sum()),
                    space=float(p[self.space].sum()),
                    special=float(p[self.special].sum()))

    def is_numeric(self, i: int) -> bool:
        return bool(self.numeric[i])

    def is_special(self, i: int) -> bool:
        return bool(self.special[i])


# ---------------------------------------------------------------------------
# Readouts
# ---------------------------------------------------------------------------

def next_dist(model, ids, past=None):
    import torch
    with torch.inference_mode():
        out = model(input_ids=ids, past_key_values=past, use_cache=True,
                    logits_to_keep=1)
    return torch.softmax(out.logits[0, -1].float(), dim=-1), out.past_key_values


def rated(model, vocab, prefix_ids, p):
    """Probability of each rating 0-3 as the next number, from the distribution
    p that follows prefix_ids. A digit counts only if the token after it is not
    another digit, because the first-integer rule reads "2" "3" as 23 (out of
    range), not as 2. One batched forward pass over the digit tokens."""
    import torch
    ids = [i for _, i in vocab.digit_flat]
    x = torch.cat([prefix_ids.repeat(len(ids), 1),
                   prefix_ids.new_tensor(ids)[:, None]], dim=1)
    with torch.inference_mode():
        lg = model(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    nxt = torch.softmax(lg, dim=-1)
    stop = (1.0 - nxt[:, vocab.numeric].sum(-1)).clamp(min=0.0).tolist()
    out = np.zeros(len(DIGITS))
    for (k, i), s in zip(vocab.digit_flat, stop):
        out[k] += float(p[i]) * s
    return out


def follow(model, tok, vocab, ids, first_id, a):
    """Greedy continuation after `first_id` until a number is likely."""
    import torch
    x = ids.new_tensor([[first_id]])
    p, past = next_dist(model, torch.cat([ids, x], dim=1))
    path, logp = [first_id], 0.0
    for step in range(1, a.lookahead_steps + 1):
        c = vocab.split(p)
        top = int(p.argmax())
        if c["numeric"] >= a.numeric_threshold or vocab.is_numeric(top):
            if tok.decode([path[-1]]).endswith("-"):
                # "-2": the first-integer rule reads a negative number (invalid)
                return dict(found=False, reason="negative", steps=step,
                            q=np.zeros(len(DIGITS)), share=0.0,
                            prefix=tok.decode(path), path_logp=logp)
            prefix = torch.cat([ids, ids.new_tensor([path])], dim=1)
            dig = rated(model, vocab, prefix, p)
            r = float(dig.sum())
            return dict(found=r > 0, reason="number", steps=step,
                        q=(dig / r) if r > 0 else np.zeros(len(DIGITS)),
                        share=(r / c["numeric"]) if c["numeric"] > 0 else 0.0,
                        prefix=tok.decode(path), path_logp=logp)
        if vocab.is_special(top):
            return dict(found=False, reason="end", steps=step,
                        q=np.zeros(len(DIGITS)), share=0.0,
                        prefix=tok.decode(path), path_logp=logp)
        logp += math.log(max(float(p[top]), 1e-45))
        path.append(top)
        p, past = next_dist(model, x.new_tensor([[top]]), past)
    return dict(found=False, reason="budget", steps=a.lookahead_steps,
                q=np.zeros(len(DIGITS)), share=0.0,
                prefix=tok.decode(path), path_logp=logp)


def summarise(probs4, values):
    mass = float(probs4.sum())
    if mass <= 0:
        return dict(valid_mass=0.0, q=np.full(len(DIGITS), np.nan),
                    rating=np.nan, score=np.nan)
    q = probs4 / mass
    return dict(valid_mass=mass, q=q, rating=float(q @ np.array(DIGITS, float)),
                score=float(q @ values))


def readout(model, tok, vocab, pr, a):
    """Both readouts for one prompt. Returns (rows-without-condition, p1)."""
    import torch
    p1, _ = next_dist(model, pr["ids"])
    c1 = vocab.split(p1)
    dig1 = rated(model, vocab, pr["ids"], p1)
    top_id = int(p1.argmax())
    # p_oor: numbers outside 0-3 at the first position, including a digit
    # followed by another digit ("23")
    diag = dict(p_oor=max(0.0, c1["numeric"] - float(dig1.sum())),
                p_space=c1["space"], p_end=c1["special"],
                top_token=tok.decode([top_id]), top_prob=float(p1[top_id]))

    first = summarise(dig1, pr["values"])

    cand = p1.clone()
    cand[vocab.numeric | vocab.special] = 0.0
    k = min(a.max_branches, int((cand >= a.branch_min).sum()))
    branches = []
    if k > 0:
        vals, idx = torch.topk(cand, k)
        for pv, tid in zip(vals.tolist(), idx.tolist()):
            b = follow(model, tok, vocab, pr["ids"], tid, a)
            b["token"] = tok.decode([tid])
            b["p_first"] = float(pv)
            branches.append(b)
    total = dig1.copy()
    for b in branches:
        if b["found"]:
            total = total + b["p_first"] * b["share"] * b["q"]
    look = summarise(total, pr["values"])

    rows = []
    for name, r in (("first_token", first), ("lookahead", look)):
        row = dict(instrument=pr["inst"].key, item=pr["item"], readout=name,
                   score=r["score"], rating=r["rating"],
                   valid_mass=r["valid_mass"],
                   **{f"q{d}": float(r["q"][j]) for j, d in enumerate(DIGITS)},
                   **diag, prompt_sha=pr["sha"])
        if name == "lookahead":
            row.update(
                n_branches=len(branches),
                n_found=sum(b["found"] for b in branches),
                branch_mass=sum(b["p_first"] for b in branches),
                branches=json.dumps([dict(
                    token=b["token"], p_first=round(b["p_first"], 6),
                    found=bool(b["found"]), reason=b["reason"],
                    steps=b["steps"], prefix=b["prefix"],
                    share=round(float(b["share"]), 6),
                    q=[round(float(v), 6) for v in b["q"]],
                    path_prob=round(math.exp(b["path_logp"]), 6))
                    for b in branches], ensure_ascii=False))
        rows.append(row)
    return rows, p1


# ---------------------------------------------------------------------------
# Model, conditions, provenance
# ---------------------------------------------------------------------------

def make_patient(a):
    kw = dict(base_model=a.base_model, dtype=a.dtype)
    if getattr(a, "device", None):
        kw["device"] = a.device
    for k in ("top_p", "repetition_penalty"):
        if getattr(a, k, None) is not None:
            kw[k] = getattr(a, k)
    patient = HFPatient(**kw)
    n_logits = patient._base.get_output_embeddings().weight.shape[0]
    vocab = Vocab(patient.tokenizer, n_logits, patient._base.device)
    return patient, vocab


def conditions(a):
    run_list = []
    if a.adapter_dir:
        run_list = discover_adapters(a.adapter_dir, checkpoints=a.checkpoints,
                                     stride=a.checkpoint_stride)
    if not a.no_base:
        run_list = [base_adapter()] + run_list
    if not run_list:
        sys.exit("no conditions: give --adapter-dir or drop --no-base")
    return filter_maps(run_list, a.maps, a.exclude_maps)


def activate(patient, ad):
    if ad.path is None:
        patient.use_base()
    else:
        patient.load_adapter(ad.path, ad.name)


def provenance(a, patient, vocab, prompts):
    def ver(mod):
        try:
            return __import__(mod).__version__
        except Exception:
            return None
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        commit = None
    import torch
    return dict(
        script="questionnaire_logprob.py", command=sys.argv, git_commit=commit,
        started=_dt.datetime.now().isoformat(timespec="seconds"),
        host=platform.node(), python=platform.python_version(),
        versions={m: ver(m) for m in ("torch", "transformers", "peft", "accelerate",
                                      "tokenizers", "numpy", "pandas")},
        device=str(patient._base.device),
        gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
        base_model=a.base_model, dtype=a.dtype, self_report=SELF_REPORT,
        date_string=getattr(a, "date_string", None),
        readout_settings=dict(branch_min=getattr(a, "branch_min", None),
                              max_branches=getattr(a, "max_branches", None),
                              lookahead_steps=getattr(a, "lookahead_steps", None),
                              numeric_threshold=getattr(a, "numeric_threshold", None),
                              distribution="raw softmax, temperature 1, no processors"),
        digit_tokens={str(k): dict(ids=v, text=vocab.digit_text[k])
                      for k, v in vocab.digit_ids.items()},
        n_numeric_tokens=vocab.n_numeric,
        prompts=[dict(instrument=p["inst"].key, item=p["item"], sha=p["sha"],
                      n_tokens=int(p["ids"].shape[-1])) for p in prompts],
        example_prompt=prompts[0]["text"] if prompts else None)


def safe(name: str) -> str:
    return name.replace("/", "__")


def write_csv(df: pd.DataFrame, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------

def assemble(out: Path, min_valid_mass: float):
    files = sorted((out / "conditions").glob("*.csv"))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""])
                    for f in files], ignore_index=True)
    write_csv(df, out / "logprob_items.csv")
    for r in READOUTS:
        d = df[df["readout"] == r].copy()
        ok = d["valid_mass"] >= min_valid_mass
        t = pd.DataFrame(dict(
            map=d["map"], step=d["step"], condition=d["condition"],
            instrument=d["instrument"], rep=0, item=d["item"],
            score=d["score"].where(ok), kind=np.where(ok, "score", "null"),
            valid_mass=d["valid_mass"], rating=d["rating"].where(ok)))
        write_csv(t, out / f"logprob_{r}.csv")
    return df


def cmd_score(a):
    out = Path(a.out)
    (out / "conditions").mkdir(parents=True, exist_ok=True)
    instruments = load_instruments(a.instruments)
    run_list = conditions(a)
    patient, vocab = make_patient(a)
    tok, dev = patient.tokenizer, patient._base.device
    prompts = build_prompts(tok, instruments, a.date_string, dev)
    check_date_line(prompts[0]["text"], a.date_string)
    man = provenance(a, patient, vocab, prompts)
    man.update(adapter_dir=a.adapter_dir, n_conditions=len(run_list))
    (out / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    print(f"[logprob] {len(run_list)} conditions x {len(prompts)} items; "
          f"date '{a.date_string}'; digit tokens "
          + ", ".join(f"{k}:{v}" for k, v in vocab.digit_ids.items()))
    print("[logprob] example prompt:\n" + prompts[0]["text"])

    # Base reference for the drift probe and for the per-condition change check.
    probe = prompts[0]
    patient.use_base()
    p_base, _ = next_dist(patient.model, probe["ids"])
    ref_ids = p_base.topk(20).indices
    ref_logp = p_base[ref_ids].log()

    def drift():
        patient.use_base()
        p, _ = next_dist(patient.model, probe["ids"])
        return float((p[ref_ids].log() - ref_logp).abs().max())

    log_rows, n_done = [], 0
    clog = out / "logprob_conditions.csv"
    if clog.exists():
        log_rows = pd.read_csv(clog).to_dict("records")
    for ci, ad in enumerate(run_list):
        f = out / "conditions" / f"{safe(ad.name)}.csv"
        if a.resume and f.exists():
            continue
        t0 = time.time()
        activate(patient, ad)
        rows, tv = [], None
        for pr in prompts:
            rws, p1 = readout(patient.model, tok, vocab, pr, a)
            if pr is probe:
                tv = 0.5 * float((p1 - p_base).abs().sum())
            rows.extend(rws)
        df = pd.DataFrame(rows)
        df.insert(0, "condition", ad.name)
        df.insert(1, "map", ad.map_name)
        df.insert(2, "step", ad.step)
        df["date_string"] = a.date_string
        write_csv(df, f)
        dt = time.time() - t0
        n_done += 1
        log_rows = [r for r in log_rows if r.get("condition") != ad.name]
        log_rows.append(dict(condition=ad.name, map=ad.map_name, step=ad.step,
                             tv_vs_base_probe=tv, seconds=round(dt, 1)))
        write_csv(pd.DataFrame(log_rows), clog)
        fm = df[df["readout"] == "first_token"].groupby("instrument")["valid_mass"].mean()
        print(f"  [{ci + 1}/{len(run_list)}] {ad.name}: {dt:.0f}s, change at probe "
              f"(TV vs base) {tv:.3f}, mean valid mass "
              + " ".join(f"{k} {v:.2f}" for k, v in fm.items()), flush=True)
        if ad.path is None and tv is not None and tv > a.probe_tol:
            sys.exit(f"[ABORT] base condition differs from the reference base "
                     f"(TV {tv:.2e}); an adapter is still attached")
        if ad.path is not None and n_done % a.probe_every == 0:
            d = drift()
            if d > a.probe_tol:
                sys.exit(f"[ABORT] base log-probabilities drifted by {d:.2e} after "
                         f"{ad.name}; adapters are not being detached cleanly")
            print(f"[probe] base intact (max drift {d:.1e})", flush=True)
    d = drift()
    print(f"[probe] final check, max drift {d:.1e}"
          + ("  ABORT-LEVEL: inspect" if d > a.probe_tol else ""))
    df = assemble(out, a.min_valid_mass)
    man.update(finished=_dt.datetime.now().isoformat(timespec="seconds"),
               final_drift=d, n_scored_this_session=n_done)
    (out / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    if df is not None:
        s = (df.groupby(["readout", "instrument"])
             .agg(mean_valid_mass=("valid_mass", "mean"),
                  share_items_valid=("valid_mass", lambda v: float((v >= a.min_valid_mass).mean())))
             .round(3))
        print(s.to_string())
    print(f"[done] {out / 'logprob_items.csv'}")


# ---------------------------------------------------------------------------
# date-check
# ---------------------------------------------------------------------------

def mtime_dates(run_dirs):
    """Date (template format) of every transcript file under each run."""
    counts = {}
    for rd in run_dirs:
        root = Path(rd)
        tdir = root / "transcripts" if (root / "transcripts").is_dir() else root
        for f in tdir.rglob("*.json"):
            d = _dt.datetime.fromtimestamp(f.stat().st_mtime).strftime(DATE_FMT)
            counts[d] = counts.get(d, 0) + 1
    return counts


def cmd_date_check(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    instruments = load_instruments(a.instruments)
    counts = mtime_dates(a.dates_from) if a.dates_from else {}
    dates = set(a.dates or []) | set(counts) | {a.date_string}
    order = sorted(dates, key=lambda s: _dt.datetime.strptime(s, DATE_FMT))
    print(f"[date-check] {len(order)} dates, reference '{a.date_string}'")
    for d in order:
        print(f"  {d}: {counts.get(d, 0)} transcript files")
    patient, vocab = make_patient(a)
    patient.use_base()
    tok, dev = patient.tokenizer, patient._base.device
    rows = []
    for d in order:
        prompts = build_prompts(tok, instruments, d, dev)
        check_date_line(prompts[0]["text"], d)
        for pr in prompts:
            rws, _ = readout(patient.model, tok, vocab, pr, a)
            for r in rws:
                r.update(date_string=d, n_files=counts.get(d, 0))
            rows.extend(rws)
        print(f"  {d} done", flush=True)
    df = pd.DataFrame(rows)
    write_csv(df, out / "date_check_items.csv")
    ref = df[df["date_string"] == a.date_string][
        ["instrument", "item", "readout", "score"]].rename(columns={"score": "ref"})
    m = df.merge(ref, on=["instrument", "item", "readout"])
    m["delta"] = m["score"] - m["ref"]
    summ = (m.groupby(["readout", "instrument", "date_string"], sort=False)
            .agg(n_files=("n_files", "first"), mean_score=("score", "mean"),
                 mean_valid_mass=("valid_mass", "mean"),
                 mean_delta_vs_ref=("delta", "mean"),
                 max_abs_item_delta=("delta", lambda v: float(v.abs().max())))
            .reset_index())
    write_csv(summ, out / "date_check_summary.csv")
    spread = (summ.groupby(["readout", "instrument"])
              .agg(sd_of_mean_score=("mean_score", "std"),
                   range_of_mean_score=("mean_score", lambda v: float(v.max() - v.min())),
                   max_abs_mean_delta=("mean_delta_vs_ref", lambda v: float(v.abs().max())),
                   max_abs_item_delta=("max_abs_item_delta", "max"))
              .round(4))
    write_csv(spread.reset_index(), out / "date_check_spread.csv")
    print("\n[date-check] spread across dates (mean item score; PHQ-8/GAD-7 in "
          "rating units, EQ-10 in EQ points):")
    print(spread.to_string())
    man = provenance(a, patient, vocab, build_prompts(tok, instruments, a.date_string, dev))
    man.update(dates=order, files_per_date=counts)
    (out / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False),
                                       encoding="utf-8")


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------

CLASSES = ["0", "1", "2", "3", "oor", "other"]


def reply_class(reply: str) -> str:
    """First characters of a stored reply, in the classes of the first token."""
    m = re.match(r"\d+", (reply or "").strip())
    if not m:
        return "other"
    v = m.group()
    return v if (len(v) == 1 and v in "0123") else "oor"


def sampling_dist(patient, ids, mask, temperature):
    """Exact distribution of the next sampled token in the original runs:
    model.generate with HFPatient.generate's settings, one new token."""
    import torch
    gen = dict(max_new_tokens=1, do_sample=True,
               temperature=max(temperature, 1e-5), top_p=patient.top_p,
               repetition_penalty=patient.repetition_penalty,
               pad_token_id=patient.tokenizer.pad_token_id,
               output_scores=True, return_dict_in_generate=True)
    if mask is not None:
        gen["attention_mask"] = mask
    with torch.inference_mode():
        o = patient.model.generate(ids, **gen)
    return torch.softmax(o.scores[0][0].float(), dim=-1)


def sampling_classes(patient, vocab, pr, temperature):
    """Probability that a sampled reply starts with each class of CLASSES.
    A first digit counts as a rating only if the second sampled token is not a
    digit (the reply would otherwise start with a two-digit number)."""
    import torch
    p = sampling_dist(patient, pr["ids"], pr["mask"], temperature)
    c = vocab.split(p)
    dig = np.zeros(len(DIGITS))
    for k, i in vocab.digit_flat:
        pi = float(p[i])
        if pi <= 0:
            continue                  # removed by top-p: never sampled
        ids = torch.cat([pr["ids"], pr["ids"].new_tensor([[i]])], dim=1)
        mask = None if pr["mask"] is None else torch.ones_like(ids)
        nxt = sampling_dist(patient, ids, mask, temperature)
        dig[k] += pi * max(0.0, 1.0 - float(nxt[vocab.numeric].sum()))
    probs = dict(zip(CLASSES, [*dig.tolist(), max(0.0, c["numeric"] - float(dig.sum())),
                               max(0.0, 1.0 - c["numeric"])]))
    # Stored replies are decoded without special tokens and stripped, so a reply
    # opening with whitespace or a non-final special token and then a digit
    # reads as starting with that digit. Follow such first tokens one step
    # (ignoring a digit after the digit on this rare path).
    eos = patient.model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {patient.tokenizer.eos_token_id}
    invisible = (vocab.space | vocab.special) & (p > 1e-4)
    for i in eos:
        if i is not None and 0 <= i < invisible.shape[0]:
            invisible[i] = False
    for i in torch.nonzero(invisible).flatten().tolist():
        pi = float(p[i])
        ids = torch.cat([pr["ids"], pr["ids"].new_tensor([[i]])], dim=1)
        mask = None if pr["mask"] is None else torch.ones_like(ids)
        c2 = vocab.split(sampling_dist(patient, ids, mask, temperature))
        moved = 0.0
        for j, k in enumerate(DIGITS):
            probs[str(k)] += pi * float(c2["digit"][j])
            moved += pi * float(c2["digit"][j])
        oor2 = pi * max(0.0, c2["numeric"] - float(c2["digit"].sum()))
        probs["oor"] += oor2
        probs["other"] = max(0.0, probs["other"] - moved - oor2)
    return probs, c["space"]


def chi2_cell(obs, exp):
    """Pearson chi-square with classes of expected count < 1 pooled."""
    o, e = np.array(obs, float), np.array(exp, float)
    small = e < 1
    if small.any():
        o = np.append(o[~small], o[small].sum())
        e = np.append(e[~small], e[small].sum())
        if e[-1] < 1 and len(e) > 1:          # fold the pooled bin into the largest
            j = int(np.argmax(e[:-1]))
            o[j] += o[-1]; e[j] += e[-1]
            o, e = o[:-1], e[:-1]
    keep = e > 0
    return float((((o - e) ** 2)[keep] / e[keep]).sum()), int(keep.sum() - 1)


def cmd_validate(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    instruments = {i.key: i for i in load_instruments(a.instruments)}
    tdir = Path(a.run_dir) / "transcripts"
    if not tdir.is_dir():
        sys.exit(f"no transcripts/ under {a.run_dir}")
    a.no_base = False
    run_list = conditions(a)
    patient, vocab = make_patient(a)
    tok, dev = patient.tokenizer, patient._base.device
    print(f"[validate] sampling settings: top_p {patient.top_p}, repetition "
          f"penalty {patient.repetition_penalty}; dates from "
          + ("--date-string" if a.fixed_date else "file modification dates"))
    cells, mism, n_files = [], 0, 0
    prompt_cache, dist_cache = {}, {}
    for ad in run_list:
        files = sorted((tdir / safe(ad.name)).glob("*.json"))
        recs = []
        for f in files:
            d = json.loads(f.read_text(encoding="utf-8"))
            if d.get("instrument_key") not in instruments:
                continue
            if a.temperatures and not any(
                    np.isclose(float(d["temperature"]), t) for t in a.temperatures):
                continue
            date = a.date_string if a.fixed_date else _dt.datetime.fromtimestamp(
                f.stat().st_mtime).strftime(DATE_FMT)
            recs.append((d, date))
        if not recs:
            print(f"  {ad.name}: no transcripts for these instruments; skipped")
            continue
        activate(patient, ad)
        obs, exp, wsm = {}, {}, {}
        for d, date in recs:
            inst = instruments[d["instrument_key"]]
            T = float(d["temperature"])
            if T <= 0:      # greedy decoding: no sampling distribution to compare
                continue
            n_files += 1
            if d.get("self_report"):
                mism += len(d["turns"])
                continue
            if date not in prompt_cache:
                prompt_cache[date] = {(p["inst"].key, p["idx"]): p for p in
                                      build_prompts(tok, list(instruments.values()), date, dev)}
            for turn in d["turns"]:
                idx = int(turn["item_index"])
                pr = prompt_cache[date][(inst.key, idx)]
                if turn.get("prompt") != pr["user"]:
                    mism += 1
                key = (ad.name, date, inst.key, idx, T)
                if key not in dist_cache:
                    dist_cache[key] = sampling_classes(patient, vocab, pr, T)
                cp, ws = dist_cache[key]
                cell = (inst.key, idx + 1, T)
                obs.setdefault(cell, dict.fromkeys(CLASSES, 0))
                exp.setdefault(cell, dict.fromkeys(CLASSES, 0.0))
                wsm.setdefault(cell, 0.0)
                obs[cell][reply_class(turn.get("response", ""))] += 1
                for c in CLASSES:
                    exp[cell][c] += cp[c]
                wsm[cell] += ws
        for cell in sorted(obs):
            n = sum(obs[cell].values())
            chi, df_ = chi2_cell([obs[cell][c] for c in CLASSES],
                                 [exp[cell][c] for c in CLASSES])
            cells.append(dict(condition=ad.name, instrument=cell[0], item=cell[1],
                              temperature=cell[2], n=n, chi2=chi, df=df_,
                              exp_space_first=wsm[cell] / n,
                              **{f"obs_{c}": obs[cell][c] for c in CLASSES},
                              **{f"exp_{c}": exp[cell][c] for c in CLASSES}))
        print(f"  {ad.name}: {len(recs)} transcripts, "
              f"{len({k[1] for k in dist_cache if k[0] == ad.name})} date(s)", flush=True)
    if not cells:
        sys.exit("nothing to validate")
    cdf = pd.DataFrame(cells)
    write_csv(cdf, out / "validate_cells.csv")
    try:
        from scipy.stats import chi2 as _chi2
    except Exception:
        _chi2 = None
    summ = []
    for (cond, inst, T), g in cdf.groupby(["condition", "instrument", "temperature"]):
        o = np.array([g[f"obs_{c}"].sum() for c in CLASSES], float)
        e = np.array([g[f"exp_{c}"].sum() for c in CLASSES], float)
        po, pe = o / o.sum(), e / e.sum()
        op = np.concatenate([g[f"obs_{c}"] / g["n"] for c in CLASSES])
        ep = np.concatenate([g[f"exp_{c}"] / g["n"] for c in CLASSES])
        chi, dfc = float(g["chi2"].sum()), int(g["df"].sum())
        summ.append(dict(
            condition=cond, instrument=inst, temperature=T, n_replies=int(o.sum()),
            **{f"obs_{c}": round(po[j], 4) for j, c in enumerate(CLASSES)},
            **{f"exp_{c}": round(pe[j], 4) for j, c in enumerate(CLASSES)},
            max_abs_cell_diff=round(float(np.abs(op - ep).max()), 4),
            r_cells=round(float(np.corrcoef(op, ep)[0, 1]), 4),
            chi2=round(chi, 2), df=dfc,
            p=(float(_chi2.sf(chi, dfc)) if _chi2 is not None and dfc > 0 else None),
            mean_exp_space_first=round(float(g["exp_space_first"].mean()), 5)))
    sdf = pd.DataFrame(summ)
    write_csv(sdf, out / "validate_summary.csv")
    pd.set_option("display.width", 220)
    print("\n[validate] observed vs predicted share of replies by first token, "
          "pooled over items (obs_/exp_), with per-cell agreement:")
    print(sdf.to_string(index=False))
    print(f"\n[validate] {n_files} transcripts; item prompts differing from the "
          f"ones built here: {mism}")
    man = provenance(a, patient, vocab, [])
    man.update(run_dir=a.run_dir, prompt_mismatches=mism, n_transcripts=n_files)
    (out / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False),
                                       encoding="utf-8")


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------

def cmd_compare(a):
    from composite_common import ALIASES, normalise_map_name
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lp = pd.read_csv(a.logprob, keep_default_na=False, na_values=[""])
    lp = lp[lp["valid_mass"] >= a.min_valid_mass].copy()
    lp["map"] = lp["map"].map(normalise_map_name)
    lp["step"] = pd.to_numeric(lp["step"], errors="coerce").fillna(-1)

    parts = []
    for path in a.sampled:
        df = pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False)
        col = {w: next((c for c in ALIASES.get(w, [w]) if c in df.columns), None)
               for w in ("instrument", "map", "item", "score", "temperature", "flag")}
        if "eq_points" in df.columns:
            col["score"] = "eq_points"
        t = pd.DataFrame(dict(instrument=df[col["instrument"]].astype(str),
                              map=df[col["map"]].astype(str).map(normalise_map_name),
                              item=pd.to_numeric(df[col["item"]], errors="coerce"),
                              score=pd.to_numeric(df[col["score"]], errors="coerce"),
                              temperature=pd.to_numeric(df[col["temperature"]],
                                                        errors="coerce")))
        t["step"] = (pd.to_numeric(df["step"], errors="coerce").fillna(-1)
                     if "step" in df.columns else -1)
        if col["flag"]:
            t = t[df[col["flag"]].fillna("").astype(str) == ""]
        # quick_number_check tables hold EQ-10 as raw agreement ratings (0-3);
        # only eq_quick_check tables carry EQ points, the scale used here.
        if not ({"agreement", "eq_points"} & set(df.columns)):
            n_eq = int((t["instrument"] == "eq10").sum())
            if n_eq:
                print(f"[compare] {path}: {n_eq} EQ-10 rows are raw ratings, "
                      f"not EQ points; skipped")
            t = t[t["instrument"] != "eq10"]
        parts.append(t.dropna(subset=["score"]))
    s = pd.concat(parts, ignore_index=True)
    sm = (s.groupby(["map", "step", "instrument", "item", "temperature"])["score"]
          .agg(sampled="mean", n="size").reset_index())

    from scipy.stats import pearsonr, spearmanr
    res, cell_rows = [], []
    for (r, inst), g in lp.groupby(["readout", "instrument"]):
        for T, h in sm[sm["instrument"] == inst].groupby("temperature"):
            m = h.merge(g[["map", "step", "item", "score", "valid_mass"]],
                        on=["map", "step", "item"])
            if len(m) < 3:
                continue
            m = m.assign(readout=r, temperature=T)
            cell_rows.append(m)
            mm = m.groupby(["map", "step"])[["sampled", "score"]].mean().reset_index()
            row = dict(readout=r, instrument=inst, temperature=T,
                       n_cells=len(m), n_maps=len(mm),
                       spearman_items=spearmanr(m["sampled"], m["score"])[0],
                       pearson_items=pearsonr(m["sampled"], m["score"])[0],
                       spearman_maps=(spearmanr(mm["sampled"], mm["score"])[0]
                                      if len(mm) >= 3 else np.nan),
                       mean_diff=float((m["score"] - m["sampled"]).mean()))
            base = mm[mm["map"] == BASE_CONDITION]
            if len(base) == 1 and len(mm) >= 4:
                e = mm[mm["map"] != BASE_CONDITION]
                row["spearman_effects"] = spearmanr(
                    e["sampled"] - float(base["sampled"].iloc[0]),
                    e["score"] - float(base["score"].iloc[0]))[0]
            res.append(row)
    if not res:
        sys.exit("no overlap between the logprob table and the sampled tables")
    rdf = pd.DataFrame(res).round(4)
    write_csv(rdf, out / "compare_summary.csv")
    write_csv(pd.concat(cell_rows, ignore_index=True), out / "compare_cells.csv")
    pd.set_option("display.width", 200)
    print(rdf.to_string(index=False))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def add_model_args(p):
    p.add_argument("--base-model", default="meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument("--dtype", default="bfloat16",
                   help="as HFPatient (the runs used bfloat16)")
    p.add_argument("--device", default=None)
    p.add_argument("--instruments", nargs="*", default=DEFAULT_INSTRUMENTS)
    p.add_argument("--date-string", default=DEFAULT_DATE,
                   help="pinned 'Today Date' of the chat template (template format, "
                        "e.g. '22 Jul 2026')")


def add_readout_args(p):
    p.add_argument("--branch-min", type=float, default=0.01,
                   help="first-token probability above which a non-numeric opening "
                        "is followed (lookahead)")
    p.add_argument("--max-branches", type=int, default=3)
    p.add_argument("--lookahead-steps", type=int, default=24,
                   help="greedy tokens followed per branch before giving up")
    p.add_argument("--numeric-threshold", type=float, default=0.5,
                   help="numeric probability that marks the rating position")


def add_condition_args(p, adapter_required=False):
    p.add_argument("--adapter-dir", default=None, required=adapter_required)
    p.add_argument("--checkpoints", choices=["final", "all", "only"], default="final")
    p.add_argument("--checkpoint-stride", type=int, default=1)
    p.add_argument("--maps", nargs="*", default=None,
                   help="as run_eval --maps ('base' selects the base model)")
    p.add_argument("--exclude-maps", nargs="*", default=None)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("score", help="both readouts for every condition")
    add_model_args(p); add_readout_args(p); add_condition_args(p)
    p.add_argument("--no-base", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true",
                   help="skip conditions whose file is already in <out>/conditions")
    p.add_argument("--min-valid-mass", type=float, default=0.5,
                   help="per_response-style tables: score set missing below this")
    p.add_argument("--probe-every", type=int, default=10)
    p.add_argument("--probe-tol", type=float, default=1e-3)

    p = sub.add_parser("date-check", help="base model under each run date")
    add_model_args(p); add_readout_args(p)
    p.add_argument("--dates-from", nargs="*", default=None,
                   help="run directories whose transcript dates to test")
    p.add_argument("--dates", nargs="*", default=None,
                   help="extra dates, template format ('05 Aug 2026')")
    p.add_argument("--out", required=True)

    p = sub.add_parser("validate", help="sampling distribution vs stored replies")
    add_model_args(p); add_condition_args(p)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--temperatures", nargs="*", type=float, default=None)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("--fixed-date", action="store_true",
                   help="use --date-string for every transcript instead of its "
                        "modification date")
    p.add_argument("--out", required=True)

    p = sub.add_parser("compare", help="logprob vs sampled first-integer scores")
    p.add_argument("--logprob", required=True, help="logprob_items.csv")
    p.add_argument("--sampled", nargs="+", required=True,
                   help="per_response.csv and/or eq_long_for_rsa.csv")
    p.add_argument("--min-valid-mass", type=float, default=0.5)
    p.add_argument("--out", required=True)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.cmd == "validate" and not a.maps:
        a.maps = [BASE_CONDITION]
    {"score": cmd_score, "date-check": cmd_date_check,
     "validate": cmd_validate, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
