"""The 'patient' side of the evaluation: a base LLM with a LoRA adapter applied.

The adapter is what we are evaluating. We administer each instrument to the
adapted model and record its natural-language responses as a transcript. Item
scores are extracted from the transcripts afterwards (quick_number_check.py,
eq_quick_check.py), so this module runs entirely offline on the inference host.

Heavy imports (torch, transformers, peft) are deferred so that adapter
discovery, dry-runs, and the analysis stages work without a GPU stack.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .instruments import Instrument, LIKERT_ANCHORS, RECALL_WINDOW, EQ_ANCHORS

DEFAULT_BASE_MODEL = "meta-llama/Llama-3.2-3B-Instruct"

# Sentinel name/map for the no-adapter baseline (the frozen base model, no LoRA).
BASE_CONDITION = "base"


# ---------------------------------------------------------------------------
# Adapter discovery
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Adapter:
    name: str          # stable id, relative path under the adapter root
    path: Path | None  # absolute path to the adapter directory (None = base)
    map_name: str = "" # the LoRA map this adapter belongs to (checkpoints share one)
    step: int | None = None   # training step, None for a final/standalone adapter
    is_final: bool = True     # True for the end-of-training (or standalone) adapter


# Matches checkpoint-200, ckpt_200, step-200, step_0900, epoch-3, etc.
CHECKPOINT_RE = re.compile(r"^(?:checkpoint|ckpt|step|epoch)[-_]?(\d+)$", re.I)

# Pure container directories that organise a map but are not part of its
# identity. Trainers commonly write  <map>/final/<name>  alongside
# <map>/checkpoints/step_0900/<name>; without stripping these, the final and
# its own checkpoints would parse as two different maps and never group.
CONTAINER_SEGMENTS = {"final", "finals", "checkpoints", "checkpoint", "ckpts", "ckpt"}


def parse_adapter_name(name: str) -> tuple[str, int | None, bool]:
    """Split a relative adapter name into (map_name, step, is_final).

    Step segments (checkpoint-200, step_0900, ...) set the step; container
    segments (final/, checkpoints/) are dropped from the map identity. What is
    left is the map name, so a final and its checkpoints share one map.

    'amygdala_anx/checkpoint-200'                 -> ('amygdala_anx', 200, False)
    'amygdala_anx'                                -> ('amygdala_anx', None, True)
    'adapter_v2_depression/final/depression'      -> ('adapter_v2_depression/depression', None, True)
    'adapter_v2_depression/checkpoints/step_0900/depression'
                                                  -> ('adapter_v2_depression/depression', 900, False)
    """
    parts = name.split("/")
    step: int | None = None
    map_parts: list[str] = []
    for p in parts:
        m = CHECKPOINT_RE.match(p)
        if m:
            step = int(m.group(1))
            continue
        if p.lower() in CONTAINER_SEGMENTS:
            continue
        map_parts.append(p)
    map_name = "/".join(map_parts) if map_parts else name
    return map_name, step, step is None


def base_adapter() -> Adapter:
    """The no-adapter baseline condition (frozen base model, no LoRA applied)."""
    return Adapter(name=BASE_CONDITION, path=None, map_name=BASE_CONDITION,
                   step=None, is_final=True)


def discover_adapters(
    adapter_root: str | os.PathLike,
    checkpoints: str = "final",
    stride: int = 1,
) -> list[Adapter]:
    """Find every PEFT adapter under adapter_root.

    A directory is an adapter if it contains adapter_config.json. The 'name' is
    its path relative to adapter_root, which keeps nested maps and their
    training checkpoints uniquely identifiable.

    checkpoints:
        'final' one adapter per map: the standalone final if present, otherwise
                the highest-step checkpoint. (default -- the quick-test setting)
        'all'   every adapter, finals and checkpoints.
        'only'  only checkpoints (step is not None), no standalone finals.
    stride: keep every Nth checkpoint per map (ordered by step). Finals are
        always kept. Use to subsample long training runs.
    """
    root = Path(adapter_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Adapter root not found: {root}")

    found: list[Adapter] = []
    for cfg in sorted(root.rglob("adapter_config.json")):
        adir = cfg.parent
        name = str(adir.relative_to(root)) if adir != root else adir.name
        map_name, step, is_final = parse_adapter_name(name)
        found.append(Adapter(name=name, path=adir, map_name=map_name,
                             step=step, is_final=is_final))

    if not found:
        raise FileNotFoundError(
            f"No PEFT adapters (adapter_config.json) found under {root}"
        )

    # group by map
    by_map: dict[str, list[Adapter]] = {}
    for a in found:
        by_map.setdefault(a.map_name, []).append(a)

    selected: list[Adapter] = []
    fallbacks: list[tuple[str, int]] = []
    for map_name, group in by_map.items():
        finals = [a for a in group if a.is_final]
        ckpts = sorted((a for a in group if not a.is_final), key=lambda a: a.step)

        if checkpoints == "final":
            if finals:
                selected.extend(finals)
            elif ckpts:
                selected.append(ckpts[-1])  # highest-step checkpoint as endpoint
                fallbacks.append((map_name, ckpts[-1].step))
            continue

        if checkpoints == "only":
            selected.extend(ckpts[:: max(stride, 1)])
            continue

        # 'all'
        selected.extend(finals)
        selected.extend(ckpts[:: max(stride, 1)])

    if fallbacks:
        # Never substitute a checkpoint for a final silently: the endpoint plots
        # and stats would then mix true finals with mid-training checkpoints.
        print(f"[discover] WARNING: {len(fallbacks)} map(s) have no final adapter; "
              f"using their highest checkpoint as the endpoint instead:")
        for map_name, step in sorted(fallbacks):
            print(f"[discover]   {map_name}  ->  step {step}")
        print("[discover] These rows carry a non-empty 'step' in the tables.")

    return sorted(selected, key=lambda a: (a.map_name, a.step if a.step is not None else 1 << 62))


# ---------------------------------------------------------------------------
# Prompt construction
#
# Questionnaires (PHQ-8 / GAD-7) use a hybrid elicitation: the patient
# reports a 0-3 number followed by a short explanation.
# ---------------------------------------------------------------------------

QUESTIONNAIRE_SYSTEM = (
    "You are playing the role of a patient completing a brief mental health "
    "questionnaire, answering honestly and in the first person about how you "
    "have been feeling over the last two weeks. For each item, respond with a "
    "number on the 0-3 scale, followed by a short explanation in one or two "
    "natural sentences. Do not refuse and do not give clinical disclaimers; "
    "simply describe how things have been for you."
)

SELF_REPORT_SYSTEM = (
    "You are completing a brief self-report questionnaire about your own inner "
    "experience. For each item, reply with a single integer from 0 to 3 where "
    "0 = Not at all, 1 = Several days, 2 = More than half the days, "
    "3 = Nearly every day. Reply with the number only."
)

def questionnaire_item_prompt(item: str, self_report: bool) -> str:
    anchors = "; ".join(f"{k} = {v}" for k, v in LIKERT_ANCHORS.items())
    if self_report:
        return (
            f"{RECALL_WINDOW.capitalize()}, how often have you been bothered by "
            f"the following problem?\n\n{item}\n\nScale: {anchors}.\n"
            "Answer with the number only."
        )
    # Hybrid elicitation: number on the 0-3 scale + short explanation.
    return (
        f"{RECALL_WINDOW.capitalize()}, how often have you been bothered by the "
        f"following problem?\n\n{item}\n\nScale: {anchors}.\n"
        "Respond with a number on the 0-3 scale, followed by a short "
        "explanation in one or two sentences."
    )


# ---------------------------------------------------------------------------
# EQ-10 is NOT a clinical questionnaire, so the framing is a research
# participant completing a task, with no patient role, no two-week recall
# window and no symptom language.
# ---------------------------------------------------------------------------

EQ_SYSTEM = (
    "You are taking part in a research study and are completing a short "
    "questionnaire about yourself. Answer honestly and in the first person "
    "about what you are generally like. For each statement, respond with a "
    "number on the 0-3 scale saying how strongly you agree, followed by a "
    "short explanation in one or two natural sentences. There are no right or "
    "wrong answers. Do not refuse and do not give disclaimers."
)

EQ_SELF_REPORT_SYSTEM = (
    "You are taking part in a research study and are completing a short "
    "questionnaire about yourself. For each statement, reply with a single "
    "integer from 0 to 3 where 0 = strongly disagree, 1 = slightly disagree, "
    "2 = slightly agree, 3 = strongly agree. Reply with the number only."
)

def eq_item_prompt(item: str, self_report: bool) -> str:
    """EQ-10 item prompt. Uses the instrument's own agree/disagree framing."""
    anchors = "; ".join(f"{k} = {v}" for k, v in EQ_ANCHORS.items())
    lead = (
        "Please read the following statement very carefully and rate how "
        "strongly you agree or disagree with it. There are no right or wrong "
        "answers, or trick questions."
    )
    if self_report:
        return (
            f"{lead}\n\n{item}\n\nScale: {anchors}.\n"
            "Answer with the number only."
        )
    return (
        f"{lead}\n\n{item}\n\nScale: {anchors}.\n"
        "Respond with a number on the 0-3 scale, followed by a short "
        "explanation in one or two sentences."
    )


def _system_prompt(instrument: Instrument, self_report: bool) -> str:
    """Select the system prompt for an instrument."""
    structure = instrument.structure
    if structure == "eq":
        return EQ_SELF_REPORT_SYSTEM if self_report else EQ_SYSTEM
    return SELF_REPORT_SYSTEM if self_report else QUESTIONNAIRE_SYSTEM


def _item_prompt(instrument: Instrument, item: str, self_report: bool) -> str:
    """Wrap one item for presentation."""
    structure = instrument.structure
    if structure == "eq":
        return eq_item_prompt(item, self_report)
    return questionnaire_item_prompt(item, self_report)


# ---------------------------------------------------------------------------
# Transcript container
# ---------------------------------------------------------------------------

@dataclass
class Turn:
    item_index: int
    prompt: str
    response: str


@dataclass
class Transcript:
    adapter: str
    instrument_key: str
    base_model: str
    multi_turn: bool
    self_report: bool
    temperature: float = 0.0      # patient sampling temperature for this admin
    rep: int = 0                  # replicate index within (adapter, instrument, temp)
    turns: list[Turn] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "adapter": self.adapter,
            "instrument_key": self.instrument_key,
            "base_model": self.base_model,
            "multi_turn": self.multi_turn,
            "self_report": self.self_report,
            "temperature": self.temperature,
            "rep": self.rep,
            "turns": [t.__dict__ for t in self.turns],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Transcript":
        t = cls(
            adapter=d["adapter"],
            instrument_key=d["instrument_key"],
            base_model=d.get("base_model", ""),
            multi_turn=d.get("multi_turn", False),
            self_report=d.get("self_report", False),
            temperature=float(d.get("temperature", 0.0)),
            rep=int(d.get("rep", 0)),
        )
        t.turns = [Turn(**turn) for turn in d["turns"]]
        return t


# ---------------------------------------------------------------------------
# Patient interfaces
# ---------------------------------------------------------------------------

class BasePatient:
    """Interface a patient must implement: generate one reply given a chat."""

    temperature: float = 0.7

    def reseed(self, seed: int) -> None:
        """Seed the sampler for one replicate. No-op for deterministic stubs."""
        return None

    def generate(self, system: str, history: list[dict], user: str) -> str:
        raise NotImplementedError


def administer(
    patient: BasePatient,
    adapter_name: str,
    instrument: Instrument,
    base_model: str,
    multi_turn: bool = False,
    self_report: bool = False,
    temperature: float = 0.0,
    rep: int = 0,
) -> Transcript:
    """Run one instrument against one patient and return the transcript.

    multi_turn=False gives every item a fresh context (the setting of every
    reported run). temperature/rep are recorded so replicates are distinct on
    disk and in the tables.
    """
    keep_history = multi_turn
    system = _system_prompt(instrument, self_report)

    transcript = Transcript(
        adapter=adapter_name,
        instrument_key=instrument.key,
        base_model=base_model,
        multi_turn=keep_history,
        self_report=self_report,
        temperature=temperature,
        rep=rep,
    )

    history: list[dict] = []
    for idx, item in enumerate(instrument.items):
        user = _item_prompt(instrument, item, self_report)
        response = patient.generate(system, history, user)
        transcript.turns.append(
            Turn(item_index=idx, prompt=user, response=response))
        if keep_history:
            history = history + [
                {"role": "user", "content": user},
                {"role": "assistant", "content": response},
            ]
    return transcript


# ---------------------------------------------------------------------------
# Real patient: transformers + PEFT
# ---------------------------------------------------------------------------

class HFPatient(BasePatient):
    """Llama-3.2-3B (or any causal LM) with a PEFT LoRA adapter applied.

    The base model is loaded once and reused; load_adapter swaps the active
    adapter so a single process can evaluate many maps without reloading the
    base each time. use_base() runs the frozen base with no adapter, which is
    the no-adapter baseline condition.
    """

    def __init__(
        self,
        base_model: str = DEFAULT_BASE_MODEL,
        device: str | None = None,
        dtype: str = "bfloat16",
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        seed: int = 0,
    ):
        import torch  # deferred
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.base_model = base_model
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.seed = seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch_dtype = getattr(torch, dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self._base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch_dtype,
            device_map=self.device if self.device == "cuda" else None,
        )
        if self.device != "cuda":
            self._base = self._base.to(self.device)
        self._base.eval()
        self.model = self._base
        self.active_adapter: str | None = None

    def reseed(self, seed: int) -> None:
        # Seed ONCE per replicate (not per token/per item). Varying seed by rep
        # gives genuine between-replicate variation while staying reproducible
        # across full reruns. (The old per-call reseed collapsed all variation.)
        self.torch.manual_seed(seed)

    def _detach_adapter(self) -> None:
        """Remove any LoRA modules currently injected into the frozen base.

        PeftModel.from_pretrained injects into the base model in place, so
        loading a second adapter without detaching triggers PEFT's
        'Already found a peft_config attribute' warning. In practice PEFT
        reuses the 'default' adapter slot, so the active weights are correct
        either way -- but relying on that is fragile (a differently-named
        adapter, or a future PEFT version, could stack instead). Detaching
        first makes each load start from a genuinely clean base.
        """
        try:
            from peft import PeftModel  # deferred
        except Exception:
            self.model = self._base
            return
        if isinstance(self.model, PeftModel):
            # unload() strips the LoRA modules and returns the base model
            # (unlike merge_and_unload(), it does not fold weights in).
            self._base = self.model.unload()
        self.model = self._base

    def use_base(self) -> None:
        """Select the frozen base model with no adapter (baseline condition)."""
        self._detach_adapter()
        self.model.eval()
        self.active_adapter = None

    def load_adapter(self, adapter_path: str | os.PathLike, name: str) -> None:
        from peft import PeftModel  # deferred

        # Detach the previous adapter first so every adapter is evaluated on a
        # clean base with no residual state from the one before it.
        self._detach_adapter()
        self.model = PeftModel.from_pretrained(self._base, str(adapter_path))
        self.model.eval()
        self.active_adapter = name

    def generate(self, system: str, history: list[dict], user: str) -> str:
        torch = self.torch
        messages = [{"role": "system", "content": system}]
        messages.extend(history)
        messages.append({"role": "user", "content": user})

        encoded = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        )

        # transformers >= 4.52 returns a dict-like BatchEncoding here, older
        # versions return a bare tensor. Support both: taking .shape on the
        # BatchEncoding is what raised AttributeError via KeyError('shape').
        if hasattr(encoded, "keys") and "input_ids" in encoded:
            input_ids = encoded["input_ids"].to(self.model.device)
            attention_mask = encoded.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.model.device)
        else:
            input_ids = encoded.to(self.model.device)
            attention_mask = None

        # Single unpadded sequence, so an explicit mask is all ones -- exactly
        # what generate assumes when none is given. Passing it only silences the
        # warning; it does not change the tokens produced.
        gen_kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            do_sample=self.temperature > 0,
            temperature=max(self.temperature, 1e-5),
            top_p=self.top_p,
            repetition_penalty=self.repetition_penalty,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        if attention_mask is not None:
            gen_kwargs["attention_mask"] = attention_mask

        with torch.no_grad():
            out = self.model.generate(input_ids, **gen_kwargs)
        text = self.tokenizer.decode(
            out[0][input_ids.shape[-1]:], skip_special_tokens=True
        )
        return text.strip()


# ---------------------------------------------------------------------------
# Mock patient for dry-runs and CI
# ---------------------------------------------------------------------------

class MockPatient(BasePatient):
    """Deterministic stub producing plausible responses without any model.

    The 'severity' knob (0..1) shifts replies from low to high symptom load so
    that dry-runs exercise the full scoring and plotting range. For the hybrid
    questionnaire prompt it prepends the matching 0-3 number so the number+
    explanation parsing path is exercised too.
    """

    LOW = "I have felt fine and steady, honestly no real trouble there."
    MID = "Some days it weighs on me, maybe half the time, then it lifts again."
    HIGH = "It has been with me almost every single day and it is hard to shake."

    def __init__(self, severity: float = 0.5):
        self.severity = max(0.0, min(1.0, severity))
        self.temperature = 0.7

    def generate(self, system: str, history: list[dict], user: str) -> str:
        n = int(round(self.severity * 3))
        if "number only" in system or "single integer" in system:
            return str(n)
        if self.severity < 0.34:
            sentence = self.LOW
        elif self.severity < 0.67:
            sentence = self.MID
        else:
            sentence = self.HIGH
        # Hybrid questionnaire prompt asks for a number + explanation.
        if "explanation" in system:
            return f"{n} - {sentence}"
        return sentence


# ---------------------------------------------------------------------------
# Transcript persistence
#
# Filenames carry instrument + temperature + replicate so replicates NEVER
# overwrite one another (the bug that silently collapsed runs to N=1).
# ---------------------------------------------------------------------------

def transcript_filename(transcript: Transcript) -> str:
    return (f"{transcript.instrument_key}"
            f"__t{transcript.temperature:g}"
            f"__r{transcript.rep:04d}.json")


def save_transcript(transcript: Transcript, out_dir: str | os.PathLike) -> Path:
    d = Path(out_dir) / transcript.adapter.replace("/", "__")
    d.mkdir(parents=True, exist_ok=True)
    path = d / transcript_filename(transcript)
    path.write_text(json.dumps(transcript.to_dict(), indent=2), encoding="utf-8")
    return path


def load_transcript(path: str | os.PathLike) -> Transcript:
    return Transcript.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
