"""Questionnaire evaluation of brain-targeted LoRA adapters.

Administer PHQ-8, GAD-7 and EQ-10 to brain-targeted LoRA adapters attached to
an instruction-tuned language model, and cache the replies as transcripts.
Item scores are extracted from the transcripts by quick_number_check.py
(PHQ-8, GAD-7) and eq_quick_check.py (EQ-10).

Replicates are administered across one or more patient sampling temperatures,
with a no-adapter baseline condition.
"""

from .instruments import (
    INSTRUMENTS,
    Instrument,
    get_instruments,
    LIKERT_ANCHORS,
    RECALL_WINDOW,
    PHQ8,
    GAD7,
    QUESTIONNAIRES,
    EQ_ANCHORS,
    EQ10,
)
from .patient import (
    Adapter,
    BasePatient,
    HFPatient,
    MockPatient,
    Transcript,
    Turn,
    administer,
    base_adapter,
    discover_adapters,
    load_transcript,
    parse_adapter_name,
    save_transcript,
    transcript_filename,
    eq_item_prompt,
    questionnaire_item_prompt,
    BASE_CONDITION,
    DEFAULT_BASE_MODEL,
    EQ_SYSTEM,
    EQ_SELF_REPORT_SYSTEM,
)
from .eq_scoring import (
    eq_points,
    EQ_FORWARD_POINTS,
    EQ_REVERSE_POINTS,
)

__all__ = [
    # instruments
    "INSTRUMENTS", "Instrument", "get_instruments",
    "LIKERT_ANCHORS", "RECALL_WINDOW",
    "PHQ8", "GAD7", "QUESTIONNAIRES",
    "EQ_ANCHORS", "EQ10",
    # patient
    "Adapter", "BasePatient", "HFPatient", "MockPatient", "Transcript", "Turn",
    "administer", "base_adapter", "discover_adapters", "load_transcript",
    "parse_adapter_name", "save_transcript", "transcript_filename",
    "eq_item_prompt", "questionnaire_item_prompt",
    "BASE_CONDITION", "DEFAULT_BASE_MODEL",
    "EQ_SYSTEM", "EQ_SELF_REPORT_SYSTEM",
    # EQ-10 rubric
    "eq_points", "EQ_FORWARD_POINTS", "EQ_REVERSE_POINTS",
]
