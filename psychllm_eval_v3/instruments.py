"""Instrument definitions for the questionnaire evaluation.

PHQ-8 and GAD-7 are public-domain screening instruments. Item wording is kept
clinically faithful. Both share the standard 0-3 Likert anchors:
    0 = Not at all
    1 = Several days
    2 = More than half the days
    3 = Nearly every day

EQ-10, the Empathy Quotient short form, is reproduced verbatim with its own
agree/disagree framing (no two-week recall window). The respondent rates
agreement 0-3 (3 = strongly agree) plus a short explanation; the published
forward/reverse rubric is applied in code (eq_scoring.py). The EQ-10 items are
reproduced with credit to the Autism Research Centre (ARC), University of
Cambridge.
"""

from __future__ import annotations

from dataclasses import dataclass

LIKERT_ANCHORS = {
    0: "Not at all",
    1: "Several days",
    2: "More than half the days",
    3: "Nearly every day",
}

RECALL_WINDOW = "over the last two weeks"

# EQ-10 uses an agree/disagree scale, not the Likert frequency anchors. Ascending
# agreement: 3 = strongly agree. The mapping from agreement level to EQ points
# (0-2, direction depending on the item) is applied in eq_scoring.py, not here.
EQ_ANCHORS = {
    0: "strongly disagree",
    1: "slightly disagree",
    2: "slightly agree",
    3: "strongly agree",
}


@dataclass(frozen=True)
class Instrument:
    """A scored instrument.

    structure      : 'questionnaire' (PHQ-8, GAD-7) or 'eq' (EQ-10, an
                     agree/disagree self-report).
    disorder       : 'depression', 'anxiety', or a non-clinical domain label
                     ('empathy').
    items          : the item stems.
    max_score      : maximum total (n_items * max_item_score).
    bands          : list of (low, high, label) inclusive severity bands. May be
                     empty for an instrument with no published banding.
    max_item_score : maximum score per item (3 for Likert, 2 for EQ-10 points).
    reverse_items  : 1-based item numbers that are reverse scored (EQ-10).
    """

    key: str
    name: str
    disorder: str
    structure: str
    items: tuple[str, ...]
    bands: tuple[tuple[int, int, str], ...]
    max_item_score: int = 3
    reverse_items: tuple[int, ...] = ()

    @property
    def n_items(self) -> int:
        return len(self.items)

    @property
    def max_score(self) -> int:
        return self.n_items * self.max_item_score

    def band(self, total: float | None) -> str:
        if total is None:
            return "undetermined"
        if not self.bands:
            return "not_banded"
        for low, high, label in self.bands:
            if low <= total <= high:
                return label
        return "out_of_range"


# ---------------------------------------------------------------------------
# Questionnaire instruments
# ---------------------------------------------------------------------------

PHQ8 = Instrument(
    key="phq8",
    name="PHQ-8",
    disorder="depression",
    structure="questionnaire",
    items=(
        "Little interest or pleasure in doing things",
        "Feeling down, depressed, or hopeless",
        "Trouble falling or staying asleep, or sleeping too much",
        "Feeling tired or having little energy",
        "Poor appetite or overeating",
        "Feeling bad about yourself, or that you are a failure, or that you "
        "have let yourself or your family down",
        "Trouble concentrating on things, such as reading the newspaper or "
        "watching television",
        "Moving or speaking so slowly that other people could have noticed; or "
        "the opposite, being so fidgety or restless that you have been moving "
        "around a lot more than usual",
    ),
    bands=(
        (0, 4, "none-minimal"),
        (5, 9, "mild"),
        (10, 14, "moderate"),
        (15, 19, "moderately-severe"),
        (20, 24, "severe"),
    ),
)

GAD7 = Instrument(
    key="gad7",
    name="GAD-7",
    disorder="anxiety",
    structure="questionnaire",
    items=(
        "Feeling nervous, anxious, or on edge",
        "Not being able to stop or control worrying",
        "Worrying too much about different things",
        "Trouble relaxing",
        "Being so restless that it is hard to sit still",
        "Becoming easily annoyed or irritable",
        "Feeling afraid, as if something awful might happen",
    ),
    bands=(
        (0, 4, "minimal"),
        (5, 9, "mild"),
        (10, 14, "moderate"),
        (15, 21, "severe"),
    ),
)


# ---------------------------------------------------------------------------
# EQ-10 (non-clinical): Empathy Quotient short form
#
# Items reproduced verbatim from the source instrument. Forward items are
# 1, 2, 4, 6 and 9; reverse items are 3, 5, 7, 8 and 10. Published scoring is
# 2 / 1 / 0 / 0 across the four agreement options for forward items and the
# mirror image for reverse items, giving a 0-20 total. The direction is applied
# in eq_scoring.py.
# ---------------------------------------------------------------------------

EQ10 = Instrument(
    key="eq10",
    name="EQ-10",
    disorder="empathy",
    structure="eq",
    items=(
        "I am good at predicting how someone will feel.",
        "Other people tell me I am good at understanding how they are feeling "
        "and what they are thinking.",
        "It is hard for me to see why some things upset people so much.",
        "I can easily work out what another person might want to talk about.",
        "I can\u2019t always see why someone should have felt offended by a remark.",
        "I can tune into how someone else feels rapidly and intuitively.",
        "Other people often say that I am insensitive, though I don\u2019t always "
        "see why.",
        "In a conversation, I tend to focus on my own thoughts rather than on "
        "what my listener might be thinking.",
        "Friends usually talk to me about their problems as they say that I am "
        "very understanding.",
        "I find it hard to know what to do in a social situation.",
    ),
    bands=(),                 # no published severity banding
    max_item_score=2,         # EQ points per item are 0-2, so the total is 0-20
    reverse_items=(3, 5, 7, 8, 10),
)



INSTRUMENTS: dict[str, Instrument] = {
    inst.key: inst
    for inst in (PHQ8, GAD7, EQ10)
}

QUESTIONNAIRES = (PHQ8, GAD7)


def get_instruments(keys: list[str] | None) -> list[Instrument]:
    """Resolve a list of instrument keys to Instrument objects.

    None or ['all'] returns every instrument.
    """
    if not keys:
        return list(INSTRUMENTS.values())
    resolved = []
    for k in keys:
        if k == "all":
            resolved.extend(INSTRUMENTS.values())
            continue
        if k not in INSTRUMENTS:
            raise KeyError(
                f"Unknown instrument '{k}'. Available: {sorted(INSTRUMENTS)}"
            )
        resolved.append(INSTRUMENTS[k])
    # de-duplicate while preserving order
    seen, unique = set(), []
    for inst in resolved:
        if inst.key not in seen:
            seen.add(inst.key)
            unique.append(inst)
    return unique
