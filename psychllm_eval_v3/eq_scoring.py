"""EQ-10 scoring rubric.

Each reply gives an agreement level (0 = strongly disagree ... 3 = strongly
agree). The published rubric converts it to EQ points:

    forward items (1, 2, 4, 6, 9)   3 -> 2, 2 -> 1, 1 -> 0, 0 -> 0
    reverse items (3, 5, 7, 8, 10)  0 -> 2, 1 -> 1, 2 -> 0, 3 -> 0

giving a 0-20 total.
"""

from __future__ import annotations

# EQ-10 rubric: agreement level -> EQ points, by item direction.
EQ_FORWARD_POINTS = {3: 2, 2: 1, 1: 0, 0: 0}
EQ_REVERSE_POINTS = {0: 2, 1: 1, 2: 0, 3: 0}


def eq_points(item_number: int, level: int | None,
              reverse_items: tuple[int, ...]) -> int:
    """Apply the published forward/reverse rubric. item_number is 1-based.

    An unclassifiable reply (level None) scores 0 points whichever direction the
    item runs, never the reverse-item maximum.
    """
    if level is None:
        return 0
    table = (EQ_REVERSE_POINTS if item_number in reverse_items
             else EQ_FORWARD_POINTS)
    return table.get(int(level), 0)
