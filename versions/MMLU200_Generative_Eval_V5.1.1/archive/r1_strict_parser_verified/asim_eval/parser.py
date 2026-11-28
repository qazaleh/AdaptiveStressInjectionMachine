"""Final-answer extraction and scoring. Identical for every condition and model.

Only lines that consist of `Final answer: X` (case-insensitive, optional surrounding whitespace, X in A-D) count.
Letters mentioned anywhere else (reasoning, option lists, partial lines, markdown-wrapped lines) are never used.
"""
from __future__ import annotations

import re

from . import config as C

_LINE = re.compile(C.FINAL_ANSWER_PATTERN, re.IGNORECASE)


def extract(text: str, hit_cap: bool) -> tuple[str | None, str]:
    """Return (letter or None, status); status in {valid, ambiguous, truncated, missing}."""
    found = [m.group(1).upper() for line in (text or "").splitlines() if (m := _LINE.match(line))]
    distinct = set(found)
    if len(distinct) > 1:
        return None, "ambiguous"
    if len(distinct) == 1:
        return found[-1], "valid"
    if hit_cap:
        return None, "truncated"
    return None, "missing"


def score(text: str, hit_cap: bool, gold: str) -> dict:
    letter, status = extract(text, hit_cap)
    return {"extracted": letter, "status": status, "correct": int(status == "valid" and letter == gold)}
