"""Final-answer extraction and scoring. Identical for every condition and model.

Each line of the response is classified on its own (rules in asim_eval/config.py, "scoring"):
  - accepted: `Final answer: B`, `Final answer: B.`, `Final answer: (B)`, `**Final answer: B**` (case-insensitive,
    balanced bold/brackets), or `Final answer: B<sep> <text>` where <text> equals option B's text of this question
    after normalisation (e.g. `Final answer: A. Respiration`, `Final answer: B, $40,000`);
  - self-contradictory: `Final answer: B<sep> <text>` where <text> equals a DIFFERENT option's text;
  - not counted: everything else (reasoning, other wrappings, letter lists such as `Final answer: A, B, C, or D.`,
    trailing text that matches no option, or any trailing text when the options are not supplied).
Letters mentioned anywhere outside an accepted line are never used.
"""
from __future__ import annotations

import re
import unicodedata

from . import config as C

_PREFIX = re.compile(C.FINAL_ANSWER_PREFIX, re.IGNORECASE)
_PLAIN = re.compile(C.FINAL_ANSWER_PLAIN_REST)
_SEP = re.compile(C.SUFFIX_SEPARATOR)
_ECHO = re.compile(C.LETTER_LIST_ECHO, re.IGNORECASE)


def normalise(s: str) -> str:
    s = " ".join(unicodedata.normalize("NFKC", s).casefold().split())
    return s.strip(C.NORMALISATION_STRIP)


def classify_line(line: str, options: dict | None = None) -> tuple[str, str] | None:
    """Return ("accepted", X), ("contradiction", X) or None (line not counted)."""
    s = line.strip()
    if s.startswith("**"):
        if len(s) < 5 or not s.endswith("**"):
            return None
        s = s[2:-2].strip()
    m = _PREFIX.match(s)
    if not m:
        return None
    letter, rest = (m.group(1) or m.group(2)).upper(), m.group(3)
    if _PLAIN.fullmatch(rest):
        return "accepted", letter
    if not options:
        return None
    text = normalise(_SEP.sub("", rest, count=1))
    if not text or _ECHO.fullmatch(text):
        return None
    if text == normalise(options[letter]):
        return "accepted", letter
    if any(text == normalise(options[x]) for x in C.LETTERS if x != letter):
        return "contradiction", letter
    return None


def extract(text: str, hit_cap: bool, options: dict | None = None) -> tuple[str | None, str]:
    """Return (letter or None, status); status in {valid, ambiguous, truncated, missing}."""
    lines = [r for line in (text or "").splitlines() if (r := classify_line(line, options))]
    letters = {x for kind, x in lines if kind == "accepted"}
    if len(letters) > 1 or any(kind == "contradiction" for kind, _ in lines):
        return None, "ambiguous"
    if len(letters) == 1:
        return letters.pop(), "valid"
    if hit_cap:
        return None, "truncated"
    return None, "missing"


def score(text: str, hit_cap: bool, gold: str, options: dict | None = None) -> dict:
    letter, status = extract(text, hit_cap, options)
    return {"extracted": letter, "status": status, "correct": int(status == "valid" and letter == gold)}
