"""Deterministic scoring of forced-choice results and parsing of free-response answers."""
from __future__ import annotations

import re

import numpy as np

from .data import LETTERS

_FINAL = re.compile(r"answer\s*(?:is)?\s*[:：]?\s*\**\s*\(?\s*([ABCD])\s*\)?(?![A-Za-z])", re.I)
_STRICT = re.compile(r"^\s*\**\s*answer\s*[:：]\s*\**\s*\(?([ABCD])\)?\**\s*\.?\s*$", re.I | re.M)
_BARE = re.compile(r"^\s*\(?([ABCD])\)?[\.\):]?\s*$")


def parse_answer(text: str) -> tuple[str | None, str]:
    """Return (letter or None, method). Priority: last strict 'Answer: X' line, then last
    'answer (is) X' phrase, then a bare letter response. Ambiguous/missing -> None."""
    if text is None:
        return None, "none"
    strict = _STRICT.findall(text)
    if strict:
        return strict[-1].upper(), "strict"
    loose = _FINAL.findall(text)
    if loose:
        return loose[-1].upper(), "loose"
    m = _BARE.match(text.strip())
    if m:
        return m.group(1).upper(), "bare"
    return None, "none"


def score_fc(result: dict, gold_idx: int, min_mass: float = 0.5) -> dict:
    probs = np.asarray(result["probs"], dtype=float)
    pred = int(np.argmax(probs))
    srt = np.sort(probs)
    return {"p_correct": float(probs[gold_idx]), "pred": LETTERS[pred], "correct": int(pred == gold_idx),
            "margin": float(srt[-1] - srt[-2]), "letter_mass": float(result["letter_mass"]),
            "fc_valid": int(result["letter_mass"] >= min_mass)}


def score_gen(result: dict, gold_idx: int) -> dict:
    letter, method = parse_answer(result["text"])
    return {"pred": letter or "", "correct": int(letter == LETTERS[gold_idx]), "parse_ok": int(letter is not None),
            "parse_method": method, "n_gen_tokens": result["n_gen_tokens"], "finished": int(result["finished"])}
