"""Answer parser, fixed before inference. Pure Python (used by both venvs and the tests).

A response is VALID only if it yields one unambiguous choice letter:
  * after optional leading whitespace / markdown / brackets / quotes and an optional
    "answer:" / "the answer is" / "the correct answer is" prefix (case-insensitive),
    the response starts with an uppercase A, B, C or D that is not part of a longer word
    ("B", "B.", "(B)", "**B**", "B) text", "Answer: B" are all B);
  * and no second, different letter is offered as an alternative later in the response
    ("B or C", "B, C", "B/C", "B and C" -> ambiguous).
Everything else is INVALID and scored incorrect: empty output, no leading letter
(e.g. a sentence or the option text alone), lowercase letters, or ambiguity.
"""
from __future__ import annotations

import re

_LEAD = re.compile(
    r"""^[\s*_(\["'`]*"""
    r"""(?:(?i:(?:the\s+)?(?:correct\s+)?answer(?:\s+is)?)\s*[:\-]?\s*[*_(\["'`]*)?"""
    r"""([ABCD])(?![A-Za-z0-9])""")
_ALT = re.compile(r"""(?:\bor\b|\band\b|,|/|&)\s*[*_(\["'`]*([ABCD])(?![A-Za-z0-9])""")


def parse(text: str | None) -> tuple[str | None, str]:
    """Return (letter or None, status) with status in {valid, empty, no_letter, ambiguous}."""
    if text is None or not text.strip():
        return None, "empty"
    m = _LEAD.match(text)
    if not m:
        return None, "no_letter"
    letter = m.group(1)
    if {a for a in _ALT.findall(text[m.end():])} - {letter}:
        return None, "ambiguous"
    return letter, "valid"
