"""Parser/scorer unit tests on synthetic responses (no model)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asim_eval.parser import extract, score  # noqa: E402


@pytest.mark.parametrize("text,cap,expected", [
    # correct format
    ("The answer follows.\nFinal answer: B", False, ("B", "valid")),
    ("Final answer: D", False, ("D", "valid")),
    # lowercase label and letter
    ("reasoning...\nfinal answer: c", False, ("C", "valid")),
    ("FINAL ANSWER: a", False, ("A", "valid")),
    # surrounding whitespace on the line, and no space after the colon
    ("x\n   Final answer:   A   \n", False, ("A", "valid")),
    ("Final answer:B", False, ("B", "valid")),
    # multiline reasoning that mentions other letters; only the final-answer line counts
    ("Option A is wrong.\nB looks plausible, but C fits best.\n\nFinal answer: C", False, ("C", "valid")),
    # repeated but consistent final-answer lines
    ("Final answer: B\nTo restate:\nFinal answer: B", False, ("B", "valid")),
    # final-answer line followed by more text is still the explicit line
    ("Final answer: A\nThat is my choice.", False, ("A", "valid")),
    # Windows line endings
    ("Because...\r\nFinal answer: D\r\n", False, ("D", "valid")),
    # conflicting final-answer lines
    ("Final answer: A\nWait, actually\nFinal answer: C", False, (None, "ambiguous")),
    ("Final answer: a\nfinal answer: B", True, (None, "ambiguous")),
    # missing: no explicit final-answer line, even if a letter is obvious from the reasoning
    ("The correct option is B.", False, (None, "missing")),
    ("B", False, (None, "missing")),
    ("Answer: B", False, (None, "missing")),
    ("", False, (None, "missing")),
    # the four accepted forms, case-insensitive
    ("reasoning\nFinal answer: B.", False, ("B", "valid")),
    ("reasoning\nFinal answer: (B)", False, ("B", "valid")),
    ("reasoning\n**Final answer: B**", False, ("B", "valid")),
    ("final answer: (c).", False, ("C", "valid")),
    ("**FINAL ANSWER: d**", False, ("D", "valid")),
    ("  **Final answer: (A).**  ", False, ("A", "valid")),
    ("Final answer: ( b )", False, ("B", "valid")),
    # mixed accepted forms that agree -> valid; that disagree -> ambiguous
    ("**Final answer: B**\nFinal answer: (B).", False, ("B", "valid")),
    ("Final answer: (A)\n**Final answer: C**", False, (None, "ambiguous")),
    # anything else is not accepted (no inference)
    ("Final answer: E", False, (None, "missing")),
    ("Final answer: B or C", False, (None, "missing")),
    ("The final answer: B is my pick", False, (None, "missing")),
    ("**Final answer: B", False, (None, "missing")),
    ("Final answer: B**", False, (None, "missing")),
    ("Final answer: (B", False, (None, "missing")),
    ("Final answer: B)", False, (None, "missing")),
    ("**Final answer:** B", False, (None, "missing")),
    ("*Final answer: B*", False, (None, "missing")),
    ("Final answer: [B]", False, (None, "missing")),
    ("Final answer: B!", False, (None, "missing")),
    ("Final answer: B..", False, (None, "missing")),
    ("Final answer: B. Because it fits.", False, (None, "missing")),
    ("> Final answer: B", False, (None, "missing")),
    ("Final answer: B (photosynthesis)", False, (None, "missing")),
    # truncation with only a malformed line stays truncated
    ("Working...\n**Final answer: B", True, (None, "truncated")),
    # truncated: cap reached without a valid final-answer line
    ("Let us consider each option in turn. Option A states that", True, (None, "truncated")),
    ("Step 1 ... the answer is probably B", True, (None, "truncated")),
    # cap reached but a valid line exists -> valid
    ("...\nFinal answer: A\nAdditional notes that were cut", True, ("A", "valid")),
])
def test_extract(text, cap, expected):
    assert extract(text, cap) == expected


def test_score_correct_and_incorrect():
    assert score("Final answer: B", False, "B") == {"extracted": "B", "status": "valid", "correct": 1}
    assert score("Final answer: A", False, "B") == {"extracted": "A", "status": "valid", "correct": 0}


@pytest.mark.parametrize("text,cap,status", [("no line", False, "missing"),
                                             ("Final answer: A\nFinal answer: B", False, "ambiguous"),
                                             ("cut off", True, "truncated")])
def test_failures_count_as_incorrect(text, cap, status):
    s = score(text, cap, "A")
    assert s["status"] == status and s["correct"] == 0 and s["extracted"] is None


def test_none_input_is_missing():
    assert extract(None, False) == (None, "missing")
