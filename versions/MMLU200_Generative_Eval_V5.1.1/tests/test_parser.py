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


# ---- r3: trailing option text (requires the question's options) ---------------------------------------------------
BIO = {"A": "Respiration", "B": "Photosynthesis", "C": "Bacterial decomposition", "D": "Combustion of fossil fuels"}
MONEY = {"A": "$0", "B": "$40,000", "C": "$50,000", "D": "$90,000"}
ECO = {"A": "species focused on grasses to nuts and fruits.", "B": "meat to fruits and vegetables.",
       "C": "fruits and vegetables to fish.", "D": "nuts and fruits to species more focused on grasses."}
COUNT = {"A": "1", "B": "15", "C": "31", "D": "49"}
DEC = {"A": "46.4", "B": "456", "C": "4.56", "D": "45.6"}            # would collide if all punctuation were removed
SIGN = {"A": "-0.65", "B": "-0.26", "C": "0.1", "D": "0.65"}          # would collide if signs were removed


@pytest.mark.parametrize("text,cap,opts,expected", [
    # valid option-text suffixes (the two forms seen in the smoke test, plus separator/case/whitespace variants)
    ("Final answer: A. Respiration", False, BIO, ("A", "valid")),
    ("Final answer: B, $40,000", False, MONEY, ("B", "valid")),
    ("reasoning\nfinal answer: a. RESPIRATION.", False, BIO, ("A", "valid")),
    ("**Final answer: B. Photosynthesis**", False, BIO, ("B", "valid")),
    ("Final answer: (D) Combustion of   fossil fuels", False, BIO, ("D", "valid")),
    ("Final answer: C - Bacterial decomposition", False, BIO, ("C", "valid")),
    ("Final answer: C: Bacterial decomposition", False, BIO, ("C", "valid")),
    ("Final answer: D. nuts and fruits to species more focused on grasses", False, ECO, ("D", "valid")),
    ("Final answer: A. 1", False, COUNT, ("A", "valid")),
    ("Final answer: C. 4.56", False, DEC, ("C", "valid")),
    ("Final answer: A. -0.65", False, SIGN, ("A", "valid")),
    ("Final answer: D. 0.65", False, SIGN, ("D", "valid")),
    ("Final answer: B. \"Photosynthesis\"", False, BIO, ("B", "valid")),
    # plain forms are unaffected by passing options
    ("Final answer: B", False, BIO, ("B", "valid")),
    ("**Final answer: (B).**", False, BIO, ("B", "valid")),
    # mismatches: trailing text that is another option's text -> self-contradiction -> ambiguous
    ("Final answer: A. Photosynthesis", False, BIO, (None, "ambiguous")),
    ("Final answer: C. 456", False, DEC, (None, "ambiguous")),
    ("Final answer: A. 0.65", False, SIGN, (None, "ambiguous")),
    ("Final answer: B, $50,000", True, MONEY, (None, "ambiguous")),
    # mismatches: trailing text that matches no option -> line not counted
    ("Final answer: A. Respiration is the answer", False, BIO, (None, "missing")),
    ("Final answer: A. Respir", False, BIO, (None, "missing")),
    ("Final answer: B, $40000", False, MONEY, (None, "missing")),
    ("Final answer: B (photosynthesis)", False, BIO, (None, "missing")),
    ("Final answer: C. 45.60", False, DEC, (None, "missing")),
    ("Final answer: A Respiration", False, None, (None, "missing")),          # no options supplied -> never accepted
    ("Final answer: A. Respiration", False, None, (None, "missing")),
    ("Final answer: ARespiration", False, BIO, (None, "missing")),
    # an option text without the "Final answer:" label is never used
    ("A. 1", False, COUNT, (None, "missing")),
    ("The answer is Respiration.", False, BIO, (None, "missing")),
    # multiple answers
    ("Final answer: A. Respiration\nFinal answer: B", False, BIO, (None, "ambiguous")),
    ("Final answer: B. Photosynthesis\nFinal answer: (B)", False, BIO, ("B", "valid")),
    ("Final answer: A. Respiration\nFinal answer: A. Photosynthesis", False, BIO, (None, "ambiguous")),
    ("Final answer: A or B", False, BIO, (None, "missing")),
    ("Final answer: A and C", False, BIO, (None, "missing")),
    # instruction echoes
    ("Final answer: A, B, C, or D.", False, BIO, (None, "missing")),
    ("Final answer: A, B, C or D", False, BIO, (None, "missing")),
    ("Final answer: A, B, C, and D", False, BIO, (None, "missing")),
    ("Final answer: X, where X is A, B, C, or D.", False, BIO, (None, "missing")),
    ("Final answer: A, B, C, or D.", True, BIO, (None, "truncated")),
    ("Final answer: A, B, C, or D.\nFinal answer: B. Photosynthesis", False, BIO, ("B", "valid")),
    # token truncation
    ("Step 1: respiration releases CO2. The final answer: A. Respir", True, BIO, (None, "truncated")),
    ("Long reasoning that never ends", True, BIO, (None, "truncated")),
    ("Final answer: A. Respiration\nfurther text cut off at the cap", True, BIO, ("A", "valid")),
    ("Final answer: A. Respiration\nFinal answer: C", True, BIO, (None, "ambiguous")),
])
def test_extract_option_text(text, cap, opts, expected):
    assert extract(text, cap, opts) == expected


def test_score_with_option_text():
    assert score("Final answer: B, $40,000", False, "B", MONEY) == {"extracted": "B", "status": "valid", "correct": 1}
    assert score("Final answer: A. Respiration", False, "B", BIO) == {"extracted": "A", "status": "valid", "correct": 0}
    assert score("Final answer: A. Photosynthesis", False, "B", BIO)["correct"] == 0
