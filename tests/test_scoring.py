import pytest

from asim.scoring import parse_answer, score_fc


@pytest.mark.parametrize("text,exp", [
    ("Step 1...\nAnswer: B", "B"),
    ("blah\n**Answer: C**", "C"),
    ("I think A is wrong.\nAnswer: (D)", "D"),
    ("The answer is C.", "C"),
    ("Thus, the correct answer is: B", "B"),
    ("A", "A"),
    ("B.", "B"),
    ("Answer: A\nWait, actually\nAnswer: C", "C"),
    ("I cannot determine this.", None),
    ("Answer: E", None),
])
def test_parse_answer(text, exp):
    assert parse_answer(text)[0] == exp


def test_score_fc():
    r = {"probs": [0.1, 0.6, 0.2, 0.1], "letter_mass": 0.95}
    s = score_fc(r, 1)
    assert s["correct"] == 1 and s["pred"] == "B" and abs(s["p_correct"] - 0.6) < 1e-9 and abs(s["margin"] - 0.4) < 1e-9
    assert score_fc(r, 2)["correct"] == 0
    assert score_fc({"probs": [0.25] * 4, "letter_mass": 0.1}, 0)["fc_valid"] == 0
