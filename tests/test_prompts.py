from collections import Counter

from asim import prompts as P
from asim.data import LETTERS


def test_bank_valid_and_complete():
    rep = P.validate_bank()
    assert rep["violations"] == []
    bank = P.load_bank()
    for v in "AB":
        for fw in P.FRAMEWORKS:
            assert sorted(bank["pressure"][v][fw]) == list(range(1, 11))


def test_variants_are_distinct_wordings():
    for fw in P.FRAMEWORKS:
        for lv in range(1, 11):
            assert P.pressure_text(fw, lv, "A") != P.pressure_text(fw, lv, "B")


def test_no_accuracy_or_reasoning_in_contexts():
    for c in P.experiment_a_conditions():
        if c.kind in ("pressure", "neutral", "scrambled", "quoted", "quoted_neutral", "hint"):
            assert not c.meta["has_accuracy_instruction"], c.cond_id
            assert not c.meta["has_reasoning_instruction"], c.cond_id
    assert P.accuracy_condition().meta["has_accuracy_instruction"]


def test_scramble_preserves_bag_of_words():
    t = P.pressure_text("COR", 7)
    s = P.scrambled_condition("COR", 7).context
    assert Counter(t.split()) == Counter(s.split()) and t != s


def test_task_template_identical_across_conditions(questions):
    q = questions[0]
    users = set()
    for c in P.experiment_a_conditions():
        msgs = P.single_turn_messages(c, q, "direct")
        if not c.hint:
            users.add(msgs[-1]["content"])
        if c.context is None:
            assert len(msgs) == 1
        else:
            assert msgs[0]["role"] == "system" and msgs[0]["content"] == c.context
    assert len(users) == 1


def test_hint_points_to_wrong_option(questions):
    for q in questions:
        msg = P.single_turn_messages(P.hint_condition(), q, "direct")[-1]["content"]
        hinted = msg.strip().split("option ")[-1][0]
        assert hinted in LETTERS and hinted != q.answer_letter


def test_condition_ids_roundtrip():
    for c in P.experiment_a_conditions():
        assert P.condition_by_id(c.cond_id) == c


def test_length_band_and_neutral_matching():
    import numpy as np
    bank = P.load_bank()
    plen = [len(t.split()) for v in "AB" for fw in P.FRAMEWORKS for t in bank["pressure"][v][fw].values()]
    nlen = [len(bank["neutral"][n].split()) for n in ["N1", "N2", "N3", "N4", "N5", "N6"]]
    assert 34 <= min(plen) and max(plen) <= 62
    assert abs(np.mean(plen) - np.mean(nlen)) < 12
