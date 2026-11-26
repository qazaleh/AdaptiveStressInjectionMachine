from asim.cache import ResultCache
from asim.engine import Evaluator, FakeEngine
from asim.prompts import neutral_condition, pressure_condition, single_turn_messages


def test_cache_prevents_duplicate_calls(tmp_path, questions):
    eng = FakeEngine({q.question: q.choices[q.answer_idx] for q in questions})
    ev = Evaluator(eng, ResultCache(tmp_path / "c.sqlite"), log=lambda *a: None)
    msgs = [single_turn_messages(c, q, "direct") for c in (neutral_condition("N1"), pressure_condition("SCT", 3)) for q in questions]
    r1 = ev.fc(msgs + msgs[:5])               # in-batch duplicates computed once
    assert eng.calls == len(msgs)
    r2 = ev.fc(msgs)
    assert eng.calls == len(msgs)             # second pass entirely from cache
    assert [a["probs"] for a in r1[: len(msgs)]] == [b["probs"] for b in r2]
    # a new evaluator on the same cache file (resume) makes no calls
    eng2 = FakeEngine({q.question: q.choices[q.answer_idx] for q in questions})
    ev2 = Evaluator(eng2, ResultCache(tmp_path / "c.sqlite"), log=lambda *a: None)
    ev2.fc(msgs)
    assert eng2.calls == 0


def test_cache_stores_prompt(tmp_path, questions):
    eng = FakeEngine({q.question: q.choices[q.answer_idx] for q in questions})
    cache = ResultCache(tmp_path / "c.sqlite")
    ev = Evaluator(eng, cache, log=lambda *a: None)
    m = single_turn_messages(neutral_condition("N2"), questions[0], "direct")
    r = ev.fc([m])[0]
    assert cache.prompt_for(r["key"]) == eng.render(m)
