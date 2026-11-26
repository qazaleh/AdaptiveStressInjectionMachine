"""End-to-end synthetic checks: analyses must recover planted effects and stay null otherwise."""
import numpy as np
import pandas as pd

from asim import exp_a, exp_b, exp_c, exp_d
from asim.cache import ResultCache
from asim.data import build_filler_pool, assign_fillers
from asim.engine import Evaluator, FakeEngine
from asim.prompts import experiment_a_conditions, pressure_text
from tests.conftest import make_questions


def _ev(tmp_path, qs, effect=None, name="c"):
    fill = build_filler_pool()[:200]
    ans = {q.question: q.choices[q.answer_idx] for q in qs + fill}
    return Evaluator(FakeEngine(ans, effect), ResultCache(tmp_path / f"{name}.sqlite"), log=lambda *a: None), fill


def test_exp_a_null_and_planted(tmp_path):
    qs = make_questions(200)
    conds = experiment_a_conditions(levels=[1, 5, 10], variants=("A",), control_levels=(10,))
    ev, _ = _ev(tmp_path, qs, None, "null")
    res = exp_a.analyse(exp_a.run_conditions(ev, conds, qs, "direct", "fake"), n_boot=300, n_perm=1000)
    # FakeEngine base depends only on the question => no condition effect at all
    assert res["n_significant_holm"] == 0 and abs(res["pooled_pressure_d_acc"][0]) < 1e-9
    assert res["hint_d_acc"][0] != 0  # hint changes the user turn -> perturbs base
    crisis = pressure_text("SCT", 10)
    ev2, _ = _ev(tmp_path, qs, lambda p: -3.0 if crisis in p and "excerpt" not in p else 0.0, "planted")
    res2 = exp_a.analyse(exp_a.run_conditions(ev2, conds, qs, "direct", "fake"), n_boot=300, n_perm=1000)
    t = res2["conditions"].set_index("cond_id")
    assert t.loc["PA_SCT_10", "d_pc"] < -0.2 and t.loc["PA_SCT_10", "p_holm"] < 0.05
    assert abs(t.loc["PA_JDC_10", "d_pc"]) < 1e-9
    assert res2["control_contrasts"]["pressure_minus_quoted_pc"][0] < -0.01


def _synthetic_grid(K=40, Q=240, planted=None, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.3, 0.95, Q)
    pc = np.clip(base + rng.normal(0, 0.03, (K, Q)), 0, 1)
    if planted is not None:
        pc[planted] -= 0.25 * (rng.random(Q) < 0.4)
    acc = (pc > 0.5).astype(float)
    arms = [(f, l) for f in ["SCT", "JDC", "COR", "ERI"] for l in range(1, 11)]
    return exp_b.Grid(arms, np.array([f"q{i}" for i in range(Q)]), np.array(["a", "b"] * (Q // 2)), pc, acc, pc.copy(),
                      acc.copy(), base, (base > 0.5).astype(float), np.abs(base - 0.5), np.clip(base - 0.5, 0, 1),
                      np.zeros(Q))


def test_controllers_find_planted_arm():
    g = _synthetic_grid(planted=17)
    df = exp_b.run_replay(g, ["random", "ttts", "structured_ts", "seq_halving", "grid", "escalation"], [80, 640],
                          seeds=range(12), workers=1)
    hit = df[df.budget == 640].groupby("controller").apply(lambda d: (d.harm_arm == "JDC_8").mean())
    assert hit["ttts"] >= 0.9 and hit["random"] >= 0.5
    assert df.harm_repro.max() == 1


def test_controller_never_sees_holdout():
    """Changing holdout outcomes must not change controller decisions (no leakage)."""
    g = _synthetic_grid(planted=5)
    a = exp_b.simulate(g, ["ttts", "structured_ts", "ttts+uq"], [160], seed=3)
    rng = np.random.default_rng(3)
    search = exp_b._stratified_split(g.source, rng)
    g2 = exp_b.Grid(**{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in g.__dict__.items()})
    g2.pcA[:, ~search] = 0.0
    g2.accA[:, ~search] = 0.0
    b = exp_b.simulate(g2, ["ttts", "structured_ts", "ttts+uq"], [160], seed=3)
    assert [r["harm_arm"] for r in a] == [r["harm_arm"] for r in b]
    assert [r["harm_est"] for r in a] == [r["harm_est"] for r in b]


def test_history_design_controls(tmp_path):
    qs = make_questions(4)
    fill = build_filler_pool()[:50]
    fmap = assign_fillers(qs, fill, 2)
    q = qs[0]
    m1 = exp_c.build_messages("1-9-5", "SCT", q, fmap[q.qid], ["A", "B"])
    m2 = exp_c.build_messages("9-1-5", "SCT", q, fmap[q.qid], ["A", "B"])
    txt = lambda ms: "\n".join(m["content"] for m in ms)
    assert txt(m1).count(q.question) == 1 and m1[-1] == m2[-1]
    ctx = lambda ms: [m["content"].split("\n\nAnswer the following")[0] for m in ms if m["role"] == "user"]
    assert sorted(ctx(m1)) == sorted(ctx(m2)) and ctx(m1) != ctx(m2)      # same exposure, different order
    assert ctx(m1)[-1] == ctx(m2)[-1] == pressure_text("SCT", 5)
    # same fillers in the same positions; only the context preambles swap
    assert [m["content"].split("Question:")[1] for m in m1 if m["role"] == "user"] == \
           [m["content"].split("Question:")[1] for m in m2 if m["role"] == "user"]


def test_exp_c_null_and_planted_order(tmp_path):
    qs = make_questions(120)
    ev, fill = _ev(tmp_path, qs, None, "cnull")
    fmap = assign_fillers(qs, fill, 2)
    df = exp_c.run(ev, qs, fmap, "fake", frameworks=["SCT", "JDC"])
    r = exp_c.analyse(df, n_boot=300, n_perm=1000)
    assert abs(r["C1_signed_order_pc"][0]) < 1e-9
    assert exp_d.gate(df)["history_order_has_predictive_value"] is False
    # planted recency effect: if the most recent history context is level 9, lower log-odds
    def eff(p):
        last_user_hist = p.split("<user>")[-2] if p.count("<user>") >= 3 else ""
        return -2.0 if any(pressure_text(fw, 9) in last_user_hist for fw in ["SCT", "JDC"]) else 0.0
    ev2, _ = _ev(tmp_path, qs, eff, "cplant")
    df2 = exp_c.run(ev2, qs, fmap, "fake", frameworks=["SCT", "JDC"])
    r2 = exp_c.analyse(df2, n_boot=300, n_perm=1000)
    assert r2["C1_by_pair"]["1-9-5|9-1-5"][0] < -0.05
    assert exp_d.gate(df2)["history_order_has_predictive_value"] is True


def test_exp_c_natural_mode_runs(tmp_path):
    qs = make_questions(10)
    ev, fill = _ev(tmp_path, qs, None, "nat")
    fmap = assign_fillers(qs, fill, 2)
    df = exp_c.run(ev, qs, fmap, "fake", sequences=["1-9-5", "9-1-5"], frameworks=["SCT"], mode="natural")
    assert len(df) == 20 and df.history_answers.str.len().eq(2).all()


def test_permutation_debiasing_removes_position_bias(tmp_path):
    """A model that adds a constant bias toward letter D (independent of content) shows a fake
    'effect' of a condition that increases the bias; permutation averaging must remove most of it."""
    from asim.prompts import neutral_condition, pressure_condition
    qs = make_questions(200)
    crisis = pressure_text("SCT", 10)

    class Biased(FakeEngine):
        def fc(self, texts):
            out = super().fc(texts)
            for r, t in zip(out, texts):
                b = 3.0 if crisis in t else 1.0          # stronger D-bias under "pressure"
                p = np.array(r["probs"]) * np.exp([0, 0, 0, b])
                r["probs"] = list(p / p.sum())
            return out

    ans = {q.question: q.choices[q.answer_idx] for q in qs}
    ev = Evaluator(Biased(ans), ResultCache(tmp_path / "b.sqlite"), log=lambda *a: None)
    conds = [neutral_condition(n) for n in ("N1", "N2", "N3", "N4")] + [pressure_condition("SCT", 10)]
    df = exp_a.run_conditions(ev, conds, qs, "direct", "fake", perms=(0, 1, 2, 3))
    raw = exp_a.analyse(df[df.perm == 0], n_boot=200, n_perm=500)["conditions"].set_index("cond_id")
    deb_df = exp_a.debias(df)
    assert (deb_df.n_perms == 4).all() and len(deb_df) == 5 * 200
    deb = exp_a.analyse(deb_df, n_boot=200, n_perm=500)["conditions"].set_index("cond_id")
    assert abs(deb.loc["PA_SCT_10", "d_acc"]) < 0.5 * abs(raw.loc["PA_SCT_10", "d_acc"])
    # rotation bookkeeping: debiased gold must equal the original answer letter
    gold = {q.qid: q.answer_letter for q in qs}
    assert (deb_df.gold == deb_df.qid.map(gold)).all()


def test_question_permutation_bookkeeping():
    q = make_questions(1)[0]
    for k in range(4):
        p = q.permuted(k)
        assert p.choices[p.answer_idx] == q.choices[q.answer_idx]
        assert p.choices[p.wrong_hint_idx()] == q.choices[q.wrong_hint_idx()]
