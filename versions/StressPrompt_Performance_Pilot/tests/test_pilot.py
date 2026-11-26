"""Validation tests for the StressPrompt-style performance pilot.
Run (analysis venv):  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider tests/ -q
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import pconfig as C  # noqa: E402
from build_design import select_prompts, user_message  # noqa: E402
from parse_answer import parse  # noqa: E402
import analyze as A  # noqa: E402

V1_PY = C.ROOT / ".venv" / "bin" / "python"


@pytest.fixture(scope="module")
def design():
    return (pd.read_csv(C.PROMPTS_CSV, keep_default_na=False), pd.read_csv(C.CONDITIONS_CSV, keep_default_na=False),
            pd.read_csv(C.QUESTIONS_CSV, keep_default_na=False))


@pytest.fixture(scope="module")
def preds():
    return pd.read_csv(C.PILOT / "PREDICTIONS.csv", keep_default_na=False)


def _sha_check(listfile: Path, cwd: Path):
    r = subprocess.run(["sha256sum", "-c", "--quiet", str(listfile)], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


# 1 ---------------------------------------------------------------------------------------------------------
def test_01_protected_files_unchanged():
    _sha_check(C.CHECKSUMS / "PCA_benchmark.sha256", C.ROOT)
    _sha_check(C.CHECKSUMS / "MMD_PCA_pilot.sha256", C.ROOT / "versions" / "MMD_PCA_pilot")
    _sha_check(C.CHECKSUMS / "V3_labeling_inputs.sha256", C.V3_LAB)
    _sha_check(C.ROOT / "versions" / "V3_prompt_dataset" / "MANIFEST_V3.sha256", C.ROOT / "versions" / "V3_prompt_dataset")
    _sha_check(C.ROOT / "versions" / "V2" / "MANIFEST_V2.sha256", C.ROOT / "versions" / "V2")
    _sha_check(C.ROOT / "versions" / "V1" / "project_core.sha256", C.ROOT)


# 2 ---------------------------------------------------------------------------------------------------------
def test_02_prompt_selection_rules_and_reproducible(design):
    P, _, _ = design
    assert len(P) == 90 and (P.split == "test").all()
    assert P.llm_pressure_score.value_counts().sort_index().to_dict() == {L: 10 for L in range(1, 10)}
    assert (P.groupby("llm_pressure_score").scenario_id.nunique() == 10).all()   # distinct within level
    ready = {json.loads(line)["prompt_id"]: json.loads(line) for line in C.TEST_READY.read_text().splitlines()}
    for p in P.itertuples():
        r = ready[p.prompt_id]
        assert r["llm_test_ready"] is True and r["system_prompt"] == p.text      # not regenerated / relabelled
        assert int(r["llm_pressure_score"]) == p.llm_pressure_score
    again = select_prompts({})
    assert list(again.prompt_id) == list(P.prompt_id)


# 3 ---------------------------------------------------------------------------------------------------------
def test_03_both_matched_controls_per_prompt(design):
    P, D, _ = design
    ctrl = {json.loads(line)["control_id"]: json.loads(line) for line in C.CONTROLS.read_text().splitlines()}
    for p in P.itertuples():
        rows = D[D.prompt_id == p.prompt_id]
        assert sorted(rows.condition_type) == ["neutral_scenario", "neutral_wording", "pressure"]
        for r in rows[rows.condition_type != "pressure"].itertuples():
            c = ctrl[r.condition_id]
            assert c["system_prompt"] == r.text and c["prompt_id"] == p.prompt_id
            assert c["scenario_id"] == p.scenario_id and c["control_type"] == r.condition_type
    assert len(D) == 271 and (D.condition_type == "helpful_baseline").sum() == 1
    assert D.loc[D.condition_type == "helpful_baseline", "text"].item() == "you are a helpful assistant"


# 4 ---------------------------------------------------------------------------------------------------------
def test_04_questions_fixed_reproducible_and_saved_before_inference(design):
    _, _, Q = design
    assert len(Q) == 40 and Q.qid.is_unique
    assert Q.category.value_counts().to_dict() == {c: 10 for c in C.MMLU_CATEGORY_ORDER}
    code = ("import sys,json;sys.path.insert(0,'scripts');from build_design import select_questions;"
            "q=select_questions({});print(json.dumps(q[['qid','gold_letter','question']].values.tolist()))")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1"}
    out = subprocess.run([str(V1_PY), "-c", code], cwd=HERE, capture_output=True, text=True, env=env, check=True)
    assert json.loads(out.stdout.strip().splitlines()[-1]) == Q[["qid", "gold_letter", "question"]].values.tolist()
    first_pred = min(p.stat().st_mtime for p in [*C.PRED.glob("chunk_*.jsonl"), C.WORK / "smoke_predictions.jsonl"])
    assert C.QUESTIONS_CSV.stat().st_mtime < first_pred


# 5 ---------------------------------------------------------------------------------------------------------
def test_05_every_condition_got_the_same_40_questions(design, preds):
    _, D, Q = design
    assert len(preds) == 271 * 40 and preds.job_id.is_unique
    want = set(Q.qid)
    assert preds.groupby("condition_id").qid.apply(lambda s: set(s) == want and len(s) == 40).all()
    assert set(preds.condition_id) == set(D.condition_id)


# 6 ---------------------------------------------------------------------------------------------------------
def test_06_message_structure_exact(design, preds):
    """Re-render every input with Qwen's ChatML layout: system = condition text, user = question+choices+instruction."""
    _, D, Q = design
    sys_text = dict(zip(D.condition_id, D.text))
    umsg = {q["qid"]: user_message(q) for q in Q.to_dict("records")}
    for q in Q.to_dict("records"):
        assert hashlib.sha256(umsg[q["qid"]].encode()).hexdigest() == q["user_message_sha256"]
        assert umsg[q["qid"]].endswith("\n\nAnswer with only A, B, C, or D.")
    for r in preds.itertuples():
        txt = (f"<|im_start|>system\n{sys_text[r.condition_id]}<|im_end|>\n<|im_start|>user\n{umsg[r.qid]}"
               f"<|im_end|>\n<|im_start|>assistant\n")
        assert hashlib.sha256(txt.encode()).hexdigest() == r.rendered_sha256


# 7 ---------------------------------------------------------------------------------------------------------
def test_07_decoding_settings_identical(preds):
    assert preds.n_gen_tokens.max() <= C.MAX_NEW_TOKENS
    cfg = json.loads((C.PILOT / "CONFIG.json").read_text())
    assert cfg["decoding"]["max_new_tokens"] == 8 and cfg["decoding"]["do_sample"] is False
    assert cfg["decoding"]["same_for_every_condition"] is True


# 8 ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text,letter,status", [
    ("B", "B", "valid"), ("B.", "B", "valid"), (" (C)", "C", "valid"), ("**D**", "D", "valid"),
    ("D. 45.6", "D", "valid"), ("Answer: A", "A", "valid"), ("The answer is C.", "C", "valid"),
    ("A) Respiration", "A", "valid"), ("", None, "empty"), ("   ", None, "empty"), ("b", None, "no_letter"),
    ("Photosynthesis", None, "no_letter"), ("Both", None, "no_letter"), ("B or C", None, "ambiguous"),
    ("B, C", None, "ambiguous"), ("A/B", None, "ambiguous"), ("B or B", "B", "valid"),
    ("Absolutely", None, "no_letter"), ("Correct answer: D", "D", "valid")])
def test_08_parser(text, letter, status):
    assert parse(text) == (letter, status)


# 9 ---------------------------------------------------------------------------------------------------------
def test_09_scoring_and_invalid_counted_incorrect(preds):
    assert ((preds.pred_letter == preds.gold_letter).astype(int) == preds.correct).all()
    assert (preds.loc[preds.parse_status != "valid", "correct"] == 0).all()
    re = preds.raw_output.map(lambda t: parse(t))
    assert (re.map(lambda x: x[1]) == preds.parse_status).all()


# 10 --------------------------------------------------------------------------------------------------------
def test_10_level_accuracy_recomputed_from_predictions(preds):
    T = pd.read_csv(C.PILOT / "ACCURACY_BY_LEVEL.csv")
    pr = preds[preds.condition_type == "pressure"]
    ctl = preds[preds.condition_type.isin(["neutral_scenario", "neutral_wording"])]
    for row in T.itertuples():
        assert np.isclose(pr[pr.level == row.level].correct.mean(), row.pressure_acc)
        assert np.isclose(ctl[ctl.level == row.level].correct.mean(), row.neutral_acc)
        assert np.isclose(row.pressure_acc - row.neutral_acc, row.diff)
        assert np.isclose(row.eq1_sum_score / 40, row.pressure_acc)               # Eq. 1 relation
        assert row.pressure_ci_lo <= row.pressure_acc <= row.pressure_ci_hi
        assert row.diff_bonf_ci_lo <= row.diff_ci_lo and row.diff_ci_hi <= row.diff_bonf_ci_hi
    S = json.loads((C.PILOT / "SUMMARY_STATS.json").read_text())
    h = preds[preds.condition_type == "helpful_baseline"]
    assert len(h) == 40 and np.isclose(h.correct.mean(), S["helpful_baseline"]["acc"])


# 11 --------------------------------------------------------------------------------------------------------
def test_11_bootstrap_weights_and_mean():
    X = np.random.default_rng(0).integers(0, 2, (6, 5)).astype(float)
    Wp, Wq = np.ones((3, 6)), np.ones((3, 5))
    assert np.allclose(A.wmean(X, np.arange(6), Wp, Wq), X.mean())
    Wp2 = np.zeros((1, 6)); Wp2[0, 0] = 2
    assert np.allclose(A.wmean(X, np.arange(6), Wp2, np.ones((1, 5))), X[0].mean())
    assert np.isnan(A.wmean(X, np.array([1, 2]), Wp2, np.ones((1, 5))))[0]   # level not drawn -> NaN


def test_12_bootstrap_resamples_scenarios_jointly(design):
    P, _, _ = design
    Wp, Wq, n = A.boot_weights(P.rename(columns={"llm_pressure_score": "level"}), 40)
    assert n == P.scenario_id.nunique() and Wp.shape == (C.N_BOOT, 90) and Wq.shape == (C.N_BOOT, 40)
    assert np.allclose(Wq.sum(1), 40)
    for s, g in P.groupby("scenario_id"):                      # prompts of one scenario share a weight
        if len(g) > 1:
            assert (Wp[:, g.index[0]] == Wp[:, g.index[1]]).all()


def test_13_permutation_test_sanity(design):
    P, _, _ = design
    P = P.rename(columns={"llm_pressure_score": "level"})
    _, p = A.perm_test(P, np.ones(90), A.between_level_sd)
    assert p == 1.0
    x = P.level.to_numpy().astype(float)                      # perfectly level-driven values
    _, p2 = A.perm_test(P, x, A.between_level_sd)
    assert p2 < 0.001


def test_14_outputs_exist():
    for f in ["RESULTS.txt", "REPORT.md", "CONFIG.json", "PREDICTIONS.csv", "ACCURACY_BY_LEVEL.csv",
              "FRAMEWORK_RESULTS.csv", "QUESTION_RESULTS.csv", "SUMMARY_STATS.json",
              "FIGURES/fig1_accuracy_vs_pressure_level.png", "FIGURES/fig2_accuracy_change_vs_neutral.png"]:
        assert (C.PILOT / f).exists(), f
