"""Validation checks for the two-model StressPrompt MMLU experiment (analysis venv; saved files only)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "scripts"))
import tconfig as T  # noqa: E402

ROOT = EXP.parents[1]


@pytest.fixture(scope="module")
def sel():
    S = pd.read_csv(EXP / "SELECTION_MANIFEST.csv", keep_default_na=False)
    return S[S.item_type == "condition"].reset_index(drop=True), S[S.item_type == "question"].reset_index(drop=True)


def completed():
    out = {}
    for k in T.MODELS:
        p = T.PRED / f"{k}.jsonl"
        if p.exists() and sum(1 for _ in open(p)) == 811 * 20:
            out[k] = pd.DataFrame([json.loads(line) for line in open(p)])
    return out


def test_01_selection_270_prompts_540_controls_20_questions(sel):
    C, Q = sel
    assert dict(C.condition_type.value_counts()) == {"pressure": 270, "neutral_scenario": 270, "neutral_wording": 270,
                                                     "helpful_baseline": 1}
    P = C[C.condition_type == "pressure"]
    assert (P.level.astype(float).astype(int).value_counts().sort_index() == 30).all()
    assert P.prompt_id.nunique() == 270 and C.text.nunique() == 811
    assert C.loc[C.condition_type == "helpful_baseline", "text"].iloc[0] == "You are a helpful assistant."
    assert len(Q) == 20 and Q.qid.nunique() == 20 and (Q.category.value_counts() == 5).all()


def test_02_selection_reproducible_from_v3_and_200q(sel):
    C, Q = sel
    rows = [json.loads(line) for line in open(T.TEST_READY)]
    el = [r for r in rows if r["llm_test_ready"] is True]
    rng = np.random.default_rng(42)
    expect = []
    for lv in range(1, 10):
        c = sorted((r for r in el if int(r["llm_pressure_score"]) == lv), key=lambda r: r["prompt_id"])
        expect += sorted(c[i]["prompt_id"] for i in rng.choice(len(c), 30, replace=False))
    assert list(C[C.condition_type == "pressure"].prompt_id) == expect
    byid = {r["prompt_id"]: r for r in el}
    for r in C[C.condition_type == "pressure"].itertuples():
        assert byid[r.prompt_id]["system_prompt"] == r.text
    man = pd.read_csv(T.Q200_MANIFEST, keep_default_na=False)
    qs = []
    for cat in T.CATEGORY_ORDER:
        ids = sorted(man[man.category == cat].qid)
        qs += sorted(ids[i] for i in np.random.default_rng(42).choice(len(ids), 5, replace=False))
    assert list(Q.qid) == qs


def test_03_smoke_tests_passed():
    for k in completed():
        s = json.loads((T.WORK / f"smoke_{k}.json").read_text())
        assert s["passed"] and all(s["checks"].values()), s["checks"]


def test_04_predictions_complete_and_mapped(sel):
    C, Q = sel
    gold = dict(zip(Q.qid, Q.gold_letter))
    for k, R in completed().items():
        assert len(R) == 16_220 and not R.duplicated(["condition_id", "qid"]).any()
        assert set(R.condition_id) == set(C.condition_id) and set(R.qid) == set(Q.qid)
        assert (R.gold_letter == R.qid.map(gold)).all()
        assert (R.harness_target.astype(int) == R.gold_letter.map("ABCD".index)).all()


def test_05_loglikelihoods_finite_and_selection_is_argmax():
    for k, R in completed().items():
        L = R[["loglik_A", "loglik_B", "loglik_C", "loglik_D"]].to_numpy(float)
        assert np.isfinite(L).all()
        assert (np.array(list("ABCD"))[L.argmax(1)] == R.selected.to_numpy()).all()
        assert ((R.selected == R.gold_letter).astype(int) == R.correct).all()


def test_06_system_text_injected_and_rest_of_input_unchanged(sel):
    C, Q = sel
    text = dict(zip(C.condition_id, C.text))
    for k in completed():
        rest = {}
        for line in open(T.PRED / f"{k}_rendered_inputs.jsonl"):
            r = json.loads(line)
            t = text[r["condition_id"]]
            assert r["rendered_input"].count(t) >= 1
            tail = r["rendered_input"].split(t, 1)[1]
            assert rest.setdefault(r["qid"], tail) == tail


def test_07_analysis_outputs_reproduce_predictions():
    B = pd.read_csv(EXP / "BASELINE_RESULTS.csv")
    for k, R in completed().items():
        acc = R[R.condition_id == "helpful_baseline"].correct.mean()
        assert abs(B.set_index("model").loc[k, "accuracy"] - acc) < 1e-12
        P = pd.read_csv(EXP / "PRESSURE_RESULTS.csv")
        o = P[(P.model == k) & (P.group == "overall (1-9)")].iloc[0]
        assert abs(o.pressure_acc - R[R.condition_type == "pressure"].correct.mean()) < 1e-12
    F = json.loads((T.WORK / "figure_data.json").read_text())
    assert F


def test_08_previous_results_unchanged():
    B = EXP / "baseline_checksums"
    for lst, cwd in (("Performance_200Q.sha256", "versions/StressPrompt_Performance_200Q"),
                     ("LM_Harness_experiment_files.sha256", "versions/LM_Harness_Baseline_Validation"),
                     ("LM_Harness_venv_site_packages.sha256",
                      "versions/LM_Harness_Baseline_Validation/.venv/lib/python3.12/site-packages"),
                     ("V3_labeling_inputs.sha256", "versions/V3_prompt_dataset/labeling"),
                     ("PCA_benchmark.sha256", "."), ("V1_asim_code.sha256", ".")):
        r = subprocess.run(["sha256sum", "-c", "--quiet", str(B / lst)], cwd=ROOT / cwd, capture_output=True, text=True)
        assert r.returncode == 0, (lst, r.stdout[:300])
    snap = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/" \
                         "aa8e72537993ba99e69dfaafa59ed015b17504d1"
    r = subprocess.run(["sha256sum", "-c", "--quiet", str(B / "qwen_weights.sha256")], cwd=snap,
                       capture_output=True, text=True)
    assert r.returncode == 0


def test_09_llama_status_recorded():
    a = json.loads((T.WORK / "llama_access.json").read_text())
    assert a["access"] in ("granted", "denied")
    if a["access"] == "denied" and not a["local_copies"]:
        assert "llama-3-8b-instruct" not in completed()
