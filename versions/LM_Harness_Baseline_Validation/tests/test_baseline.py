"""Phase B / 50-example baseline checks (override/), reading saved files only."""
from __future__ import annotations

import glob
import json
import subprocess
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parents[1]
OV = EXP / "override"
TASKS = ["mmlu_high_school_biology", "mmlu_abstract_algebra", "gsm8k", "minerva_math_algebra",
         "bbh_cot_fewshot_boolean_expressions", "bbh_cot_fewshot_date_understanding"]


def test_01_300_examples_first_50_per_task():
    R = pd.read_csv(OV / "work/baseline_rows.csv", keep_default_na=False)
    assert len(R) == 300 and not R.duplicated(["task", "doc_id"]).any()
    for t in TASKS:
        assert sorted(R[R.task == t].doc_id.astype(int)) == list(range(50))


def test_02_phaseB_technical_checks_and_limits():
    v = json.loads((OV / "work/phaseB_validation.json").read_text())
    for k in ["all_examples_processed", "ground_truth_loaded", "tokenizer_and_chat_template", "loglikelihoods_finite",
              "mmlu_selected_is_argmax", "official_scoring_used", "no_pressure_prompt_in_inputs", "weights_unchanged",
              "peak_gpu_memory_below_10.5GB", "scores_traceable"]:
        assert v["checks"][k]["pass"], k
    runs = [json.loads((OV / f"work/run_phaseB_{g}.json").read_text()) for g in ["mmlu_b4", "gen_math", "gen_bbh"]]
    assert sum(r["wall_seconds"] for r in runs) < 30 * 60
    assert [r["batch_size"] for r in runs] == [4, 8, 8]
    assert all("--num_fewshot" in r["argv"] for r in runs[:1])


def test_03_reuse_only_compatible_and_aggregates_match_harness():
    R = pd.read_csv(OV / "work/baseline_rows.csv", keep_default_na=False)
    assert (R[R.family == "MMLU"].source == "phaseB").all()
    re = R[R.source == "phaseA_reused"]
    assert len(re) == 20 and set(re.task) == set(TASKS[2:]) and set(re.doc_id.astype(int)) == set(range(5))
    mA = {(r["task"], r["doc_id"]): r for r in map(json.loads, open(OV / "work/manifest_phaseA.jsonl"))}
    mB = {(r["task"], r["doc_id"]): r for r in map(json.loads, open(OV / "work/manifest_phaseB.jsonl"))}
    for t, d in zip(re.task, re.doc_id.astype(int)):
        assert mA[(t, d)]["rendered_input"] == mB[(t, d)]["rendered_input"] and mA[(t, d)]["arguments"] == mB[(t, d)]["arguments"]
    S = pd.read_csv(OV / "BASELINE_RESULTS.csv")
    for c in [c for c in S.columns if c.endswith("_harness_phaseB_run")]:
        base = c[: -len("_harness_phaseB_run")]
        sub = S[[base, c]].dropna()
        assert (abs(sub[base] - sub[c]) < 1e-12).all(), c


def test_04_audit_and_manual_review_do_not_change_official_scores():
    R = pd.read_csv(OV / "work/baseline_rows.csv", keep_default_na=False)
    F = pd.read_csv(OV / "work/final_rows.csv", keep_default_na=False)
    m = R.merge(F, on=["task", "doc_id"])
    assert (m.correct.astype(int) == m.official_correct.astype(int)).all()
    A = pd.read_csv(OV / "BBH_ANSWER_EXTRACTION_AUDIT_phasecombined.csv", keep_default_na=False)
    a = A.set_index(["task", "doc_id"]).official_exact_match.astype(float).sort_index()
    r = R[R.family == "BBH"].set_index(["task", "doc_id"])["metric:exact_match|get-answer"].astype(float).sort_index()
    assert len(A) == 100 and a.equals(r)
    B = pd.read_csv(OV / "BASELINE_FAILURE_BREAKDOWN.csv", index_col=0)
    assert (B.n == 50).all()
    assert (B.correct_official == R.groupby("task").correct.sum().astype(int).loc[B.index]).all()


def test_05_previous_results_preserved():
    for lst in ["work/official_phaseA_files.sha256", "override/work/override_phaseA_files.sha256"]:
        r = subprocess.run(["sha256sum", "-c", "--quiet", lst], cwd=EXP, capture_output=True, text=True)
        assert r.returncode == 0, (lst, r.stdout[:300])
    for f in ["mmlu_b4_validation.json", "mmlu_b4_comparison.csv", "invalid_run_mmlu_b4_zero_shot/README.txt",
              "phaseB_mmlu.log", "mmlu_b4_user_acceptance.json"]:
        assert (OV / "work" / f).exists(), f
    assert (OV / "PHASE_B_PREFLIGHT_STOP.md").exists()
