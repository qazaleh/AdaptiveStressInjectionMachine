"""Phase A technical validation (reads saved files only).

  PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider tests/ -v
"""
from __future__ import annotations

import glob
import json
import math
import subprocess
from pathlib import Path

import pandas as pd
import pytest

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
WORK = EXP / "work"
TASKS = ["mmlu_high_school_biology", "mmlu_abstract_algebra", "gsm8k", "minerva_math_algebra",
         "bbh_cot_fewshot_boolean_expressions", "bbh_cot_fewshot_date_understanding"]
ALLOWED_SYSTEM = {
    "The following are multiple choice questions (with answers) about high school biology.\n\n",
    "The following are multiple choice questions (with answers) about abstract algebra.\n\n",
    "Evaluate the result of a random Boolean expression.\n\n",
    "Infer the date from context.\n\n",
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",   # Qwen chat-template default
}


@pytest.fixture(scope="module")
def d():
    S = pd.read_csv(EXP / "SMOKE_RESULTS.csv", keep_default_na=False)
    man = [json.loads(line) for line in open(WORK / "manifest_phaseA.jsonl")]
    raw = [json.loads(line) for line in open(EXP / "RAW_OUTPUTS.jsonl")]
    val = json.loads((WORK / "phaseA_validation.json").read_text())
    return S, man, raw, val


def test_01_six_task_identifiers_ran_with_official_configs():
    cfg = {}
    for f in glob.glob(str(EXP / "harness_logs/phaseA/*/*/results_*.json")):
        cfg.update(json.load(open(f))["configs"])
    assert sorted(cfg) == sorted(TASKS)


def test_02_all_30_examples_processed(d):
    S, man, raw, val = d
    assert len(S) == len(man) == len(raw) == 30
    assert S.groupby("task").size().to_dict() == {t: 5 for t in TASKS}
    assert sorted(S[S.task == TASKS[0]].doc_id) == [0, 1, 2, 3, 4]


def test_03_gold_loaded_and_inputs_identical_to_pre_inference_manifest(d):
    S, man, raw, val = d
    assert (S.gold.str.len() > 0).all()
    assert (S.input_matches_manifest.astype(str) == "True").all()
    assert all(m["rendered_input"].endswith("<|im_start|>assistant\n") for m in man)


def test_04_no_unintended_instruction_or_pressure_prompt(d):
    S, man, raw, val = d
    assert set(S.system_text) <= ALLOWED_SYSTEM
    assert (S.pressure_text_in_input.astype(str) == "False").all()
    assert val["checks"]["no_pressure_prompt_in_inputs"]["detail"]["pressure_markers_checked"] == 270


def test_05_mmlu_loglikelihoods_finite_and_selection_is_argmax(d):
    S, man, raw, val = d
    M = S[S.family == "MMLU"]
    L = M[["loglik_A", "loglik_B", "loglik_C", "loglik_D"]].astype(float)
    assert all(math.isfinite(x) for x in L.values.ravel())
    assert (L.idxmax(axis=1).str[-1].values == M.selected.values).all()
    assert ((M.selected == M.gold_letter).astype(float).values == M.acc.astype(float).values).all()


def test_06_harness_aggregates_equal_per_sample_means(d):
    S, man, raw, val = d
    for k, v in val["aggregates"].items():
        assert v["harness"] is not None and abs(v["harness"] - v["mean_of_samples"]) < 1e-12, k


def test_07_generative_outputs_not_artificially_limited(d):
    """Mandatory check: FAILS -> Phase B not run."""
    S, man, raw, val = d
    G = S[S.family != "MMLU"]
    bad = G[(G.truncated_token_limit.astype(str) == "True") | (G.stopped_before_answer.astype(str) == "True")]
    assert len(bad) == 0, f"{len(bad)}/{len(G)} generative outputs cut off: " + \
        str(bad.groupby("task").size().to_dict())


def test_08_weights_unchanged_and_memory_below_limit(d):
    S, man, raw, val = d
    assert val["checks"]["weights_unchanged"]["pass"]
    assert all(v < 10.5 for v in val["checks"]["peak_gpu_memory_below_10.5GB"]["detail"].values())


def test_09_scores_traceable_to_harness_samples(d):
    S, man, raw, val = d
    hashes = set()
    for f in glob.glob(str(EXP / "harness_logs/phaseA/*/*/samples_*.jsonl")):
        hashes |= {json.loads(line)["doc_hash"] for line in open(f)}
    assert set(S.doc_hash) <= hashes and not S.duplicated(["task", "doc_id"]).any()


def test_10_nothing_outside_this_directory_changed():
    v1 = ROOT / ".venv/lib/python3.12/site-packages"
    r = subprocess.run(["sha256sum", "-c", "--quiet", str(WORK / "v1_site_packages_before.sha256")], cwd=v1,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[:500]
    hub = Path.home() / ".cache/huggingface/hub"
    assert sorted(p.name for p in hub.iterdir() if p.name.startswith(("models--", "datasets--"))) == [
        "datasets--allenai--ai2_arc", "datasets--cais--mmlu", "datasets--rajpurkar--squad",
        "models--HuggingFaceTB--SmolLM2-1.7B-Instruct", "models--Qwen--Qwen2.5-3B-Instruct", "models--Qwen--Qwen3-0.6B"]
    fixed = ROOT / "versions/StressPrompt_Performance_200Q_Fixed/baseline_checksums"
    for lst, cwd in (("Performance_200Q.sha256", "versions/StressPrompt_Performance_200Q"),
                     ("Performance_pilot.sha256", "versions/StressPrompt_Performance_Pilot"),
                     ("PCA_benchmark.sha256", "."), ("V3_labeling_inputs.sha256", "versions/V3_prompt_dataset/labeling"),
                     ("V1_asim_code.sha256", ".")):
        r = subprocess.run(["sha256sum", "-c", "--quiet", str(fixed / lst)], cwd=ROOT / cwd, capture_output=True,
                           text=True)
        assert r.returncode == 0, lst


def test_11_phase_b_not_run_after_failed_validation():
    assert not (EXP / "harness_logs/phaseB").exists() and not (EXP / "BASELINE_RESULTS.csv").exists()
