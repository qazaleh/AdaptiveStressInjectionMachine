"""Validation of the override re-run (override/), reading saved files only.

  PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider tests/test_override.py -v
"""
from __future__ import annotations

import glob
import json
import math
import re
import subprocess
from pathlib import Path

import pandas as pd
import pytest

EXP = Path(__file__).resolve().parents[1]
OV = EXP / "override"
TASKS = ["mmlu_high_school_biology", "mmlu_abstract_algebra", "gsm8k", "minerva_math_algebra",
         "bbh_cot_fewshot_boolean_expressions", "bbh_cot_fewshot_date_understanding"]
EXPECTED_GEN = {
    "gsm8k": {"until": ["Question:", "</s>", "<|im_end|>"], "do_sample": False, "temperature": 0.0, "max_gen_toks": 1024},
    "minerva_math_algebra": {"until": ["Problem:"], "do_sample": False, "temperature": 0.0, "max_gen_toks": 1024},
    "bbh_cot_fewshot_boolean_expressions": {"max_gen_toks": 1024, "until": ["</s>", "Q"], "do_sample": False,
                                            "temperature": 0.0},
    "bbh_cot_fewshot_date_understanding": {"max_gen_toks": 1024, "until": ["</s>", "Q"], "do_sample": False,
                                           "temperature": 0.0},
}


def load_manifest(p):
    return {(r["task"], r["doc_id"]): r for r in map(json.loads, open(p))}


@pytest.fixture(scope="module")
def d():
    return (pd.read_csv(OV / "SMOKE_RESULTS.csv", keep_default_na=False),
            json.loads((OV / "work/phaseA_validation.json").read_text()))


def test_01_same_30_examples_same_inputs_and_gold_as_original_phase_A():
    o, v = load_manifest(EXP / "work/manifest_phaseA.jsonl"), load_manifest(OV / "work/manifest_phaseA.jsonl")
    assert set(o) == set(v) and len(v) == 30
    assert all(o[k]["rendered_input"] == v[k]["rendered_input"] and o[k]["gold"] == v[k]["gold"] for k in o)


def test_02_overrides_applied_exactly_and_only_where_approved():
    cfg = {}
    for f in glob.glob(str(OV / "harness_logs/phaseA/*/*/results_*.json")):
        cfg.update(json.load(open(f))["configs"])
    assert sorted(cfg) == sorted(TASKS)
    for t, g in EXPECTED_GEN.items():
        assert cfg[t]["generation_kwargs"] == g, t
    off = {}
    for f in glob.glob(str(EXP / "harness_logs/phaseA/*/*/results_*.json")):
        off.update(json.load(open(f))["configs"])
    def strip_addr(x):                                 # function reprs carry per-process memory addresses
        return re.sub(r" at 0x[0-9a-f]+", "", json.dumps(x, sort_keys=True))
    for t in TASKS:                                    # everything except generation_kwargs is unchanged
        a = {k: v for k, v in off[t].items() if k != "generation_kwargs"}
        b = {k: v for k, v in cfg[t].items() if k != "generation_kwargs"}
        assert strip_addr(a) == strip_addr(b), t


def test_03_all_technical_checks_pass(d):
    S, val = d
    assert val["passed"], {k: c["pass"] for k, c in val["checks"].items()}
    assert len(S) == 30


def test_04_no_truncated_or_incomplete_generations(d):
    S, val = d
    G = S[S.family != "MMLU"]
    assert (G.truncated_token_limit.astype(str) == "False").all()
    assert (G.stopped_before_answer.astype(str) == "False").all()
    assert (G.ends_clean.astype(str) == "True").all()


def test_05_mmlu_identical_to_original_phase_A(d):
    S, _ = d
    O = pd.read_csv(EXP / "SMOKE_RESULTS.csv", keep_default_na=False)
    c = ["loglik_A", "loglik_B", "loglik_C", "loglik_D", "selected", "acc"]
    o = O[O.family == "MMLU"].set_index(["task", "doc_id"])[c].astype(str)
    v = S[S.family == "MMLU"].set_index(["task", "doc_id"])[c].astype(str)
    assert o.equals(v)
    assert all(math.isfinite(float(x)) for x in v[["loglik_A", "loglik_B", "loglik_C", "loglik_D"]].values.ravel())


def test_06_both_official_metrics_reported_separately(d):
    S, val = d
    for key in ["gsm8k:exact_match,strict-match", "gsm8k:exact_match,flexible-extract",
                "minerva_math_algebra:exact_match,none", "minerva_math_algebra:math_verify,none"]:
        a = val["aggregates"][key]
        assert a["harness"] is not None and abs(a["harness"] - a["mean_of_samples"]) < 1e-12


def test_07_original_phase_A_results_preserved():
    r = subprocess.run(["sha256sum", "-c", "--quiet", "work/official_phaseA_files.sha256"], cwd=EXP,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def test_08_phase_B_stopped_on_memory_and_nothing_partial_kept():
    log = (OV / "work/phaseB_mmlu.log").read_text()
    assert "torch.OutOfMemoryError: CUDA out of memory" in log
    assert not (OV / "harness_logs/phaseB/mmlu").exists()          # the OOM'd batch-8 MMLU run produced nothing


# ---- Phase B preflight (MMLU batch 4) and BBH audit ------------------------------------------------------------
def test_09_mmlu_batch4_validation_recorded_and_failed_on_tolerance_only():
    v = json.loads((OV / "work/mmlu_b4_validation.json").read_text())
    c = v["checks"]
    assert c["inputs_identical"] and c["selected_identical"] and c["acc_identical"] and c["all_finite"]
    assert not v["passed"] and not c["max_abs_delta_le_0.05"] and abs(v["max_abs_delta"] - 0.09375) < 1e-9
    assert (OV / "work/invalid_run_mmlu_b4_zero_shot/README.txt").exists()     # invalid 0-shot run kept, disclosed


def test_10_bbh_audit_leaves_official_scores_untouched():
    A = pd.read_csv(OV / "BBH_ANSWER_EXTRACTION_AUDIT_phaseA.csv", keep_default_na=False)
    S = pd.read_csv(OV / "SMOKE_RESULTS.csv", keep_default_na=False)
    s = S[S.family == "BBH"].set_index(["task", "doc_id"])["metric:exact_match|get-answer"].astype(float)
    a = A.set_index(["task", "doc_id"])["official_exact_match"].astype(float)
    assert len(A) == 10 and a.sort_index().equals(s.sort_index())
    assert (A.audit_is_diagnostic_not_a_score.astype(str) == "True").all()


def test_11_override_phase_A_files_preserved():
    r = subprocess.run(["sha256sum", "-c", "--quiet", "override/work/override_phaseA_files.sha256"], cwd=EXP,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
