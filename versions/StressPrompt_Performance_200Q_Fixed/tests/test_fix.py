"""Validation checks for the invalid-response repair (analysis venv).

  PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider tests/ -v
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fconfig as F  # noqa: E402
from parse_answer import parse  # noqa: E402  (pilot parser)


@pytest.fixture(scope="module")
def d():
    orig = pd.read_csv(F.ORIG_COMBINED, keep_default_na=False)
    bad = pd.read_csv(F.AUDIT_CSV, keep_default_na=False)
    info = json.loads(F.AFFECTED_JSON.read_text())
    new = pd.DataFrame([json.loads(line) for p in sorted(F.RERUN.glob("*.jsonl")) for line in p.read_text().splitlines()])
    pc = pd.read_csv(F.PREFIX_REPORT, keep_default_na=False)
    return orig, bad, info, new, pc


def test_01_audit_covers_every_invalid_response(d):
    orig, bad, info, new, pc = d
    inv = orig[orig.parse_status != "valid"]
    assert len(bad) == len(inv) == 230 and set(bad.job_id) == set(inv.job_id)
    assert set(bad.failure_cause) == {"truncated_no_letter"}
    assert (bad.n_gen_tokens == 8).all() and (bad.finished.astype(str) == "False").all()


def test_02_all_271_conditions_rerun_for_every_affected_question(d):
    orig, bad, info, new, pc = d
    aff = info["affected_questions_manifest_order"]
    assert sorted(aff) == sorted(bad.qid.unique()) and len(aff) == 3
    assert len(new) == 271 * 3 and not new.job_id.duplicated().any()
    assert set(new.job_id) == set(orig[orig.qid.isin(aff)].job_id)


def test_03_inputs_identical_to_original(d):
    orig, bad, info, new, pc = d
    o = orig.set_index("job_id").loc[new.job_id]
    assert (o.rendered_sha256.values == new.rendered_sha256.values).all()


def test_04_decoding_settings_and_parser(d):
    orig, bad, info, new, pc = d
    assert (new.max_new_tokens == 64).all() and (new.gen_batch_size == 8).all()
    rp = new.raw_output.map(parse)
    assert (rp.map(lambda t: t[1]) == new.parse_status).all()
    assert (rp.map(lambda t: t[0] or "") == new.pred_letter.fillna("")).all()
    smoke = json.loads(F.SMOKE_JSON.read_text())
    assert smoke["gate_passed"] and smoke["peak_gpu_memory_reserved_gb"] <= 10.5


def test_05_prefix_consistency_with_original_outputs(d):
    """Protocol: new 64-token outputs must extend the original outputs. FAILS -> experiment stopped before merging."""
    orig, bad, info, new, pc = d
    viol = pc[pc.prefix_ok.astype(str) != "True"]
    assert len(viol) == 0, f"{len(viol)} prefix violations: {list(viol.job_id)}"


@pytest.mark.parametrize("lst,cwd", [
    ("Performance_200Q.sha256", "versions/StressPrompt_Performance_200Q"),
    ("Performance_pilot.sha256", "versions/StressPrompt_Performance_Pilot"),
    ("Answering_test.sha256", "versions/StressPrompt_Answering_Representation_Test"),
    ("PCA_benchmark.sha256", "."),
    ("MMD_PCA_pilot.sha256", "versions/MMD_PCA_pilot"),
    ("V3_labeling_inputs.sha256", "versions/V3_prompt_dataset/labeling"),
    ("V1_asim_code.sha256", "."),
])
def test_06_existing_files_unchanged(lst, cwd):
    r = subprocess.run(["sha256sum", "-c", "--quiet", str(F.CHECKSUMS / lst)], cwd=F.ROOT / cwd,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_07_nothing_merged_after_stop():
    assert not F.CORRECTED.exists()
    assert not any(F.ANALYSIS.iterdir()) and not any(F.FIG.iterdir())
