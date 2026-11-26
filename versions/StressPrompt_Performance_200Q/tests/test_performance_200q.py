"""Mandatory validation checks (protocol section 9) for the 200-question performance experiment.

Run with the analysis venv:  PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider tests/ -v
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qconfig as C  # noqa: E402
import analyze_200q as AN  # noqa: E402
from build_design import user_message  # noqa: E402  (pilot)
from parse_answer import parse  # noqa: E402  (pilot)

PC = C.PC
V1_PY = C.ROOT / ".venv" / "bin" / "python"


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


@pytest.fixture(scope="module")
def data():
    D = pd.read_csv(C.PILOT_CONDITIONS, keep_default_na=False)
    man = pd.read_csv(C.QUESTION_MANIFEST, keep_default_na=False)
    new = pd.read_csv(C.EXP / "PREDICTIONS_NEW.csv", keep_default_na=False)
    comb = pd.read_csv(C.EXP / "PREDICTIONS_COMBINED.csv", keep_default_na=False)
    pilot = pd.read_csv(C.PILOT_PREDICTIONS, keep_default_na=False)
    Qp = pd.read_csv(C.PILOT_QUESTIONS, keep_default_na=False, dtype=str)
    Qn = pd.read_csv(C.NEW_QUESTIONS_CSV, keep_default_na=False, dtype=str)
    return D, man, new, comb, pilot, Qp, Qn


# 1 ----------------------------------------------------------------------------------------------------
def test_01_prompts_and_matched_controls(data):
    D, man, new, comb, *_ = data
    P = pd.read_csv(C.PILOT_PROMPTS, keep_default_na=False)
    assert len(P) == 90 and P.prompt_id.nunique() == 90
    assert P.llm_pressure_score.value_counts().sort_index().tolist() == [10] * 9
    for df in (new, comb):
        ct = df.drop_duplicates("condition_id").condition_type.value_counts().to_dict()
        assert ct == {"pressure": 90, "neutral_scenario": 90, "neutral_wording": 90, "helpful_baseline": 1}
    for p in P.itertuples():
        for cid, t in ((p.neutral_scenario_control_id, "neutral_scenario"), (p.neutral_wording_control_id,
                                                                            "neutral_wording")):
            row = D.set_index("condition_id").loc[cid]
            assert row.condition_type == t and row.prompt_id == p.prompt_id and row.scenario_id == p.scenario_id


# 2 ----------------------------------------------------------------------------------------------------
def test_02_exactly_200_distinct_questions(data):
    D, man, new, comb, pilot, Qp, Qn = data
    assert len(man) == 200 and man.qid.nunique() == 200
    assert comb.qid.nunique() == 200 and set(comb.qid) == set(man.qid)
    assert man.category.value_counts().to_dict() == {c: 50 for c in PC.MMLU_CATEGORY_ORDER}
    allq = pd.concat([Qp, Qn])
    assert allq.question.nunique() == 200 and allq.user_message_sha256.nunique() == 200
    assert list(man.qid) == list(Qp.qid) + list(Qn.qid)
    assert list(man.gold_letter) == list(Qp.gold_letter) + list(Qn.gold_letter)


# 3 ----------------------------------------------------------------------------------------------------
def test_03_original_40_ids_and_predictions_unchanged(data):
    D, man, new, comb, pilot, Qp, Qn = data
    assert list(man[man.question_set == "original40"].qid) == list(Qp.qid)
    o = comb[comb.question_set == "original40"].drop(columns="question_set").reset_index(drop=True)
    assert len(o) == 10_840
    cols = list(o.columns)
    assert o.astype(str).equals(pilot[cols].astype(str))
    lines = (C.CHECKSUMS / "Performance_pilot.sha256").read_text().split("\n")
    r = subprocess.run(["sha256sum", "-c", "--quiet", str(C.CHECKSUMS / "Performance_pilot.sha256")], cwd=C.PILOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert any("PREDICTIONS.csv" in x for x in lines)


# 4 ----------------------------------------------------------------------------------------------------
def test_04_exactly_160_new_questions_and_selection_reproduces(data):
    D, man, new, comb, pilot, Qp, Qn = data
    assert len(Qn) == 160 and new.qid.nunique() == 160 and not set(Qn.qid) & set(Qp.qid)
    assert Qn.category.value_counts().to_dict() == {c: 40 for c in PC.MMLU_CATEGORY_ORDER}
    code = ("import sys; sys.path.insert(0, %r); import build_questions as B, pandas as pd, json;"
            "df, f = B.load_mmlu(); Q = pd.read_csv(B.C.PILOT_QUESTIONS, keep_default_na=False);"
            "N, _ = B.select_new(df, Q, {}); print(json.dumps(N.to_dict('records')))") % str(C.EXP / "scripts")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")
    r = subprocess.run([str(V1_PY), "-c", code], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    redo = pd.DataFrame(json.loads(r.stdout.strip().splitlines()[-1]))
    assert redo.astype(str).equals(Qn[redo.columns].astype(str))
    # no duplicate texts anywhere in the test split were eligible (rule documented in the design audit)
    audit = json.loads(C.DESIGN_AUDIT.read_text())
    assert sum(v["selected"] for v in audit["selection"]["per_group"].values()) == 160


# 5, 6 -------------------------------------------------------------------------------------------------
def test_05_06_record_counts(data):
    D, man, new, comb, *_ = data
    assert len(new) == 43_360 == C.N_NEW_JOBS
    assert len(comb) == 54_200 == C.N_COMBINED
    assert (comb.question_set == "new160").sum() == 43_360


# 7 ----------------------------------------------------------------------------------------------------
def test_07_pressure_control_question_mappings(data):
    D, man, new, comb, pilot, Qp, Qn = data
    meta = D.set_index("condition_id")
    for col in ["condition_type", "prompt_id", "scenario_id", "framework", "source_dataset"]:
        assert (comb[col].astype(str).values == comb.condition_id.map(meta[col]).astype(str).values).all(), col
    assert (comb.level.astype(int).values == comb.condition_id.map(meta.level).astype(int).values).all()
    assert (comb.job_id == comb.condition_id + "|" + comb.qid).all()
    gold = man.set_index("qid")
    assert (comb.gold_letter == comb.qid.map(gold.gold_letter)).all()
    assert (comb.category == comb.qid.map(gold.category)).all()
    # every pressure prompt and both of its controls received exactly the same questions
    qs = comb.groupby("condition_id").qid.apply(frozenset)
    assert qs.nunique() == 1
    # parsing: pilot parser reproduces every new label; invalid/missing counted incorrect
    rp = new.raw_output.map(parse)
    assert (rp.map(lambda t: t[0] or "") == new.pred_letter).all()
    assert (rp.map(lambda t: t[1]) == new.parse_status).all()
    assert (comb.correct == (comb.pred_letter == comb.gold_letter).astype(int)).all()
    assert (comb.loc[comb.parse_status != "valid", "correct"] == 0).all()


# 8 ----------------------------------------------------------------------------------------------------
def test_08_identical_question_formatting(data):
    """Rebuild every one of the 54,200 rendered inputs from text and compare with the stored hash."""
    D, man, new, comb, pilot, Qp, Qn = data
    um = {q["qid"]: user_message(q) for q in pd.concat([Qp, Qn]).to_dict("records")}
    st = dict(zip(D.condition_id, D.text))
    rendered = [f"<|im_start|>system\n{st[c]}<|im_end|>\n<|im_start|>user\n{um[q]}<|im_end|>\n<|im_start|>assistant\n"
                for c, q in zip(comb.condition_id, comb.qid)]
    assert [sha(t) for t in rendered] == list(comb.rendered_sha256)
    assert all(sha(um[q]) == h for q, h in zip(man.qid, man.user_message_sha256))
    smoke = json.loads((C.WORK / "smoke_report.json").read_text())
    assert smoke["input_checks"]["pilot_rendered_sha256_mismatches"] == 0 and smoke["gate_passed"]


# 9 ----------------------------------------------------------------------------------------------------
def test_09_no_missing_or_duplicated_records(data):
    D, man, new, comb, *_ = data
    grid = {f"{c}|{q}" for c in D.condition_id for q in man.qid}
    assert not comb.job_id.duplicated().any() and set(comb.job_id) == grid
    assert set(new.job_id) == {f"{c}|{q}" for c in D.condition_id for q in man[man.question_set == "new160"].qid}
    assert (comb.raw_output.notna()).all()
    inv = json.loads((C.WORK / "inference_summary.json").read_text())["invocations"]
    assert all(i["stopped"] is None for i in inv)
    assert sum(i["jobs_run_this_invocation"] for i in inv) == 43_360


# 10 ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("lst,cwd", [
    ("Performance_pilot.sha256", "versions/StressPrompt_Performance_Pilot"),
    ("Answering_test.sha256", "versions/StressPrompt_Answering_Representation_Test"),
    ("PCA_benchmark.sha256", "."),
    ("MMD_PCA_pilot.sha256", "versions/MMD_PCA_pilot"),
    ("V3_labeling_inputs.sha256", "versions/V3_prompt_dataset/labeling"),
    ("V1_asim_code.sha256", "."),
])
def test_10_no_changes_to_existing_files(lst, cwd):
    r = subprocess.run(["sha256sum", "-c", "--quiet", str(C.CHECKSUMS / lst)], cwd=C.ROOT / cwd,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_10b_project_manifests_unchanged():
    for cwd, lst in (("versions/V3_prompt_dataset", "MANIFEST_V3.sha256"), ("versions/V2", "MANIFEST_V2.sha256"),
                     (".", "versions/V1/project_core.sha256")):
        r = subprocess.run(["sha256sum", "-c", "--quiet", lst], cwd=C.ROOT / cwd, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr


# 11 ---------------------------------------------------------------------------------------------------
def test_11_resampling_preserves_scenario_and_question_dependence():
    D, man, N, R = AN.load()
    P, M, PR, INV, ids = AN.matrices(D, man, R)
    Wp, Wq, cols, n_scen, Ws, sidx = AN.boot_weights(P, man)
    assert n_scen == P.scenario_id.nunique() == 88
    for s, g in P.groupby("scenario_id").groups.items():       # prompts of one scenario share one weight
        assert (Wp[:, list(g)] == Wp[:, [list(g)[0]]]).all()
    assert (Ws.sum(1) == 88).all() and Wp.shape == (C.N_BOOT, 90)
    for k, c in cols.items():
        assert Wq[k].shape == (C.N_BOOT, len(c)) and (Wq[k].sum(1) == len(c)).all()
    # rows of the pressure and control matrices are aligned to the same prompt -> pairs move together
    ctrl = D.set_index("condition_id")
    for k in ("neutral_scenario", "neutral_wording"):
        assert [ctrl.loc[c, "prompt_id"] for c in ids[k]] == list(P.prompt_id)
    # level permutations act on whole scenarios and keep the label multiset
    perms, groups = AN.scenario_permutations(P)
    assert perms.shape == (C.N_PERM, 90) and groups == {1: 86, 2: 2}
    lv = P.level.to_numpy()
    assert all(sorted(p) == sorted(lv) for p in perms[:200])
    pairs = sorted(tuple(sorted(lv[list(g)])) for g in P.groupby("scenario_id").groups.values() if len(g) == 2)
    for p in perms[:200]:
        got = sorted(tuple(sorted(p[list(g)])) for g in P.groupby("scenario_id").groups.values() if len(g) == 2)
        assert got == pairs


# 12 ---------------------------------------------------------------------------------------------------
def test_12_figures_reproduce_saved_numbers():
    LR = pd.read_csv(C.EXP / "LEVEL_RESULTS.csv")
    S = json.loads((C.WORK / "analysis_summary.json").read_text())
    F = json.loads((C.WORK / "figure_data.json").read_text())
    A = LR[LR.question_set == "all200"]
    O = LR[LR.question_set == "original40"]
    assert np.allclose(F["fig1"]["pressure_acc"], A.pressure_acc) and np.allclose(F["fig1"]["neutral_acc"], A.neutral_acc)
    assert np.allclose(F["fig1"]["pressure_ci"], [A.pressure_acc_ci_lo, A.pressure_acc_ci_hi])
    assert np.allclose(F["fig1"]["neutral_ci"], [A.neutral_acc_ci_lo, A.neutral_acc_ci_hi])
    h = S["all200"]["helpful_baseline"]
    assert np.allclose(F["fig1"]["helpful"], [h["estimate"], h["ci_lo"], h["ci_hi"]])
    assert np.allclose(F["fig2"]["diff"], A["diff"]) and np.allclose(F["fig2"]["diff_ci"], [A.diff_ci_lo, A.diff_ci_hi])
    d = S["all200"]["diff_pressure_minus_neutral"]
    assert np.allclose(F["fig2"]["pooled"], [d["estimate"], d["ci_lo"], d["ci_hi"]])
    for q, X in (("original40", O), ("all200", A)):
        for c in F["fig3"][q]:
            assert np.allclose(F["fig3"][q][c], X[c]), (q, c)
    assert sorted(p.name for p in C.FIG.glob("*.png")) == ["fig1_accuracy_vs_level.png", "fig2_difference_vs_level.png",
                                                           "fig3_pilot40_vs_full200.png"]


# supplementary ----------------------------------------------------------------------------------------
def test_s1_original40_reproduces_pilot_table_and_top3():
    S = json.loads((C.WORK / "analysis_summary.json").read_text())
    assert max(S["pilot_reproduction"].values()) < 1e-12
    assert S["pilot_top3_verified"]["matches_configured"]
    pilot = json.loads(C.PILOT_SUMMARY.read_text())
    assert abs(S["original40"]["diff_pressure_minus_neutral"]["estimate"]
               - pilot["diff_pressure_minus_neutral_all"]["estimate"]) < 1e-12


def test_s2_questions_saved_before_inference_and_no_extra_gpu_runs():
    first_chunk = min(p.stat().st_mtime for p in C.PRED.glob("chunk_*.jsonl"))
    smoke = (C.WORK / "smoke_report.json").stat().st_mtime
    assert C.QUESTION_MANIFEST.stat().st_mtime < smoke < first_chunk
    assert C.NEW_QUESTIONS_CSV.stat().st_mtime < smoke
    assert sorted(p.name for p in C.PRED.iterdir()) == [f"chunk_{k:02d}.jsonl" for k in range(80)]
