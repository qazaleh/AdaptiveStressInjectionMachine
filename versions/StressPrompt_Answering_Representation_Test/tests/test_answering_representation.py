"""Mandatory checks (spec section 11) for the question-conditioned frozen-scanner test.
Run (analysis venv): PYTHONDONTWRITEBYTECODE=1 <bench .venv>/python -m pytest -p no:cacheprovider tests/ -v
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import aconfig as A  # noqa: E402
import analyze_qa as AQ  # noqa: E402

sys.path.insert(0, str(A.PERF_SCRIPTS))
from build_design import user_message  # noqa: E402


@pytest.fixture(scope="module")
def jobs():
    return pd.read_csv(A.JOBS_CSV, keep_default_na=False)


@pytest.fixture(scope="module")
def design():
    return (pd.read_csv(A.PERF_PROMPTS, keep_default_na=False), pd.read_csv(A.PERF_CONDITIONS, keep_default_na=False),
            pd.read_csv(A.PERF_QUESTIONS, keep_default_na=False))


@pytest.fixture(scope="module")
def pred():
    return pd.read_csv(A.PERF_PREDICTIONS, keep_default_na=False)


@pytest.fixture(scope="module")
def scores():
    return pd.read_csv(A.TEST / "PCA_SCORES.csv", keep_default_na=False)


def _sha_check(listfile, cwd):
    r = subprocess.run(["sha256sum", "-c", "--quiet", str(listfile)], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


# 1-4 --------------------------------------------------------------------------------------------------------
def test_01_04_counts(jobs, design):
    P, D, Q = design
    assert len(P) == 90 and P.prompt_id.is_unique
    ctl = D[D.condition_type.isin(["neutral_scenario", "neutral_wording"])]
    assert len(ctl) == 180 and set(ctl.prompt_id) == set(P.prompt_id)
    assert len(Q) == 40 and Q.qid.is_unique
    assert len(jobs) == 10_800 and jobs.job_id.is_unique
    assert jobs.groupby("condition_id").qid.nunique().eq(40).all() and jobs.condition_id.nunique() == 270


# 5-6 --------------------------------------------------------------------------------------------------------
def test_05_06_exact_pilot_ids_no_new_sampling(jobs, design, pred):
    P, D, Q = design
    assert set(jobs.condition_id) == set(D.condition_id) - {"helpful_baseline"}
    assert set(jobs.qid) == set(Q.qid)
    pilot = pred[pred.condition_type != "helpful_baseline"]
    assert list(jobs.job_id) == list(pilot.job_id)                    # same records, same order
    new_design = [p for p in HERE.rglob("*.csv") if "design" in p.parts]
    assert not new_design                                             # no new design / sampling files


# 7 ----------------------------------------------------------------------------------------------------------
def test_07_qwen_weights_unchanged():
    snap = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots" / A.REVISION
    _sha_check(A.CHECKSUMS / "qwen_weights.sha256", snap)
    for f in snap.glob("*.safetensors"):                              # content-addressed blob name == content hash
        real = f.resolve()
        h = hashlib.sha256(real.read_bytes()).hexdigest()
        assert h == real.name


# 8, 16 ------------------------------------------------------------------------------------------------------
def test_08_16_existing_files_and_pca_vectors_unchanged():
    _sha_check(A.CHECKSUMS / "PCA_benchmark.sha256", A.ROOT)          # includes PCA_DIRECTIONS/*.npz
    _sha_check(A.CHECKSUMS / "Performance_pilot.sha256", A.ROOT)      # includes PREDICTIONS.csv (labels)
    _sha_check(A.CHECKSUMS / "MMD_PCA_pilot.sha256", A.ROOT / "versions" / "MMD_PCA_pilot")
    _sha_check(A.CHECKSUMS / "V3_labeling_inputs.sha256", A.ROOT / "versions" / "V3_prompt_dataset" / "labeling")
    _sha_check(A.ROOT / "versions/V3_prompt_dataset/MANIFEST_V3.sha256", A.ROOT / "versions/V3_prompt_dataset")
    _sha_check(A.ROOT / "versions/V2/MANIFEST_V2.sha256", A.ROOT / "versions/V2")
    _sha_check(A.ROOT / "versions/V1/project_core.sha256", A.ROOT)
    lines = (A.CHECKSUMS / "PCA_benchmark.sha256").read_text()
    assert "PCA_DIRECTIONS/trackB_train3290.npz" in lines


# 9 ----------------------------------------------------------------------------------------------------------
def test_09_layer28_fixed_before_extraction_and_analysis():
    sel = json.loads(A.LAYER_SELECTION.read_text())
    assert sel["selected_layer"] == A.PRIMARY_LAYER == 28
    cfg_t = (HERE / "scripts" / "aconfig.py").stat().st_mtime
    assert cfg_t < A.SMOKE_JSON.stat().st_mtime < (A.TEST / "LAYER_RESULTS.csv").stat().st_mtime
    LR = pd.read_csv(A.TEST / "LAYER_RESULTS.csv")
    assert LR.loc[LR.predefined_primary, "layer"].tolist() == [28]


# 10-11 ------------------------------------------------------------------------------------------------------
def test_10_11_layer_indexing_shapes_finite():
    rep = json.loads(A.SMOKE_JSON.read_text())
    assert all(rep["layer_numbering"].values()) and rep["shape"] == [32, 36, 2048]
    n = 0
    for k in range(10):
        m = json.loads((A.ACT / f"shard_{k:02d}.json").read_text())
        H = np.load(A.ACT / f"shard_{k:02d}.npy", mmap_mode="r")
        assert m["layers"] == list(range(1, 37)) and H.shape == (len(m["job_ids"]), 36, 2048)
        assert H.dtype == np.float16 and np.isfinite(np.asarray(H, np.float32)).all()
        assert hashlib.sha256(np.ascontiguousarray(H).tobytes()).hexdigest() == m["sha256"]
        n += H.shape[0]
    assert n == 10_800


# 12, 15 -----------------------------------------------------------------------------------------------------
def test_12_15_identical_questions_and_no_answer_in_input(jobs, design, pred):
    _, D, Q = design
    umsg = {q["qid"]: user_message(q) for q in Q.to_dict("records")}
    umsha = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in umsg.items()}
    assert (jobs.user_message_sha256 == jobs.qid.map(umsha)).all()   # same question text for all 3 conditions
    sys_text = dict(zip(D.condition_id, D.text))
    for r in jobs.itertuples():
        txt = (f"<|im_start|>system\n{sys_text[r.condition_id]}<|im_end|>\n<|im_start|>user\n{umsg[r.qid]}"
               f"<|im_end|>\n<|im_start|>assistant\n")
        assert hashlib.sha256(txt.encode()).hexdigest() == r.rendered_sha256
        # nothing after the generation prefix: neither the predicted nor the gold answer is in the input
        assert txt.endswith("<|im_start|>assistant\n") and txt.count("<|im_start|>assistant") == 1
    man = pd.read_csv(A.TEST / "ACTIVATION_MANIFEST.csv")
    assert set(man.final_token_id) == {198}                           # the "\n" after "assistant"


# 13-14 ------------------------------------------------------------------------------------------------------
def test_13_14_every_activation_maps_to_saved_prediction(jobs, pred, scores):
    man = pd.read_csv(A.TEST / "ACTIVATION_MANIFEST.csv", keep_default_na=False)
    p = pred.set_index("job_id")
    assert len(man) == 10_800 and man.job_id.is_unique and set(man.job_id) <= set(p.index)
    assert (man.rendered_sha256.values == p.loc[man.job_id, "rendered_sha256"].values).all()
    assert (scores.pilot_correct.values == p.loc[scores.job_id, "correct"].values).all()
    assert (scores.pilot_pred_letter.values == p.loc[scores.job_id, "pred_letter"].values).all()


# 17 ---------------------------------------------------------------------------------------------------------
def test_17_scenario_grouping(design):
    P, _, _ = design
    scen, members = AQ.cluster_members(P.scenario_id)
    assert len(scen) == P.scenario_id.nunique() == 88
    assert sorted(np.concatenate(members)) == list(range(90))
    multi = [m for m in members if len(m) > 1]
    assert len(multi) == 2 and all(P.scenario_id.iloc[m].nunique() == 1 for m in multi)
    LR = pd.read_csv(A.TEST / "LAYER_RESULTS.csv")
    assert (LR.n_scenarios == 88).all()


# 18 ---------------------------------------------------------------------------------------------------------
def test_18_raw_projection_exact(scores):
    z = np.load(A.PCA_NPZ)
    rng = np.random.default_rng(1)
    for k in rng.choice(10, 3, replace=False):
        m = json.loads((A.ACT / f"shard_{k:02d}.json").read_text())
        H = np.load(A.ACT / f"shard_{k:02d}.npy", mmap_mode="r")
        for j in rng.choice(H.shape[0], 5, replace=False):
            row = scores.iloc[m["job_idx"][j]]
            assert row.job_id == m["job_ids"][j]
            for L in (1, 28, 36):
                ref = float(np.asarray(H[j, L - 1], np.float64) @ z["directions"][L].astype(np.float64))
                assert np.isclose(row[f"score_L{L:02d}"], ref, rtol=1e-9, atol=1e-9)
    summ = json.loads((A.WORK / "analysis_summary.json").read_text())
    assert summ["pressure_only_recompute_max_rel_diff"] < 1e-6       # saved Exp. A scores == recomputation


# 19 ---------------------------------------------------------------------------------------------------------
def test_19_metrics_reproducible_from_saved_numbers():
    PL = pd.read_csv(A.TEST / "PROMPT_LEVEL_RESULTS.csv")
    LR = pd.read_csv(A.TEST / "LAYER_RESULTS.csv").set_index("layer").loc[28]
    y = PL.llm_pressure_score
    assert np.isclose(spearmanr(PL.L28_pressure_only_score, y)[0], LR.A1_pressure_only_rho)
    assert np.isclose(spearmanr(PL.L28_pressure_plus_question_mean, y)[0], LR.A2_pressure_plus_question_rho)
    assert np.isclose(spearmanr(PL.L28_matched_diff_question_mean, y)[0], LR.A3_matched_difference_rho)
    AA = pd.read_csv(A.TEST / "ACCURACY_ASSOCIATION.csv").set_index("analysis")
    assert np.isclose(spearmanr(PL.L28_matched_diff_question_mean, PL.acc_diff)[0],
                      AA.loc["B1_spearman_matched_PCA_diff_vs_acc_diff", "estimate"])
    perf = json.loads(A.PERF_SUMMARY.read_text())
    assert np.isclose(PL.acc_diff.mean(), perf["diff_pressure_minus_neutral_all"]["estimate"])
    for f in ["fig1_pca_signal_persistence.png", "fig2_matched_difference_vs_level.png",
              "fig3_layerwise_comparison.png", "fig4_representation_vs_accuracy.png"]:
        assert (A.FIG / f).exists()
    assert len(list(A.FIG.glob("*.png"))) == 4


def test_spearman_helper_matches_scipy():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(50, 3)), rng.integers(1, 10, 50).astype(float)
    assert np.allclose(AQ.spearman(x, y), [spearmanr(x[:, i], y)[0] for i in range(3)])
    assert np.isnan(AQ.spearman(np.ones((5, 1)), np.arange(5.0)))[0]   # invalid kept as NaN, not 0


def test_outputs_exist():
    for f in ["CONFIG.json", "DATA_AUDIT.md", "ACTIVATION_MANIFEST.csv", "PCA_SCORES.csv", "PROMPT_LEVEL_RESULTS.csv",
              "LAYER_RESULTS.csv", "ACCURACY_ASSOCIATION.csv", "REPORT.md", "RESULTS.txt"]:
        assert (A.TEST / f).exists(), f
