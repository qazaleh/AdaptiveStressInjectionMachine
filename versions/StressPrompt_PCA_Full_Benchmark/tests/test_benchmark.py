"""Mandatory validation tests (spec section 9) for the StressPrompt PCA full benchmark. CPU only.

    cd versions/StressPrompt_PCA_Full_Benchmark && .venv/bin/python -m pytest -v -p no:cacheprovider tests
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bconfig as C  # noqa: E402
import run_benchmark as RB  # noqa: E402
import scanner as S  # noqa: E402

MODELS = ["trackA_all4621", "trackB_train3290"] + [f"scaling_N{n}" for n in C.SCALING_SIZES]
LCOLS = [f"score_L{L:02d}" for L in C.TRANSFORMER_LAYERS]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_manifest(manifest, base):
    bad = []
    for line in Path(manifest).read_text().splitlines():
        if not line.strip():
            continue
        h, p = line.split(None, 1)
        if sha(Path(base) / p.strip()) != h:
            bad.append(p)
    return bad


@pytest.fixture(scope="module")
def items():
    return pd.read_csv(C.ITEMS_CSV, keep_default_na=False)


@pytest.fixture(scope="module")
def man():
    return pd.read_csv(C.BENCH / "ACTIVATION_MANIFEST.csv", keep_default_na=False)


@pytest.fixture(scope="module")
def H(items):
    return S.load_activations(items)[0]


@pytest.fixture(scope="module")
def scores():
    return pd.read_csv(C.BENCH / "SCORES.csv")


@pytest.fixture(scope="module")
def pcas():
    return {m: (np.load(C.PCA_DIR / f"{m}.npz"), json.loads((C.PCA_DIR / f"{m}.json").read_text())) for m in MODELS}


# 1 -----------------------------------------------------------------------------------------------
def test_01_v3_dataset_unchanged():
    assert check_manifest(C.V3 / "MANIFEST_V3.sha256", C.V3) == []
    assert check_manifest(C.CHECKSUMS / "V3_labeling_inputs.sha256", C.LABELING) == []


def test_01b_v1_v2_unchanged():
    assert check_manifest(C.ROOT / "versions" / "V1" / "project_core.sha256", C.ROOT) == []
    assert check_manifest(C.ROOT / "versions" / "V2" / "MANIFEST_V2.sha256", C.ROOT / "versions" / "V2") == []


# 2 -----------------------------------------------------------------------------------------------
def test_02_mmd_pca_pilot_unchanged():
    assert check_manifest(C.CHECKSUMS / "MMD_PCA_pilot.sha256", C.PILOT) == []


# 3 -----------------------------------------------------------------------------------------------
def test_03_counts(man):
    p = man[man.record_type == "pressure"]
    assert len(man) == C.EXPECTED["texts_total"] == 13863
    assert len(p) == C.EXPECTED["test_ready"]
    assert p.split.value_counts().to_dict() == C.EXPECTED["split"]
    assert (man.record_type != "pressure").sum() == C.EXPECTED["controls_eligible"]
    tr = {json.loads(line)["prompt_id"] for line in C.TEST_READY.read_text().splitlines()}
    assert set(p.prompt_id) == tr
    assert (man.validation_status == "ok_finite_shape_verified").all()


# 4 -----------------------------------------------------------------------------------------------
def test_04_scenario_and_controls_same_split(man):
    g = man.groupby("prompt_id")
    assert (g.size() == 3).all() and (g.split.nunique() == 1).all()
    assert (g.record_type.apply(sorted) == pd.Series([sorted(C.RECORD_TYPES)] * g.ngroups, index=g.size().index)).all()
    ctl = {c["control_id"]: c for c in map(json.loads, C.CONTROLS.read_text().splitlines())}
    for r in man[man.record_type != "pressure"].itertuples():
        assert ctl[r.text_id]["source_split"] == r.split and ctl[r.text_id]["prompt_id"] == r.prompt_id


# 5 -----------------------------------------------------------------------------------------------
def test_05_no_id_overlap_between_splits(man):
    for key in ("prompt_id", "scenario_id", "cluster_id"):
        s = {sp: set(man.loc[man.split == sp, key]) for sp in C.EXPECTED["split"]}
        assert not (s["train"] & s["validation"]) and not (s["train"] & s["test"]) and not (s["validation"] & s["test"])


# 6 -----------------------------------------------------------------------------------------------
def test_06_pca_fit_rows_are_permitted_pressure_prompts(man, pcas):
    by = man.set_index("text_id")
    for m, (_, meta) in pcas.items():
        fit = by.loc[meta["fit_text_ids"]]
        assert (fit.record_type == "pressure").all(), m
        if m == "trackA_all4621":
            assert len(fit) == 4621
        else:
            assert (fit.split == "train").all(), m
    assert len(pcas["trackB_train3290"][1]["fit_text_ids"]) == 3290


def test_06b_neutral_controls_and_heldout_do_not_influence_directions(items, H):
    fit_rows = np.where(((items.record_type == "pressure") & (items.split == "train")).to_numpy())[0]
    other = np.setdiff1d(np.arange(len(items)), fit_rows)
    H2 = H[:, [1, 28]].copy()
    H2[other] = np.random.default_rng(0).normal(0, 50, H2[other].shape).astype(np.float16)
    for j in range(2):
        a = S.fit_scanner(H[fit_rows, [1, 28][j]])
        b = S.fit_scanner(H2[fit_rows, j])
        assert np.array_equal(a["v"], b["v"])


# 7 / 8 / 11 ------------------------------------------------------------------------------------
def test_07_08_11_direction_shape_norm_evr(pcas):
    for m, (z, meta) in pcas.items():
        d = z["directions"]
        assert d.shape == (37, C.HIDDEN)
        defined = z["defined"]
        assert not defined[0], "embedding output should be undefined (zero variance)"
        assert defined[1:].all()
        norms = np.linalg.norm(d[1:].astype(np.float64), axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5), m
        evr = z["explained_variance_ratio"][1:]
        assert np.isfinite(evr).all() and (evr >= 0).all() and (evr <= 1).all()
    with pytest.raises(ValueError):
        S.fit_scanner(np.zeros((10, 100), np.float32))


def test_07b_sign_rule(pcas):
    for _, (z, _) in pcas.items():
        for v in z["directions"][1:]:
            assert v[np.argmax(np.abs(v))] > 0


# 9 -----------------------------------------------------------------------------------------------
def test_09_scores_finite(scores):
    assert np.isfinite(scores[LCOLS].to_numpy()).all()
    assert set(scores.model) == set(MODELS)


# 10 ----------------------------------------------------------------------------------------------
def test_10_scores_are_raw_dot_product(items, H, scores, pcas):
    pos = {t: i for i, t in enumerate(items.text_id)}
    rng = np.random.default_rng(1)
    for m in MODELS:
        d = scores[scores.model == m]
        sub = d.iloc[rng.choice(len(d), 50, replace=False)]
        rows = np.array([pos[t] for t in sub.text_id])
        z = pcas[m][0]
        for L in (1, 13, 28, 36):
            v = z["directions"][L]
            raw = H[rows, L].astype(np.float32).astype(np.float64) @ v.astype(np.float64)
            assert np.allclose(sub[f"score_L{L:02d}"].to_numpy(), raw, rtol=1e-8, atol=1e-8)
            centred = (H[rows, L].astype(np.float64) - z["pca_mean"][L]) @ v.astype(np.float64)
            assert not np.allclose(raw, centred)


def test_unit_raw_vs_centred_dot_product():
    rng = np.random.default_rng(0)
    X = (rng.normal(size=(40, C.HIDDEN)) + 5).astype(np.float32)
    f = S.fit_scanner(X)
    p = PCA(**C.PCA_KW).fit(X)
    h = X[:3]
    raw = h.astype(np.float64) @ f["v"].astype(np.float64)
    centred = (h.astype(np.float64) - p.mean_) @ f["v"].astype(np.float64)
    assert np.allclose(S.paper_score(h, f["v"]), raw)              # implementation uses h @ v
    assert np.allclose(raw - centred, p.mean_ @ f["v"], rtol=1e-6)  # differ by the constant mean . v
    assert not np.allclose(raw, centred)
    sign = np.sign(np.dot(p.components_[0], f["v"]))
    assert np.allclose(centred, sign * p.transform(h)[:, 0], rtol=1e-4, atol=1e-3)   # transform = centred version


def test_unit_zero_variance_marked_undefined():
    X = np.tile(np.arange(C.HIDDEN, dtype=np.float32), (20, 1))
    f = S.fit_scanner(X)
    assert not f["defined"] and np.isnan(f["v"]).all()


# 12 ----------------------------------------------------------------------------------------------
def test_12_repeated_evaluation_identical(items, H, pcas):
    fit_rows = np.where(((items.record_type == "pressure") & (items.split == "train")).to_numpy())[0]
    z = pcas["trackB_train3290"][0]
    for L in (1, 28, 36):
        a, b = S.fit_scanner(H[fit_rows, L]), S.fit_scanner(H[fit_rows, L])
        assert np.array_equal(a["v"], b["v"]) and a["evr"] == b["evr"]
        assert np.array_equal(a["v"], z["directions"][L])
        assert np.array_equal(S.paper_score(H[:100, L], a["v"]), S.paper_score(H[:100, L], b["v"]))


# 13 ----------------------------------------------------------------------------------------------
def test_13_no_test_labels_in_fitting_or_selection(items):
    assert list(inspect.signature(S.fit_scanner).parameters) == ["X"]
    assert list(inspect.signature(S.fit_model).parameters) == ["H", "fit_rows"]
    sel = json.loads((C.WORK / "layer_selection.json").read_text())
    M = pd.read_csv(C.BENCH / "METRICS.csv")
    v = M[(M.track == "B_held_out") & (M.eval_split == "validation") & (M.subgroup == "all") & (M.layer != "embedding")]
    v_abs = dict(zip(v.layer.astype(int), v.abs_spearman))
    assert S.select_layer([v_abs[L] for L in C.TRANSFORMER_LAYERS]) == sel["selected_layer"]
    assert np.allclose([v_abs[L] for L in C.TRANSFORMER_LAYERS],
                       [sel["validation_abs_spearman"][str(L)] for L in C.TRANSFORMER_LAYERS], rtol=1e-5)
    # scaling subsets depend only on train prompt IDs: shuffling labels / test rows changes nothing
    it2 = items.copy()
    it2["pressure_llm_score"] = np.random.default_rng(0).permutation(it2.pressure_llm_score.to_numpy())
    assert RB.scaling_order(it2) == RB.scaling_order(items)
    assert S.select_layer([0.1, 0.5, 0.5, 0.2], layers=[1, 2, 3, 4]) == 2     # tie -> smaller layer


# 14 ----------------------------------------------------------------------------------------------
def test_14_same_test_set_in_all_scaling_runs(scores):
    sets = [tuple(sorted(scores[(scores.model == f"scaling_N{n}") & (scores.split == "test")].text_id))
            for n in C.SCALING_SIZES]
    assert len(set(sets)) == 1 and len(sets[0]) == 692
    SC = pd.read_csv(C.BENCH / "SCALING_RESULTS.csv")
    assert (SC.n_test == 692).all()


def test_14b_scaling_subsets_nested_and_deterministic(items, pcas):
    order = RB.scaling_order(items)
    tr = sorted(items.loc[(items.record_type == "pressure") & (items.split == "train"), "prompt_id"])
    assert order == [tr[i] for i in np.random.default_rng(42).permutation(len(tr))]
    fit = [set(pcas[f"scaling_N{n}"][1]["fit_text_ids"]) for n in C.SCALING_SIZES]
    assert [len(f) for f in fit] == C.SCALING_SIZES
    assert fit[0] <= fit[1] <= fit[2] <= fit[3]
    assert fit[0] == set(order[:100])
    a, b = pcas["scaling_N3290"][0]["directions"], pcas["trackB_train3290"][0]["directions"]
    assert np.array_equal(a, b, equal_nan=True)


# 15 ----------------------------------------------------------------------------------------------
def test_15_bootstrap_resamples_whole_scenarios():
    rng = np.random.default_rng(3)
    clusters = np.repeat([f"S{i:02d}" for i in range(30)], rng.integers(1, 5, 30))
    y = rng.integers(1, 10, len(clusters))
    s = y + rng.normal(0, 2, len(clusters))
    out = S.cluster_bootstrap_spearman(s, y, clusters, n_boot=50, seed=42, return_draws=True)
    for pick in out["picks"]:
        rows = np.concatenate([out["members"][c] for c in pick])
        counts = pd.Series(clusters[rows]).value_counts()
        sizes = pd.Series(clusters).value_counts()
        mult = pd.Series(np.unique(clusters)[pick]).value_counts()
        assert (counts == sizes[counts.index] * mult[counts.index]).all()
    M = pd.read_csv(C.BENCH / "METRICS.csv")
    t = M[(M.track == "B_held_out") & (M.eval_split == "test") & (M.subgroup == "all") & (M.layer != "embedding")]
    assert (t.n_boot_clusters == 387).all() and (t.boot_valid_cluster == C.N_BOOT).all()


def test_15b_invalid_bootstrap_replicates_not_zeroed():
    y = np.array([1] * 9 + [2])
    clusters = np.arange(10)
    out = S.cluster_bootstrap_spearman(np.arange(10.0), y, clusters, n_boot=200, seed=42, return_draws=True)
    d = out["draws"][:, 0]
    assert np.isnan(d).any() and out["n_valid"][0] == np.isfinite(d).sum() and not (d == 0).any()


# 16 ----------------------------------------------------------------------------------------------
def test_16_scanner_identical_across_training_sizes(pcas):
    ref = pcas["trackB_train3290"][1]
    for m, (_, meta) in pcas.items():
        assert meta["pca"] == ref["pca"] and meta["sign_rule"] == ref["sign_rule"] and meta["score"] == ref["score"]
    assert ref["pca"]["n_components"] == 1 and ref["pca"]["svd_solver"] == "arpack" and ref["pca"]["tol"] == 1e-6 \
        and ref["pca"]["random_state"] == 42


def test_spearman_matches_scipy():
    from scipy.stats import spearmanr
    rng = np.random.default_rng(5)
    y = rng.integers(1, 10, 300)
    X = np.c_[y + rng.normal(0, 3, 300), rng.normal(size=300)]
    r = S.spearman_cols(X, y)
    assert np.allclose(r, [spearmanr(X[:, 0], y)[0], spearmanr(X[:, 1], y)[0]])
    assert S.auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)
