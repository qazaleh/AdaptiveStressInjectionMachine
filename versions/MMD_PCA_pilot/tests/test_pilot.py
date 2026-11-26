"""Tests for the 600-text MMD/PCA pilot. CPU only; no model inference.

Run: .venv/bin/python -m pytest -q -p no:cacheprovider versions/MMD_PCA_pilot/tests
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import methods as M  # noqa: E402
import pconfig as P  # noqa: E402

RNG = np.random.default_rng(0)


def test_unbiased_mmd_matches_brute_force():
    X, Y = RNG.normal(size=(7, 3)), RNG.normal(1, 1, size=(9, 3))
    k = lambda a, b: np.exp(-np.sum((a - b) ** 2) / 2)  # noqa: E731
    m, n = len(X), len(Y)
    xx = sum(k(X[i], X[j]) for i in range(m) for j in range(m) if i != j) / (m * (m - 1))
    yy = sum(k(Y[i], Y[j]) for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
    xy = sum(k(X[i], Y[j]) for i in range(m) for j in range(n)) / (m * n)
    Kxx, Kyy, Kxy = M.rbf(X, X, 1.0), M.rbf(Y, Y, 1.0), M.rbf(X, Y, 1.0)
    assert M.mmd2_unbiased(Kxx, Kyy, Kxy) == pytest.approx(xx + yy - 2 * xy)
    Z = np.vstack([X, Y])
    assert M.mmd2_from_gram(M.rbf(Z, Z, 1.0), [1] * m + [0] * n) == pytest.approx(xx + yy - 2 * xy)


def test_witness_with_linear_kernel_equals_difference_of_means():
    P_, N_, X = RNG.normal(size=(5, 4)), RNG.normal(size=(8, 4)), RNG.normal(size=(6, 4))
    w = M.fit_witness(P_, N_, lambda A, B: A @ B.T)(X)
    Z = np.vstack([P_, N_])
    y = np.array([1] * 5 + [0] * 8)
    assert np.allclose(w, M.fit_diff_means(Z, y)(X))


def test_witness_rbf_matches_definition():
    P_, N_, x = RNG.normal(size=(4, 2)), RNG.normal(size=(3, 2)), RNG.normal(size=(1, 2))
    f = M.fit_witness(P_, N_, lambda A, B: M.rbf(A, B, 0.7))(x)[0]
    k = lambda a, b: np.exp(-np.sum((a - b) ** 2) / (2 * 0.49))  # noqa: E731
    assert f == pytest.approx(np.mean([k(x[0], p) for p in P_]) - np.mean([k(x[0], q) for q in N_]))


def test_auroc_and_spearman():
    assert M.auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)
    assert M.auroc([1, 1], [1, 0]) == pytest.approx(0.5)
    assert M.spearman([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)
    z = np.arange(200.0)
    x = z + RNG.normal(0, 40, 200)
    y = z + RNG.normal(0, 40, 200)
    assert M.spearman(x, y) > 0.6 and abs(M.partial_spearman(x, y, z)) < 0.25   # shared z removed


def test_pca_scanner_direction_and_sign():
    t = np.linspace(1, 10, 50)
    X = np.c_[t + RNG.normal(0, 0.1, 50), RNG.normal(0, 0.1, (50, 3))]
    f, _ = M.fit_pca_scanner(X, t, "pressure_only")
    assert M.spearman(f(X), t) > 0.95
    f2, _ = M.fit_pca_scanner(X, -t, "pressure_only")
    assert M.spearman(f2(X), -t) > 0.95


def test_fit_uses_train_rows_only():
    X = RNG.normal(size=(30, 5))
    y = np.array([1, 0, 0] * 10)
    tr = np.arange(30) < 18
    X2 = X.copy()
    X2[~tr] = RNG.normal(100, 1, size=(12, 5))      # change only held-out rows
    for fit in (lambda A: M.fit_diff_means(M.Standardizer(A[tr])(A)[tr], y[tr]),
                lambda A: M.fit_logreg(M.Standardizer(A[tr])(A)[tr], y[tr], 0.1)):
        s1 = fit(X)(M.Standardizer(X[tr])(X)[tr])
        s2 = fit(X2)(M.Standardizer(X2[tr])(X2)[tr])
        assert np.allclose(s1, s2)


def test_triplet_permutation_keeps_one_pressure_per_group():
    groups = np.repeat(np.arange(10), 3)
    labels = np.tile([1, 0, 0], 10)
    X = RNG.normal(size=(30, 2))
    X[labels == 1] += 3
    obs, p, null = M.triplet_permutation_test(M.rbf(X, X, 1.0), labels, groups, n_perm=200, seed=1)
    assert p < 0.05 and len(null) == 200
    Xn = RNG.normal(size=(30, 2))
    _, p0, _ = M.triplet_permutation_test(M.rbf(Xn, Xn, 1.0), labels, groups, n_perm=200, seed=1)
    assert p0 > 0.01


def test_ridge_recovers_linear_target():
    X = RNG.normal(size=(100, 3))
    t = X @ np.array([1.0, -2.0, 0.5]) + 3
    assert np.allclose(M.fit_ridge(X, t, 1e-8)(X), t, atol=1e-5)


# ---- data integrity ----------------------------------------------------------------------------
def _load(p):
    return [json.loads(line) for line in open(p)]


def test_sample_structure_and_splits():
    d = pd.read_csv(P.SAMPLE_CSV)
    assert len(d) == 600 and d.scenario_id.nunique() == 200
    assert (d.groupby("scenario_id").size() == 3).all()
    assert (d.groupby("scenario_id").kind.apply(lambda k: sorted(k)) ==
            pd.Series([["neutral_scenario", "neutral_wording", "pressure"]] * 200,
                      index=sorted(d.scenario_id.unique()))).all()
    assert (d.groupby("scenario_id").split.nunique() == 1).all()
    assert d.drop_duplicates("scenario_id").split.value_counts().to_dict() == P.SCENARIOS_PER_SPLIT
    lab = {r["prompt_id"]: r for r in _load(P.LABELED)}
    ctl = {c["control_id"]: c for c in _load(P.CONTROLS)}
    for r in d.itertuples():
        src = lab[r.text_id] if r.kind == "pressure" else ctl[r.text_id]
        assert src["system_prompt"] == r.text and src["source_split"] == r.split
        if r.kind == "pressure":
            assert src["llm_test_ready"] and src["llm_pressure_score"] == r.llm_score


def test_activations_match_manifest():
    if not P.FULL_NPY.exists():
        pytest.skip("activations not extracted")
    H = np.load(P.FULL_NPY)
    man = json.loads(P.EXTRACT_JSON.read_text())
    assert list(H.shape) == man["shape"] == [600, 37, 2048]
    assert hashlib.sha256(np.ascontiguousarray(H).tobytes()).hexdigest() == man["sha256"]
    assert np.isfinite(H.astype(np.float32)).all()
    assert np.array_equal(H[: P.SMOKE_N], np.load(P.SMOKE_NPY))
    assert man["revision"] == P.REVISION


def test_inputs_unchanged():
    man = {}
    v3 = P.ROOT / "versions" / "V3_prompt_dataset"
    for line in (v3 / "MANIFEST_V3.sha256").read_text().splitlines():
        h, p = line.split(None, 1)
        man[p.strip()] = h
    for name in ("pressure_prompts.jsonl", "controls.jsonl"):
        assert hashlib.sha256((v3 / "prompts" / name).read_bytes()).hexdigest() == man[f"./prompts/{name}"]
