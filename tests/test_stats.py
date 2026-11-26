import numpy as np

from asim import stats as S


def test_holm_bh_known_values():
    p = [0.01, 0.04, 0.03, 0.005]
    assert np.allclose(S.holm(p), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(S.bh(p), [0.02, 0.04, 0.04, 0.02])


def test_signflip_null_and_effect():
    rng = np.random.default_rng(1)
    assert S.signflip_test(rng.normal(0, 1, 300), n_perm=4000) > 0.01
    assert S.signflip_test(rng.normal(0.4, 1, 300), n_perm=4000) < 0.001
    assert S.signflip_test(np.zeros(50)) == 1.0


def test_bootstrap_ci_coverage():
    rng = np.random.default_rng(2)
    cover = 0
    for s in range(200):
        x = rng.normal(0.3, 1, 100)
        _, lo, hi = S.bootstrap_mean_ci(x, n_boot=800, seed=s)
        cover += lo <= 0.3 <= hi
    assert 0.88 <= cover / 200 <= 0.99


def test_mcnemar():
    assert S.mcnemar_exact(0, 0) == 1.0
    assert S.mcnemar_exact(20, 2) < 0.001


def test_dose_response_shapes():
    rng = np.random.default_rng(3)
    lv = np.arange(1, 11)
    inv_u = -0.01 * (lv - 5.5) ** 2 + 0.05
    Y = inv_u + rng.normal(0, 0.05, (400, 10))
    r = S.dose_response(lv, Y, n_boot=500)
    assert r["inverted_u_supported"] and 4 < r["vertex"] < 7
    Y0 = rng.normal(0, 0.05, (400, 10))
    r0 = S.dose_response(lv, Y0, n_boot=500)
    assert not r0["inverted_u_supported"] and not r0["monotonic_decrease_supported"]
    Yd = -0.01 * lv + rng.normal(0, 0.05, (400, 10))
    assert S.dose_response(lv, Yd, n_boot=500)["monotonic_decrease_supported"]
