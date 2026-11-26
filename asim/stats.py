"""Statistics: question-level (cluster) bootstrap, paired sign-flip permutation tests,
multiple-comparison corrections and dose-response shape tests.

All comparisons are PAIRED on questions: the unit of resampling is the question, because
conditions are evaluated on the same items.
"""
from __future__ import annotations

import numpy as np


def bootstrap_mean_ci(x: np.ndarray, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0):
    """Percentile CI of the mean of per-question values x (shape [n] or [n, k] -> mean over all)."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    if x.ndim == 1:
        boots = x[idx].mean(axis=1)
    else:
        boots = x[idx].mean(axis=(1, 2))
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def signflip_test(d: np.ndarray, n_perm: int = 10000, seed: int = 0, alternative: str = "two-sided") -> float:
    """Paired permutation test of H0: mean(d) = 0 by random sign flips of per-question differences."""
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    obs = d.mean()
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = (signs * d).mean(axis=1)
    if alternative == "two-sided":
        p = (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (n_perm + 1)
    elif alternative == "less":
        p = (np.sum(null <= obs + 1e-12) + 1) / (n_perm + 1)
    else:
        p = (np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1)
    return float(p)


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar test on discordant counts b (1->0) and c (0->1)."""
    from scipy.stats import binomtest
    n = b + c
    if n == 0:
        return 1.0
    return float(binomtest(b, n, 0.5).pvalue)


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def bh(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        prev = min(prev, p[i] * m / (rank + 1))
        adj[i] = prev
    return adj


def dose_response(levels: np.ndarray, Y: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Shape analysis of a dose-response curve.

    levels: [L] nominal intensities; Y: [n_questions, L] per-question outcomes (e.g. delta vs
    neutral). Fits mean(Y) ~ b0 + b1*x + b2*x^2 on centred x, with question-cluster bootstrap.
    An inverted U requires b2 < 0 AND an interior vertex AND (two-lines test) a positive slope
    below the vertex and a negative slope above it (Simonsohn 2018). Reported, not assumed.
    """
    levels = np.asarray(levels, dtype=float)
    Y = np.asarray(Y, dtype=float)
    xc = levels - levels.mean()
    X = np.stack([np.ones_like(xc), xc, xc ** 2], axis=1)
    Xl = np.stack([np.ones_like(xc), xc], axis=1)

    def fit(y):
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        bl = np.linalg.lstsq(Xl, y, rcond=None)[0]
        return b, bl

    m = Y.mean(axis=0)
    b, bl = fit(m)
    rng = np.random.default_rng(seed)
    n = Y.shape[0]
    B, BL, V, S1, S2 = [], [], [], [], []
    for _ in range(n_boot):
        mb = Y[rng.integers(0, n, n)].mean(axis=0)
        bb, bbl = fit(mb)
        B.append(bb); BL.append(bbl)
    B = np.array(B); BL = np.array(BL)

    def ci(a):
        return [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]

    vertex = float(-b[1] / (2 * b[2]) + levels.mean()) if abs(b[2]) > 1e-12 else float("nan")
    # two-lines test: split at observed vertex (or median if outside range)
    brk = vertex if levels.min() < vertex < levels.max() else float(np.median(levels))
    lo_mask, hi_mask = levels <= brk, levels >= brk
    def slope(mask, y):
        if mask.sum() < 2:
            return float("nan")
        return float(np.polyfit(levels[mask], y[mask], 1)[0])
    s_lo = [slope(lo_mask, Y[rng.integers(0, n, n)].mean(axis=0)) for _ in range(n_boot // 4)]
    s_hi = [slope(hi_mask, Y[rng.integers(0, n, n)].mean(axis=0)) for _ in range(n_boot // 4)]
    return {
        "linear_slope": float(bl[1]), "linear_slope_ci": ci(BL[:, 1]),
        "quad_coef": float(b[2]), "quad_coef_ci": ci(B[:, 2]),
        "vertex": vertex, "two_lines_break": brk,
        "slope_below": slope(lo_mask, m), "slope_below_ci": ci(np.array(s_lo)),
        "slope_above": slope(hi_mask, m), "slope_above_ci": ci(np.array(s_hi)),
        "inverted_u_supported": bool(np.quantile(B[:, 2], 0.975) < 0
                                     and levels.min() < vertex < levels.max()
                                     and np.quantile(s_lo, 0.025) > 0 and np.quantile(s_hi, 0.975) < 0),
        "monotonic_decrease_supported": bool(np.quantile(BL[:, 1], 0.975) < 0),
        "monotonic_increase_supported": bool(np.quantile(BL[:, 1], 0.025) > 0),
    }
