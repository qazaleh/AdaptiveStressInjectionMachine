"""Agreement and distribution statistics (numpy/scipy only)."""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy import stats as ss


def _arr(x):
    return np.asarray(list(x), dtype=float)


def exact(a, b) -> float:
    a, b = list(a), list(b)
    return sum(x == y for x, y in zip(a, b)) / len(a) if a else float("nan")


def within(a, b, k=1) -> float:
    a, b = _arr(a), _arr(b)
    return float(np.mean(np.abs(a - b) <= k)) if len(a) else float("nan")


def mae(a, b) -> float:
    a, b = _arr(a), _arr(b)
    return float(np.mean(np.abs(a - b))) if len(a) else float("nan")


def bias(pred, ref) -> float:
    """mean(pred - ref)"""
    a, b = _arr(pred), _arr(ref)
    return float(np.mean(a - b)) if len(a) else float("nan")


def spearman(a, b) -> dict:
    a, b = _arr(a), _arr(b)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return {"rho": float("nan"), "p": float("nan"), "n": int(len(a))}
    r = ss.spearmanr(a, b)
    return {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(len(a))}


def pearson(a, b) -> float:
    a, b = _arr(a), _arr(b)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def weighted_kappa(a, b, k=10, weights="quadratic") -> float:
    """Cohen's weighted kappa on ordinal categories 1..k."""
    a = np.asarray(list(a), dtype=int) - 1
    b = np.asarray(list(b), dtype=int) - 1
    if len(a) == 0:
        return float("nan")
    O = np.zeros((k, k))
    for i, j in zip(a, b):
        O[i, j] += 1
    O /= O.sum()
    Eexp = np.outer(O.sum(1), O.sum(0))
    idx = np.arange(k)
    d = np.abs(idx[:, None] - idx[None, :]).astype(float)
    W = d ** 2 if weights == "quadratic" else d
    den = (W * Eexp).sum()
    return float(1 - (W * O).sum() / den) if den else float("nan")


def cohen_kappa(a, b) -> float:
    a, b = list(a), list(b)
    if not a:
        return float("nan")
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labels) / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def bootstrap_ci(fn, a, b, n=1000, seed=0, alpha=0.05):
    a, b = _arr(a), _arr(b)
    if len(a) < 3:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        v = fn(a[i], b[i])
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return [float("nan"), float("nan")]
    return [float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))]


def describe(x) -> dict:
    x = _arr(x)
    if not len(x):
        return {"n": 0}
    c = Counter(int(v) for v in x)
    top2 = max((c.get(s, 0) + c.get(s + 1, 0)) for s in range(1, 10)) / len(x)
    return {"n": int(len(x)), "mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "median": float(np.median(x)), "min": int(x.min()), "max": int(x.max()),
            "distinct": len(c), "share_in_densest_two_adjacent_scores": float(top2),
            "counts": {str(s): c.get(s, 0) for s in range(1, 11)}}


def confusion(a, b, labels_a, labels_b) -> dict:
    m = {la: {lb: 0 for lb in labels_b} for la in labels_a}
    for x, y in zip(a, b):
        if x in m and y in m[x]:
            m[x][y] += 1
    return m


def wilcoxon_p(diffs) -> float:
    d = _arr(diffs)
    d = d[d != 0]
    if len(d) < 10:
        return float("nan")
    return float(ss.wilcoxon(d).pvalue)
