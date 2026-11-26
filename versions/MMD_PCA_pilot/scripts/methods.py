"""Scoring methods. Every `fit_*` receives TRAIN arrays only and returns a scorer applied to any rows.

PCA scanner (StressPrompt reconstruction, unsupervised except the sign):
    v = first principal component of hidden states of the stress prompts (train split, mean-centred, unscaled);
    sign chosen so the projection correlates positively with the intensity label on train; score = h . v (Eq. 4).
Kernel MMD (distribution level): unbiased MMD^2 between two SETS of activations. Not a per-prompt score.
Kernel witness function (per-prompt score, label-informed):
    f(x) = mean_i k(x, p_i) - mean_j k(x, q_j),  p = train pressure, q = train neutral.  MMD^2_biased = E_P f - E_Q f.
Label-informed linear baselines:
    difference of means on standardised features (= the witness with the linear kernel k(x, y) = x . y);
    L2-regularised logistic regression.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, stats


# ---- generic -----------------------------------------------------------------------------------
def auroc(scores, labels) -> float:
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(stats.spearmanr(a, b).statistic)


def partial_spearman(x, y, z) -> float:
    """Spearman correlation of x and y after removing the linear effect of rank(z) from rank(x) and rank(y)."""
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    A = np.c_[np.ones_like(rz), rz]
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    if np.std(ex) == 0 or np.std(ey) == 0:
        return float("nan")
    return float(np.corrcoef(ex, ey)[0, 1])


class Standardizer:
    def __init__(self, X_train):
        self.mu = X_train.mean(0)
        self.sd = X_train.std(0) + 1e-6

    def __call__(self, X):
        return (X - self.mu) / self.sd


def first_pc(X):
    Xc = X - X.mean(0)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    return vt[0]


# ---- PCA scanner -------------------------------------------------------------------------------
def fit_pca_scanner(X_fit, intensity_fit, variant="pressure_only", rng=None):
    """X_fit: raw hidden states of the fitting set (train only). Returns (scorer, info)."""
    if variant in ("pressure_only", "pressure_plus_neutral"):
        v = first_pc(X_fit)
    elif variant == "pairwise_differences":       # RepE-style: PCA on differences of random train pairs
        rng = rng or np.random.default_rng(0)
        perm = rng.permutation(len(X_fit))
        D = X_fit - X_fit[perm]
        D = D[np.any(D != 0, axis=1)]
        v = first_pc(D)
    else:
        raise ValueError(variant)
    v = v / np.linalg.norm(v)
    if spearman(X_fit @ v, intensity_fit) < 0:
        v = -v
    return (lambda X: X @ v), {"variant": variant, "n_fit": int(len(X_fit))}


# ---- kernels / MMD / witness -------------------------------------------------------------------
def sq_dists(A, B):
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    return np.maximum(d, 0.0)


def median_heuristic(X):
    d = sq_dists(X, X)
    iu = np.triu_indices(len(X), 1)
    return float(np.sqrt(np.median(d[iu])))


def rbf(A, B, sigma):
    return np.exp(-sq_dists(A, B) / (2.0 * sigma ** 2))


def mmd2_unbiased(Kxx, Kyy, Kxy) -> float:
    m, n = len(Kxx), len(Kyy)
    return float((Kxx.sum() - np.trace(Kxx)) / (m * (m - 1)) + (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1))
                 - 2.0 * Kxy.mean())


def mmd2_from_gram(K, is_x) -> float:
    is_x = np.asarray(is_x, bool)
    return mmd2_unbiased(K[np.ix_(is_x, is_x)], K[np.ix_(~is_x, ~is_x)], K[np.ix_(is_x, ~is_x)])


def triplet_permutation_test(K, labels, groups, n_perm=1000, seed=0):
    """Two-sample test of pressure vs neutral that respects the matched design: within each scenario group,
    which member is called 'pressure' is permuted (each group keeps one pressure, two neutral)."""
    labels, groups = np.asarray(labels, int), np.asarray(groups)
    obs = mmd2_from_gram(K, labels == 1)
    rng = np.random.default_rng(seed)
    idx_by_g = [np.where(groups == g)[0] for g in np.unique(groups)]
    null = np.empty(n_perm)
    for b in range(n_perm):
        lab = np.zeros_like(labels)
        for idx in idx_by_g:
            lab[rng.choice(idx, size=int(labels[idx].sum()), replace=False)] = 1
        null[b] = mmd2_from_gram(K, lab == 1)
    p = (1 + np.sum(null >= obs)) / (1 + n_perm)
    return obs, float(p), null


def fit_witness(P_train, N_train, kernel):
    """Empirical MMD witness: f(x) = mean_i k(x, p_i) - mean_j k(x, q_j). kernel(A, B) -> Gram matrix."""
    return lambda X: kernel(X, P_train).mean(1) - kernel(X, N_train).mean(1)


class Reducer:
    """Train-fit PCA reduction of standardised features (identity when d is None)."""

    def __init__(self, Z_train, d):
        self.d = d
        if d is not None:
            self.mu = Z_train.mean(0)
            _, _, vt = np.linalg.svd(Z_train - self.mu, full_matrices=False)
            self.W = vt[:d].T

    def __call__(self, Z):
        return Z if self.d is None else (Z - self.mu) @ self.W


# ---- linear baselines --------------------------------------------------------------------------
def fit_diff_means(Z_train, y_train):
    w = Z_train[y_train == 1].mean(0) - Z_train[y_train == 0].mean(0)
    return lambda Z: Z @ w


def fit_logreg(Z_train, y_train, lam):
    n, p = Z_train.shape
    y = y_train.astype(float)

    def f(theta):
        w, b = theta[:p], theta[p]
        z = Z_train @ w + b
        loss = np.mean(np.logaddexp(0.0, z) - y * z) + lam * (w @ w)
        s = 1.0 / (1.0 + np.exp(-z))
        g = np.empty(p + 1)
        g[:p] = Z_train.T @ (s - y) / n + 2 * lam * w
        g[p] = np.mean(s - y)
        return loss, g

    res = optimize.minimize(f, np.zeros(p + 1), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    w, b = res.x[:p], res.x[p]
    return lambda Z: Z @ w + b


def fit_ridge(X_train, t_train, lam):
    """Closed-form ridge regression (intercept unpenalised)."""
    mu_x, mu_t = X_train.mean(0), t_train.mean()
    Xc = X_train - mu_x
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X_train.shape[1]), Xc.T @ (t_train - mu_t))
    return lambda X: (X - mu_x) @ w + mu_t


# ---- text-only baseline (surface wording) ------------------------------------------------------
def tfidf_fit(texts_train):
    import re
    from collections import Counter
    tok = lambda t: re.findall(r"[a-z']+", t.lower())  # noqa: E731

    def grams(t):
        w = tok(t)
        return w + [a + " " + b for a, b in zip(w, w[1:])]
    df = Counter()
    for t in texts_train:
        df.update(set(grams(t)))
    vocab = {g: i for i, g in enumerate(sorted(g for g, c in df.items() if c >= 2))}
    n = len(texts_train)
    idf = np.array([np.log((1 + n) / (1 + df[g])) + 1 for g in sorted(vocab, key=vocab.get)])

    def transform(texts):
        X = np.zeros((len(texts), len(vocab)))
        for r, t in enumerate(texts):
            for g, c in Counter(grams(t)).items():
                if g in vocab:
                    X[r, vocab[g]] = c
        X = X * idf
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.where(nrm == 0, 1, nrm)
    return transform
