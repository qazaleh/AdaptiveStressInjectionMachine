"""The unchanged StressPrompt PCA scanner (Shen et al., AAAI 2025, Eqs. 2-4) and the benchmark metrics.

    Eq. 2  H(S_i) = { h = f(s) | s in S_i }        -> final-token hidden states of the pressure prompts
    Eq. 3  v = PCA(H(S_i), i = 1..10)_1            -> first principal component, per transformer layer
    Eq. 4  sigma = h . v                           -> raw (uncentred) dot product with the raw hidden state

Analysis-venv code (numpy / scipy / scikit-learn); no model inference here.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA

import bconfig as C


# ============================================================================================ activations
def load_activations(items: pd.DataFrame):
    """Assemble the (N, 37, 2048) float16 array in items order from verified pilot rows + extraction shards."""
    pos = {t: i for i, t in enumerate(items.text_id)}
    H = np.empty((len(items), len(C.HIDDEN_STATE_INDICES), C.HIDDEN), np.float16)
    filled = np.zeros(len(items), int)
    ref = pd.DataFrame({"text_id": items.text_id, "activation_file": "", "activation_row": -1,
                        "activation_source": "", "n_tokens_rendered": np.nan, "final_token_index": np.nan})
    ver = json.loads((C.WORK / "pilot_reuse_verification.json").read_text())
    Hp = np.load(C.PILOT_NPY, mmap_mode="r")
    pilot_rel = str(C.PILOT_NPY.relative_to(C.ROOT))
    for st in ver["rows"]:
        if st["status"] == "verified":
            i = pos[st["text_id"]]
            H[i] = Hp[st["pilot_row"]]
            filled[i] += 1
            ref.loc[i, ["activation_file", "activation_row", "activation_source"]] = \
                [pilot_rel, st["pilot_row"], "reused_mmd_pca_pilot_verified"]
    import hashlib
    for meta_p in sorted(C.ACT.glob("shard_*.json")):
        m = json.loads(meta_p.read_text())
        A = np.load(meta_p.with_suffix(".npy"))
        if hashlib.sha256(np.ascontiguousarray(A).tobytes()).hexdigest() != m["sha256"]:
            raise ValueError(f"checksum mismatch in {meta_p.name}")
        rel = str(meta_p.with_suffix(".npy").relative_to(C.BENCH))
        for j, t in enumerate(m["text_ids"]):
            i = pos[t]
            H[i] = A[j]
            filled[i] += 1
            ref.loc[i, ["activation_file", "activation_row", "activation_source",
                        "n_tokens_rendered", "final_token_index"]] = \
                [rel, j, "extracted_" + ("smoke" if m["name"] == "smoke" else "full_run"),
                 m["n_tokens"][j], m["final_token_index"][j]]
    if not (filled == 1).all():
        raise ValueError(f"activation coverage error: missing={int((filled == 0).sum())} "
                         f"duplicate={int((filled > 1).sum())}")
    return H, ref


# ============================================================================================ scanner
def fit_scanner(X) -> dict:
    """Eq. 3 for one layer. X: (n_pressure, 2048) hidden states of the permitted pressure prompts only.

    Ordinary centred PCA with exactly one component (sklearn, fixed settings). No standardisation, no sample
    normalisation, no labels. Sign: the coordinate of v with the largest |value| is made positive
    (reproducibility convention, not from the paper; uses no labels and no evaluation data).
    """
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] != C.HIDDEN:
        raise ValueError(f"PCA input must be (n, {C.HIDDEN}); got {X.shape}")
    Xd = X.astype(np.float64)
    total_var = float(Xd.var(axis=0, ddof=1).sum())
    scale = float((Xd ** 2).sum(axis=1).mean())
    base = {"n_fit": int(X.shape[0]), "total_variance": total_var}
    if not np.isfinite(total_var) or total_var <= C.ZERO_VARIANCE_TOL * max(scale, 1e-300):
        return {**base, "defined": False, "reason": "zero or effectively zero variance across fit prompts",
                "v": np.full(C.HIDDEN, np.nan, np.float32), "evr": np.nan, "explained_variance": np.nan,
                "singular_value": np.nan, "mean": X.mean(0), "sign_anchor_dim": -1, "flipped": False}
    p = PCA(**C.PCA_KW).fit(X)
    v = p.components_[0].astype(np.float32).copy()
    j = int(np.argmax(np.abs(v)))
    flipped = bool(v[j] < 0)
    if flipped:
        v = -v
    return {**base, "defined": True, "v": v, "evr": float(p.explained_variance_ratio_[0]),
            "explained_variance": float(p.explained_variance_[0]), "singular_value": float(p.singular_values_[0]),
            "mean": p.mean_.astype(np.float32), "sign_anchor_dim": j, "flipped": flipped}


def paper_score(Hl, v) -> np.ndarray:
    """Eq. 4: sigma = h . v with the RAW hidden state h (not h - mean, i.e. not PCA.transform)."""
    return np.asarray(Hl, dtype=np.float32).astype(np.float64) @ np.asarray(v, dtype=np.float32).astype(np.float64)


def fit_model(H, fit_rows) -> list[dict]:
    """Fit Eq. 3 independently at every hidden-state index 0..36 (index 0 = embedding output)."""
    return [fit_scanner(H[fit_rows, L]) for L in C.HIDDEN_STATE_INDICES]


def score_model(H, fits, rows=None) -> np.ndarray:
    """(n_rows, 36) Eq. 4 scores for transformer layers 1..36."""
    rows = np.arange(H.shape[0]) if rows is None else rows
    out = np.full((len(rows), len(C.TRANSFORMER_LAYERS)), np.nan)
    for k, L in enumerate(C.TRANSFORMER_LAYERS):
        if fits[L]["defined"]:
            out[:, k] = paper_score(H[rows, L], fits[L]["v"])
    return out


# ============================================================================================ metrics
def _rank_cols(S):
    return rankdata(S, axis=0)


def spearman_cols(S, y) -> np.ndarray:
    """Spearman rho of every column of S with y (average ranks for ties). NaN if a column or y is constant."""
    S = np.asarray(S, float)
    if S.ndim == 1:
        S = S[:, None]
    y = np.asarray(y, float)
    ry = rankdata(y)
    ry = ry - ry.mean()
    R = _rank_cols(S)
    R = R - R.mean(0)
    den = np.sqrt((R ** 2).sum(0) * (ry ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = (R * ry[:, None]).sum(0) / den
    rho[~np.isfinite(rho)] = np.nan
    return rho


def auroc(scores, labels) -> float:
    s, lab = np.asarray(scores, float), np.asarray(labels, int)
    pos, neg = s[lab == 1], s[lab == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def cluster_bootstrap_spearman(S, y, clusters, n_boot=C.N_BOOT, seed=C.BOOT_SEED, return_draws=False):
    """Percentile 95% CI for Spearman rho per column, resampling whole clusters with replacement.

    A replicate whose resampled labels are constant (or whose scores are constant) is invalid: it is left as
    NaN and excluded; the number of valid replicates is reported. Invalid replicates are never set to zero.
    """
    S = np.asarray(S, float)
    if S.ndim == 1:
        S = S[:, None]
    y = np.asarray(y, float)
    uniq, inv = np.unique(np.asarray(clusters), return_inverse=True)
    members = [np.where(inv == c)[0] for c in range(len(uniq))]
    rng = np.random.default_rng(seed)
    draws = np.full((n_boot, S.shape[1]), np.nan)
    picks = []
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        rows = np.concatenate([members[c] for c in pick])
        if return_draws:
            picks.append(pick)
        if np.unique(y[rows]).size < 2:
            continue
        draws[b] = spearman_cols(S[rows], y[rows])
    valid = np.isfinite(draws)
    n_valid = valid.sum(0)
    lo = np.array([np.percentile(draws[valid[:, k], k], 2.5) if n_valid[k] else np.nan for k in range(S.shape[1])])
    hi = np.array([np.percentile(draws[valid[:, k], k], 97.5) if n_valid[k] else np.nan for k in range(S.shape[1])])
    out = {"lo": lo, "hi": hi, "n_valid": n_valid, "n_clusters": len(uniq)}
    if return_draws:
        out.update(draws=draws, picks=picks, members=members)
    return out


def select_layer(val_abs_rho, layers=C.TRANSFORMER_LAYERS) -> int:
    """Highest |rho| on the validation pressure set; ties -> smaller layer number."""
    a = np.asarray(val_abs_rho, float)
    if not np.isfinite(a).any():
        raise ValueError("no finite validation correlation")
    best = np.nanmax(a)
    return int(min(L for L, x in zip(layers, a) if x == best))


def level_stats(scores, labels, levels):
    out = {}
    for lv in levels:
        s = scores[labels == lv]
        out[f"n_lvl{lv}"] = int(len(s))
        out[f"mean_lvl{lv}"] = float(s.mean()) if len(s) else np.nan
        out[f"sd_lvl{lv}"] = float(s.std(ddof=1)) if len(s) > 1 else np.nan
    return out
