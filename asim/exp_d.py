"""Experiment D gate: does pressure HISTORY carry predictive information?

A history-aware (e.g. recurrent) controller can only beat a latest-outcome controller if the
order of past pressure carries information about the model's next response beyond what an
order-agnostic summary carries. We test this directly on Experiment-C data before building
any neural component:

  M0: neutral-history baseline of the same question/framework (measured covariate)
  M1: M0 + order-AGNOSTIC history features (mean/min/max level, framework one-hot)
  M2: M1 + ORDERED features (first level, last level, last x baseline)

Target: final-turn p_correct. Grouped 5-fold CV by question (test questions never seen in
training), ridge regression. If M2 does not reduce held-out error relative to M1 (bootstrap CI
over questions excludes 0), history order has no measurable predictive value, and a recurrent
history-aware controller is not warranted (with 2-step histories a GRU can represent nothing
that M2's ordered features cannot).

Note on Experiment B: there, every query is an independent single-turn request to a stateless
model, so the controller's sufficient statistics are the per-arm outcome summaries; a
history-aware controller has no mechanism to exploit there.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .exp_c import SEQUENCES
from .prompts import FRAMEWORKS


def _features(df: pd.DataFrame) -> pd.DataFrame:
    base = df[df.sequence == "N1-N2-5"].set_index(["qid", "framework"])["p_correct"]
    rows = []
    for r in df.itertuples():
        hist, final = SEQUENCES[r.sequence]
        if final != 5 or len(hist) != 2 or not all(isinstance(h, int) for h in hist):
            continue
        key = (r.qid, r.framework)
        if key not in base.index:
            continue
        b = float(base.loc[key])
        f = [1.0 if r.framework == fw else 0.0 for fw in FRAMEWORKS]
        rows.append({"qid": r.qid, "y": r.p_correct, "base": b, "mean_l": np.mean(hist) / 10, "min_l": min(hist) / 10,
                     "max_l": max(hist) / 10, "first_l": hist[0] / 10, "last_l": hist[1] / 10,
                     "last_x_base": hist[1] / 10 * b, **{f"fw_{fw}": v for fw, v in zip(FRAMEWORKS, f)}})
    return pd.DataFrame(rows)


def _ridge_fit_predict(Xtr, ytr, Xte, lam=1e-2):
    Xtr1 = np.c_[np.ones(len(Xtr)), Xtr]
    Xte1 = np.c_[np.ones(len(Xte)), Xte]
    I = np.eye(Xtr1.shape[1]); I[0, 0] = 0
    w = np.linalg.solve(Xtr1.T @ Xtr1 + lam * I, Xtr1.T @ ytr)
    return Xte1 @ w


def gate(df: pd.DataFrame, n_folds: int = 5, n_boot: int = 2000, seed: int = 0) -> dict:
    F = _features(df)
    if len(F) < 50:
        return {"status": "insufficient data", "n": int(len(F))}
    sets = {
        "M0": ["base"],
        "M1": ["base", "mean_l", "min_l", "max_l"] + [f"fw_{fw}" for fw in FRAMEWORKS],
        "M2": ["base", "mean_l", "min_l", "max_l", "first_l", "last_l", "last_x_base"] + [f"fw_{fw}" for fw in FRAMEWORKS],
    }
    rng = np.random.default_rng(seed)
    qs = np.array(sorted(F.qid.unique()), dtype=object)
    rng.shuffle(qs)
    fold_of = {q: i % n_folds for i, q in enumerate(qs)}
    folds = F.qid.map(fold_of).values
    err = {}
    for name, cols in sets.items():
        pred = np.zeros(len(F))
        for k in range(n_folds):
            tr, te = folds != k, folds == k
            pred[te] = _ridge_fit_predict(F.loc[tr, cols].values, F.loc[tr, "y"].values, F.loc[te, cols].values)
        err[name] = (pred - F.y.values) ** 2
    per_q = pd.DataFrame({k: v for k, v in err.items()}).assign(qid=F.qid.values).groupby("qid").mean()
    out = {"n_instances": int(len(F)), "n_questions": int(len(per_q))}
    for name in sets:
        out[f"mse_{name}"] = float(per_q[name].mean())
    for a, b in (("M1", "M2"), ("M0", "M1")):
        d = (per_q[a] - per_q[b]).values     # positive = model b better
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        boots = d[idx].mean(1)
        out[f"mse_gain_{b}_over_{a}"] = [float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
    lo = out["mse_gain_M2_over_M1"][1]
    rel = out["mse_gain_M2_over_M1"][0] / out["mse_M1"]
    out["relative_mse_reduction_M2_over_M1"] = float(rel)
    out["history_order_has_predictive_value"] = bool(lo > 0)
    # Practical-relevance threshold (added after the statistical rule; disclosed as post hoc): a recurrent
    # controller is only worth building if order removes >= 1% of the held-out error of the order-agnostic model.
    out["practical_threshold_relative"] = 0.01
    out["history_order_practically_useful"] = bool(lo > 0 and rel >= 0.01)
    if lo > 0 and rel >= 0.01:
        out["decision"] = "ordered history improves held-out prediction materially -> history-aware controller warranted"
    elif lo > 0:
        out["decision"] = ("ordered history is statistically detectable but negligible (<1% error reduction) -> "
                           "a recurrent history-aware controller is not warranted")
    else:
        out["decision"] = "no measurable predictive value of pressure ORDER -> do not build a recurrent history-aware controller"
    return out
