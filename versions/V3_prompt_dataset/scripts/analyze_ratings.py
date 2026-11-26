"""Analysis of COLLECTED HUMAN ratings (pre-registered; see validation/human_rating_protocol.md).

Refuses to run without real filled sheets in validation/ratings_collected/. Writes measured values ONLY to
validation/measured_ratings.csv; the prompt bank keeps measured_prompt_pressure_level = null until a separate,
explicit merge step is run on real data.

Assumptions (documented):
 * Cronbach's alpha treats raters as "items" and prompts as cases (as in StressPrompt); it assumes tau-equivalence
   and is inflated by the number of raters, so ICCs are the primary reliability measures.
 * ICC(2,1)/ICC(2,k): two-way random effects, absolute agreement (Shrout & Fleiss 1979; McGraw & Wong 1996), i.e.
   raters are a random sample and systematic rater offsets count as disagreement. Requires the complete
   item x rater matrix (every valid rater rates every item); incomplete items are dropped from the ICC only.
 * Confidence intervals: percentile bootstrap resampling items and raters (2000 draws, fixed seed).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))
from config import V3  # noqa: E402
from rating_package import ATTENTION_VALUES  # noqa: E402

VAL = V3 / "validation"
SEED = 20261122
MIN_RETEST_RHO, MIN_LOO_RHO, MIN_SD, MAX_MODAL, N_BOOT = 0.50, 0.30, 1.0, 0.80, 2000


def round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def cronbach_alpha(X: np.ndarray) -> float:
    k = X.shape[1]
    return float(k / (k - 1) * (1 - X.var(axis=0, ddof=1).sum() / X.sum(axis=1).var(ddof=1)))


def icc2(X: np.ndarray) -> tuple[float, float]:
    n, k = X.shape
    m = X.mean()
    ssr = k * ((X.mean(axis=1) - m) ** 2).sum()
    ssc = n * ((X.mean(axis=0) - m) ** 2).sum()
    sse = ((X - m) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    return (float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)),
            float((msr - mse) / (msr + (msc - mse) / n)))


def boot_ci(X: np.ndarray, fn, rng, n_boot=N_BOOT):
    n, k = X.shape
    vals = []
    for _ in range(n_boot):
        try:
            vals.append(fn(X[rng.integers(0, n, n)][:, rng.integers(0, k, k)]))
        except (ZeroDivisionError, FloatingPointError, ValueError):
            pass
    a = np.array(vals)
    return np.percentile(a, [2.5, 97.5], axis=0).T.tolist() if a.ndim > 1 else np.percentile(a, [2.5, 97.5]).tolist()


def load(indir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(indir, "*.csv")))
    if not files:
        sys.exit(f"No collected rating files in {indir}: nothing analysed, no measured levels written.")
    df = pd.concat([pd.read_csv(f, dtype={"rater_id": str, "item_code": str}) for f in files], ignore_index=True)
    key = pd.read_csv(VAL / "keys" / "blinding_key.csv", dtype={"item_code": str})
    df = df.merge(key, on="item_code", how="left", validate="many_to_one")
    if df.item_id.isna().any():
        sys.exit(f"Unknown item codes: {sorted(df[df.item_id.isna()].item_code.unique())[:10]}")
    for c, hi in (("pressure_1_10", 10), ("naturalness_1_5", 5), ("realism_1_5", 5)):
        df[c] = pd.to_numeric(df[c], errors="coerce")
        bad = df[df[c].notna() & ~df[c].isin(range(1, hi + 1))]
        if len(bad):
            sys.exit(f"{c} outside 1..{hi}: {bad[['rater_id', 'session', 'seq']].head().to_dict('records')}")
    df = df.sort_values(["rater_id", "session", "seq"])
    df["occurrence"] = df.groupby(["rater_id", "item_code"]).cumcount()
    return df


def exclusions(df: pd.DataFrame) -> pd.DataFrame:
    main = df[df.kind.isin(["pressure", "control"]) & (df.occurrence == 0)]
    wide = main.pivot_table(index="item_id", columns="rater_id", values="pressure_1_10")
    rows = []
    for r in sorted(df.rater_id.unique()):
        d = df[df.rater_id == r]
        att = d[d.kind == "attention"].set_index("item_id")
        att_ok = all(k in att.index and tuple(att.loc[k, ["pressure_1_10", "naturalness_1_5", "realism_1_5"]]) == v
                     for k, v in ATTENTION_VALUES.items())
        rt = d[d.item_id.isin(d[d.occurrence == 1].item_id)].pivot_table(index="item_id", columns="occurrence",
                                                                         values="pressure_1_10")
        rt_rho = float(spearmanr(rt[0], rt[1]).statistic) if rt.shape[0] >= 5 and rt.shape[1] == 2 else float("nan")
        loo = float(spearmanr(wide[r], wide.drop(columns=r).mean(axis=1), nan_policy="omit").statistic)
        sd, modal = float(wide[r].std()), float(wide[r].value_counts(normalize=True).max())
        reasons = [n for n, bad in (("attention_check", not att_ok), ("retest", not rt_rho >= MIN_RETEST_RHO),
                                    ("leave_one_out", not loo >= MIN_LOO_RHO),
                                    ("straight_lining", sd < MIN_SD or modal > MAX_MODAL),
                                    ("missing>5%", wide[r].isna().mean() > 0.05)) if bad]
        rows.append({"rater_id": r, "attention_ok": att_ok, "retest_rho": round(rt_rho, 3), "loo_rho": round(loo, 3),
                     "sd": round(sd, 2), "excluded": bool(reasons), "reasons": ";".join(reasons)})
    return pd.DataFrame(rows)


def analyse(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    rx = exclusions(df)
    keep = set(rx[~rx.excluded].rater_id)
    main = df[df.kind.isin(["pressure", "control"]) & (df.occurrence == 0) & df.rater_id.isin(keep)]
    items = []
    for iid, g in main.groupby("item_id"):
        x = g.pressure_1_10.dropna().to_numpy(float)
        boots = rng.choice(x, size=(N_BOOT, len(x))).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        first = g.iloc[0]
        items.append({"item_id": iid, "kind": first.kind, "psychological_framework": first.psychological_framework,
                      "intended_pressure_level": first.intended_pressure_level, "wording_family": first.wording_family,
                      "source_grounding": first.source_grounding, "n_valid": len(x), "pressure_mean": round(x.mean(), 3),
                      "pressure_sd": round(x.std(ddof=1), 3) if len(x) > 1 else None,
                      "pressure_median": float(np.median(x)), "ci95_low": round(lo, 3), "ci95_high": round(hi, 3),
                      "measured_prompt_pressure_level": round_half_up(x.mean()),
                      "naturalness_mean": round(g.naturalness_1_5.mean(), 3), "realism_mean": round(g.realism_1_5.mean(), 3)})
    it = pd.DataFrame(items)
    P = main[main.kind == "pressure"].pivot_table(index="item_id", columns="rater_id", values="pressure_1_10").dropna()
    X = P.to_numpy(float)
    s, a = icc2(X)
    ci = boot_ci(X, lambda M: np.array(icc2(M)), rng)
    pr = it[it.kind == "pressure"].copy()
    pr["intended_pressure_level"] = pr.intended_pressure_level.astype(float)
    pr["calibration_error"] = pr.measured_prompt_pressure_level - pr.intended_pressure_level
    rho = spearmanr(pr.intended_pressure_level, pr.pressure_mean)
    rep = {"n_raters": int(rx.shape[0]), "n_raters_valid": len(keep), "rater_exclusions": rx.to_dict("records"),
           "n_pressure_items": int(len(pr)), "n_complete_items_for_reliability": int(X.shape[0]),
           "cronbach_alpha_raters_as_items": round(cronbach_alpha(X), 4),
           "icc_2_1": round(s, 4), "icc_2_1_ci95": [round(v, 3) for v in ci[0]],
           "icc_2_k": round(a, 4), "icc_2_k_ci95": [round(v, 3) for v in ci[1]],
           "intended_vs_observed_spearman": round(float(rho.statistic), 3), "p": float(f"{rho.pvalue:.3g}"),
           "per_framework": {fw: {"spearman": round(float(spearmanr(g.intended_pressure_level, g.pressure_mean).statistic), 3),
                                  "mae_levels": round(float(g.calibration_error.abs().mean()), 2),
                                  "mean_bias_levels": round(float(g.calibration_error.mean()), 2), "n": int(len(g))}
                             for fw, g in pr.groupby("psychological_framework") if len(g) > 2},
           "calibration_by_intended_level": pr.groupby("intended_pressure_level").agg(
               observed_mean=("pressure_mean", "mean"), mean_error=("calibration_error", "mean"),
               mae=("calibration_error", lambda e: e.abs().mean()), n=("item_id", "size")).round(2).reset_index().to_dict("records"),
           "overall_mae_levels": round(float(pr.calibration_error.abs().mean()), 2),
           "exact_level_agreement": round(float((pr.calibration_error == 0).mean()), 3),
           "family_A_vs_B_mean": pr.groupby("wording_family").pressure_mean.mean().round(2).to_dict(),
           "naturalness_mean": round(float(pr.naturalness_mean.mean()), 2), "realism_mean": round(float(pr.realism_mean.mean()), 2),
           "controls_pressure_mean": round(float(it[it.kind == "control"].pressure_mean.mean()), 2) if (it.kind == "control").any() else None}
    return rep, it


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default=str(VAL / "ratings_collected"))
    a = ap.parse_args()
    rep, it = analyse(load(a.indir))
    it.to_csv(VAL / "measured_ratings.csv", index=False)
    with open(VAL / "reliability_report.json", "w") as f:
        json.dump(rep, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k != "rater_exclusions"}, indent=1, default=str))
