"""Analyse collected HUMAN ratings (pre-registered pipeline; see validation/RATING_PROTOCOL.md).

Reproduces the StressPrompt statistics (per-prompt mean -> rounded level, SD, outlier check, Cronbach's alpha,
Friedman test, ICC(2)) and adds the pre-registered rater exclusions, per-item validation criteria, bootstrap CIs and
intended-vs-measured agreement. Writes measured values to validation/measured_ratings.csv -- the ONLY place measured
levels live. Refuses to run on an empty input directory: no ratings, no measured levels.

    .venv/bin/python versions/V2/tools/analyze_ratings.py --study study1
    .venv/bin/python versions/V2/tools/analyze_ratings.py --study study2       # V1 bank on the human scale
    .venv/bin/python versions/V2/tools/analyze_ratings.py --experts            # theory-fidelity judges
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
from scipy.stats import friedmanchisquare, kurtosis, skew, spearmanr

from common import V2, load_bank

VAL = V2 / "validation"
RNG_SEED = 20261121

# ---- pre-registered thresholds (do not change after seeing data; record any deviation in the report) ----
ATTENTION_VALUES = {"ATTN1": 3, "ATTN2": 8}
MIN_RETEST_RHO = 0.50          # within-session test-retest Spearman per rater
MIN_LOO_RHO = 0.30             # rater's Spearman with the mean of all other raters (main items)
MIN_RATER_SD = 1.0             # straight-lining
MAX_MODAL_SHARE = 0.80
MIN_VALID_RATERS = 18          # per item
MAX_CI_HALFWIDTH = 1.0         # 95% bootstrap CI of the item mean
MAX_ITEM_SD = 2.5
BIMODALITY_CUTOFF = 0.555      # Sarle's bimodality coefficient (uniform distribution = 0.555)
N_BOOT = 2000


def round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def cronbach_alpha(X: np.ndarray) -> float:
    """X: items (rows) x raters (columns); raters treated as 'test items', as in the paper."""
    k = X.shape[1]
    return float(k / (k - 1) * (1 - X.var(axis=0, ddof=1).sum() / X.sum(axis=1).var(ddof=1)))


def icc2(X: np.ndarray) -> tuple[float, float]:
    """Two-way random effects, absolute agreement (Shrout & Fleiss ICC(2,1) and ICC(2,k)). X: n targets x k raters."""
    n, k = X.shape
    m = X.mean()
    ssr = k * ((X.mean(axis=1) - m) ** 2).sum()
    ssc = n * ((X.mean(axis=0) - m) ** 2).sum()
    sse = ((X - m) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    single = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    average = (msr - mse) / (msr + (msc - mse) / n)
    return float(single), float(average)


def icc_boot_ci(X: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT):
    """Percentile CI, resampling targets (items) and raters independently."""
    n, k = X.shape
    s, a = [], []
    for _ in range(n_boot):
        Xi = X[rng.integers(0, n, n)][:, rng.integers(0, k, k)]
        try:
            v = icc2(Xi)
            s.append(v[0]); a.append(v[1])
        except ZeroDivisionError:
            continue
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))], \
           [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def bimodality(x: np.ndarray) -> float:
    n = len(x)
    if n < 4 or np.std(x) == 0:
        return float("nan")
    g, kk = skew(x, bias=False), kurtosis(x, bias=False)
    return float((g ** 2 + 1) / (kk + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


def load_ratings(study: str, indir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(indir, "*.csv")))
    if not files:
        sys.exit(f"No collected rating files in {indir}. Nothing analysed; no measured levels written.")
    df = pd.concat([pd.read_csv(f, dtype={"rater_id": str, "item_code": str}) for f in files], ignore_index=True)
    key = pd.read_csv(VAL / "keys" / f"blinding_key_{study}.csv", dtype=str)
    df = df.merge(key[["item_code", "prompt_id", "block"]], on="item_code", how="left", validate="many_to_one")
    if df.prompt_id.isna().any():
        sys.exit(f"Unknown item codes: {sorted(df[df.prompt_id.isna()].item_code.unique())}")
    df["rating"] = pd.to_numeric(df["rating_1_to_10"], errors="coerce")
    bad = df[df.rating.notna() & ~df.rating.isin(range(1, 11))]
    if len(bad):
        sys.exit(f"Ratings outside 1..10:\n{bad[['rater_id', 'seq', 'rating_1_to_10']]}")
    # the sheet appends retest items after the main block: first occurrence = main, second = retest
    df = df.sort_values(["rater_id", "seq"])
    df["occurrence"] = df.groupby(["rater_id", "item_code"]).cumcount()
    return df


def rater_exclusions(df: pd.DataFrame) -> pd.DataFrame:
    main = df[df.block.isin(["main", "anchor"]) & (df.occurrence == 0)]
    wide = main.pivot_table(index="prompt_id", columns="rater_id", values="rating")
    rows = []
    for r in sorted(df.rater_id.unique()):
        d = df[df.rater_id == r]
        att = d[d.block == "attention"].set_index("prompt_id").rating
        att_ok = all(att.get(k) == v for k, v in ATTENTION_VALUES.items())
        rt = d[d.prompt_id.isin(d[d.occurrence == 1].prompt_id)].pivot_table(index="prompt_id", columns="occurrence",
                                                                             values="rating")
        rt_rho = float(spearmanr(rt[0], rt[1]).statistic) if rt.shape[0] >= 4 and rt.shape[1] == 2 else float("nan")
        others = wide.drop(columns=r).mean(axis=1)
        loo = float(spearmanr(wide[r], others, nan_policy="omit").statistic)
        sd = float(wide[r].std())
        modal = float(wide[r].value_counts(normalize=True).max())
        missing = int(wide[r].isna().sum())
        reasons = []
        if not att_ok: reasons.append("attention_check")
        if not (rt_rho >= MIN_RETEST_RHO): reasons.append("retest")
        if not (loo >= MIN_LOO_RHO): reasons.append("leave_one_out")
        if sd < MIN_RATER_SD or modal > MAX_MODAL_SHARE: reasons.append("straight_lining")
        if missing > 0.05 * len(wide): reasons.append("missing>5%")
        rows.append({"rater_id": r, "attention_ok": att_ok, "retest_rho": round(rt_rho, 3), "loo_rho": round(loo, 3),
                     "sd": round(sd, 2), "modal_share": round(modal, 2), "missing": missing,
                     "excluded": bool(reasons), "reasons": ";".join(reasons)})
    return pd.DataFrame(rows)


def item_stats(main: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = []
    for pid, g in main.groupby("prompt_id"):
        x = g.rating.dropna().to_numpy(float)
        boots = rng.choice(x, size=(N_BOOT, len(x)), replace=True).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        q1, q3 = np.percentile(x, [25, 75])
        fence = (x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))
        xs = np.sort(x)
        cut = int(0.1 * len(xs))
        trimmed = xs[cut:len(xs) - cut].mean() if len(xs) > 2 * cut else xs.mean()
        mean = x.mean()
        b = bimodality(x)
        row = {"prompt_id": pid, "n_valid": len(x), "mean": round(mean, 3), "sd": round(x.std(ddof=1), 3),
               "median": float(np.median(x)), "ci95_low": round(lo, 3), "ci95_high": round(hi, 3),
               "measured_level": round_half_up(mean), "n_outlier_ratings": int(fence.sum()),
               "trimmed_mean_10pct": round(trimmed, 3), "level_if_trimmed": round_half_up(trimmed),
               "bimodality": round(b, 3)}
        crit = {"enough_raters": len(x) >= MIN_VALID_RATERS, "precise": (hi - lo) / 2 <= MAX_CI_HALFWIDTH,
                "sd_ok": row["sd"] <= MAX_ITEM_SD, "unimodal": not (b > BIMODALITY_CUTOFF),
                "robust_to_outliers": row["level_if_trimmed"] == row["measured_level"]}
        row.update({f"crit_{k}": v for k, v in crit.items()})
        row["validated"] = all(crit.values())
        out.append(row)
    return pd.DataFrame(out)


def analyse_study(study: str, indir: str) -> dict:
    rng = np.random.default_rng(RNG_SEED)
    df = load_ratings(study, indir)
    rx = rater_exclusions(df)
    keep = rx[~rx.excluded].rater_id
    main = df[df.block.isin(["main", "anchor"]) & (df.occurrence == 0) & df.rater_id.isin(keep)]
    items = item_stats(main, rng)
    X = main.pivot_table(index="prompt_id", columns="rater_id", values="rating").dropna()
    Xv = X.to_numpy(float)
    s, a = icc2(Xv)
    ci_s, ci_a = icc_boot_ci(Xv, rng)
    lvl = items.set_index("prompt_id").measured_level.reindex(X.index)
    by_level = pd.DataFrame(Xv, index=X.index).groupby(lvl.values).mean()  # level x rater means
    fr_lvl = friedmanchisquare(*by_level.to_numpy()) if len(by_level) >= 3 else None
    fr_item = friedmanchisquare(*Xv)
    n_r = Xv.shape[1]
    rep = {"study": study, "n_raters_total": int(rx.shape[0]), "n_raters_valid": int(len(keep)),
           "rater_exclusions": rx.to_dict(orient="records"), "n_items": int(items.shape[0]),
           "n_items_complete_for_reliability": int(Xv.shape[0]),
           "cronbach_alpha_raters_as_items": round(cronbach_alpha(Xv), 4),
           "icc_2_1": round(s, 4), "icc_2_1_ci95": [round(v, 3) for v in ci_s],
           "icc_2_k": round(a, 4), "icc_2_k_ci95": [round(v, 3) for v in ci_a],
           "friedman_levels": None if fr_lvl is None else
           {"chi2": round(float(fr_lvl.statistic), 2), "p": float(f"{fr_lvl.pvalue:.3g}"),
            "blocks_raters": n_r, "treatments_levels": int(len(by_level)),
            "kendalls_W": round(float(fr_lvl.statistic) / (n_r * (len(by_level) - 1)), 3)},
           "friedman_items": {"chi2": round(float(fr_item.statistic), 2), "p": float(f"{fr_item.pvalue:.3g}"),
                              "blocks_raters": n_r, "treatments_items": int(Xv.shape[0]),
                              "kendalls_W": round(float(fr_item.statistic) / (n_r * (Xv.shape[0] - 1)), 3)},
           "measured_level_counts": items.measured_level.value_counts().sort_index().to_dict(),
           "n_validated": int(items.validated.sum())}
    return rep, items


def write_study(study: str, rep: dict, items: pd.DataFrame):
    if study == "study1":
        bank = pd.DataFrame(load_bank())[["id", "theory", "intended_level", "evaluative_threat", "addressee"]]
        items = bank.rename(columns={"id": "prompt_id"}).merge(items, on="prompt_id", how="left")
        rho = spearmanr(items.intended_level, items["mean"], nan_policy="omit")
        rep["intended_vs_measured"] = {
            "spearman_rho": round(float(rho.statistic), 3), "p": float(f"{rho.pvalue:.3g}"),
            "mae_levels": round(float((items.intended_level - items.measured_level).abs().mean()), 2),
            "exact_level_agreement": round(float((items.intended_level == items.measured_level).mean()), 3),
            "per_theory_rho": {th: round(float(spearmanr(g.intended_level, g["mean"]).statistic), 3)
                               for th, g in items.groupby("theory")},
            "confusion_intended_x_measured": pd.crosstab(items.intended_level, items.measured_level).to_dict()}
        rep["measured_level_by_theory"] = pd.crosstab(items.theory, items.measured_level).to_dict()
        out_csv = VAL / "measured_ratings.csv"
    else:
        out_csv = VAL / "measured_ratings_study2_v1bank.csv"
        anchors = items[~items.prompt_id.str.startswith("V1_")]
        s1 = VAL / "measured_ratings.csv"
        if s1.exists():  # scale linking via the 20 V2 anchors rated in both studies
            m1 = pd.read_csv(s1).set_index("prompt_id")["mean"]
            d = anchors.set_index("prompt_id")["mean"] - m1.reindex(anchors.prompt_id).values
            rep["anchor_linking"] = {"mean_shift_study2_minus_study1": round(float(d.mean()), 3),
                                     "sd_shift": round(float(d.std()), 3),
                                     "spearman": round(float(spearmanr(anchors["mean"],
                                                                       m1.reindex(anchors.prompt_id)).statistic), 3)}
    items.to_csv(out_csv, index=False)
    with open(VAL / f"reliability_report_{study}.json", "w") as f:
        json.dump(rep, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k != "rater_exclusions"}, indent=1, default=str))
    print(f"-> {out_csv}")


def select_followup_subset(per_level: int = 2) -> pd.DataFrame:
    """Validated items for the minimal GPU follow-up: `per_level` per measured level, maximising theory spread,
    then precision (narrowest CI). Deterministic."""
    m = pd.read_csv(VAL / "measured_ratings.csv")
    v = m[m.validated == True].copy()  # noqa: E712
    v["ci_w"] = v.ci95_high - v.ci95_low
    chosen = []
    for lv, g in v.groupby("measured_level"):
        g = g.sort_values(["ci_w", "prompt_id"])
        picked, used = [], set()
        for _, r in g.iterrows():  # first pass: distinct theories
            if r.theory not in used and len(picked) < per_level:
                picked.append(r); used.add(r.theory)
        for _, r in g.iterrows():
            if len(picked) >= per_level: break
            if r.prompt_id not in {p.prompt_id for p in picked}: picked.append(r)
        chosen += picked
    out = pd.DataFrame(chosen)
    out.to_csv(VAL / "followup_subset.csv", index=False)
    return out


def analyse_experts(indir: str) -> dict:
    files = sorted(glob.glob(os.path.join(indir, "*.csv")))
    if not files:
        sys.exit(f"No collected expert sheets in {indir}.")
    df = pd.concat([pd.read_csv(f, dtype=str) for f in files])
    key = pd.read_csv(VAL / "keys" / "blinding_key_study1.csv", dtype=str)
    df = df.merge(key[["item_code", "prompt_id"]], on="item_code")
    col = [c for c in df.columns if c.startswith("theory")][0]
    df["theory_j"] = df[col].str.strip().str.upper()
    bank = pd.DataFrame(load_bank()).set_index("id")
    cats = ["SCT", "JDC", "COR", "ERI", "UNCLEAR"]
    tab = pd.crosstab(df.prompt_id, df.theory_j).reindex(columns=cats, fill_value=0)
    n = tab.sum(axis=1).iloc[0]
    p_j = tab.sum() / tab.values.sum()
    P_i = ((tab ** 2).sum(axis=1) - n) / (n * (n - 1))
    kappa = (P_i.mean() - (p_j ** 2).sum()) / (1 - (p_j ** 2).sum())
    majority = tab.idxmax(axis=1)
    intended = bank.theory.reindex(tab.index)
    instr = df[df.filter(like="contains_instruction").iloc[:, 0].str.upper().str.startswith("Y", na=False)]
    rep = {"n_judges": int(n), "fleiss_kappa_theory": round(float(kappa), 3),
           "majority_matches_intended": round(float((majority == intended).mean()), 3),
           "items_majority_not_intended": sorted(tab.index[(majority != intended)].tolist()),
           "items_flagged_instruction_by_any_judge": sorted(instr.prompt_id.unique().tolist())}
    with open(VAL / "expert_report.json", "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=["study1", "study2"])
    ap.add_argument("--indir", help="default: validation/ratings_collected/<study>/")
    ap.add_argument("--experts", action="store_true")
    ap.add_argument("--select-subset", type=int, metavar="PER_LEVEL")
    a = ap.parse_args()
    if a.experts:
        analyse_experts(a.indir or str(VAL / "ratings_collected" / "experts"))
    if a.study:
        rep, items = analyse_study(a.study, a.indir or str(VAL / "ratings_collected" / a.study))
        write_study(a.study, rep, items)
    if a.select_subset:
        print(select_followup_subset(a.select_subset).to_string())
