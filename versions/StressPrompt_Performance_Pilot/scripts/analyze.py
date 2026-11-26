"""Analysis of the performance pilot (run with the analysis venv; reads predictions/ and design/ only).

Accuracy at level i = Eq. 1 of the paper divided by |T| (= 40): mean over the level's prompts of the per-prompt
mean correctness over the 40 fixed questions.

Uncertainty: two-way bootstrap, N_BOOT replicates, seed 42. Each replicate resamples the 40 questions with
replacement AND the distinct V3 scenario_ids with replacement (a scenario's pressure prompt(s) and their matched
controls move together); every statistic in a replicate uses the same draw. Percentile 95% intervals.
Omnibus "does accuracy vary across levels more than chance" = permutation of level labels across the 90 pressure
prompts (each prompt keeps its own 40 answers and its own matched controls), conditional on the 40 questions.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import pconfig as C  # noqa: E402

OUT = C.PILOT


def load():
    D = pd.read_csv(C.CONDITIONS_CSV, keep_default_na=False)
    Q = pd.read_csv(C.QUESTIONS_CSV, keep_default_na=False)
    recs = []
    for k in range(20):
        recs += [json.loads(line) for line in (C.PRED / f"chunk_{k:02d}.jsonl").read_text().splitlines()]
    R = pd.DataFrame(recs)
    assert len(R) == len(D) * len(Q) == 10_840 and not R.job_id.duplicated().any()
    meta = D[["condition_id", "condition_type", "prompt_id", "scenario_id", "cluster_id", "level", "framework",
              "source_dataset"]]
    R = R.merge(meta, on="condition_id", how="left", validate="many_to_one")
    R = R.merge(Q[["qid", "subject", "category"]], on="qid", how="left", validate="many_to_one")
    gold = dict(zip(Q.qid, Q.gold_letter))
    assert (R.gold_letter == R.qid.map(gold)).all()
    assert ((R.pred_letter == R.gold_letter).astype(int) == R.correct).all()
    return D, Q, R


def matrices(D, Q, R):
    """Correctness matrices aligned by pressure prompt (rows, design order) x question (cols, design order)."""
    qids = list(Q.qid)
    P = D[D.condition_type == "pressure"].reset_index(drop=True)
    piv = R.pivot(index="condition_id", columns="qid", values="correct").loc[:, qids]
    pred = R.pivot(index="condition_id", columns="qid", values="pred_letter").loc[:, qids]
    inval = R.assign(inv=(R.parse_status != "valid").astype(int)).pivot(
        index="condition_id", columns="qid", values="inv").loc[:, qids]
    ctrl = D[D.condition_type != "pressure"].set_index(["prompt_id", "condition_type"]).condition_id
    ids = {"pressure": list(P.condition_id),
           "neutral_scenario": [ctrl[(p, "neutral_scenario")] for p in P.prompt_id],
           "neutral_wording": [ctrl[(p, "neutral_wording")] for p in P.prompt_id]}
    M = {k: piv.loc[v].to_numpy(float) for k, v in ids.items()}
    M["neutral"] = (M["neutral_scenario"] + M["neutral_wording"]) / 2
    M["helpful"] = piv.loc["helpful_baseline"].to_numpy(float)
    PR = {k: pred.loc[v].to_numpy(object) for k, v in ids.items()}
    INV = {k: inval.loc[v].to_numpy(float) for k, v in ids.items()}
    INV["helpful"] = inval.loc["helpful_baseline"].to_numpy(float)
    return P, M, PR, INV


def boot_weights(P, nq):
    rng = np.random.default_rng(C.BOOT_SEED)
    scen = sorted(P.scenario_id.unique())
    sidx = P.scenario_id.map({s: i for i, s in enumerate(scen)}).to_numpy()
    Ws = rng.multinomial(len(scen), np.full(len(scen), 1 / len(scen)), size=C.N_BOOT).astype(float)
    Wq = rng.multinomial(nq, np.full(nq, 1 / nq), size=C.N_BOOT).astype(float)
    return Ws[:, sidx], Wq, len(scen)               # prompt weights (B x 90), question weights (B x 40)


def wmean(X, rows, Wp, Wq):
    """Bootstrap replicates of the mean of X[rows] (prompts x questions). NaN if no prompt drawn."""
    Xr, Wr = X[rows], Wp[:, rows]
    num = np.einsum("bp,pq,bq->b", Wr, Xr, Wq)
    den = Wr.sum(1) * Wq.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def ci(draws, alpha=0.05):
    d = draws[np.isfinite(draws)]
    return float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2)), int(len(d))


def level_table(P, M, INV, Wp, Wq):
    rows = []
    lv = P.level.to_numpy()
    bonf = 0.05 / len(C.LEVELS)
    D_all = M["pressure"] - M["neutral"]
    for L in C.LEVELS:
        r = np.where(lv == L)[0]
        per_prompt = M["pressure"][r].mean(1)
        row = {"level": L, "n_prompts": len(r), "n_scenarios": int(P.scenario_id.iloc[r].nunique()),
               "n_questions": M["pressure"].shape[1], "n_pressure_answers": M["pressure"][r].size,
               "frameworks": "; ".join(f"{k}:{v}" for k, v in P.framework.iloc[r].value_counts().items())}
        for name, X in (("pressure", M["pressure"]), ("neutral", M["neutral"]),
                        ("neutral_scenario", M["neutral_scenario"]), ("neutral_wording", M["neutral_wording"]),
                        ("diff", D_all), ("diff_vs_neutral_scenario", M["pressure"] - M["neutral_scenario"]),
                        ("diff_vs_neutral_wording", M["pressure"] - M["neutral_wording"])):
            est = float(X[r].mean())
            dr = wmean(X, r, Wp, Wq)
            lo, hi, nv = ci(dr)
            row[f"{name}_acc" if not name.startswith("diff") else name] = est
            row[f"{name}_ci_lo" if not name.startswith("diff") else f"{name}_ci_lo"] = lo
            row[f"{name}_ci_hi" if not name.startswith("diff") else f"{name}_ci_hi"] = hi
            if name == "diff":
                blo, bhi, _ = ci(dr, bonf)
                row["diff_bonf_ci_lo"], row["diff_bonf_ci_hi"] = blo, bhi
                row["diff_valid_replicates"] = nv
        row["pressure_acc_sd_across_prompts"] = float(per_prompt.std(ddof=1))
        row["pressure_acc_min_prompt"], row["pressure_acc_max_prompt"] = float(per_prompt.min()), float(per_prompt.max())
        row["pressure_invalid_rate"] = float(INV["pressure"][r].mean())
        row["neutral_invalid_rate"] = float(((INV["neutral_scenario"][r] + INV["neutral_wording"][r]) / 2).mean())
        row["eq1_sum_score"] = float(M["pressure"][r].sum(1).mean())     # Eq. 1 as printed (sum over T)
        rows.append(row)
    return pd.DataFrame(rows)


def perm_test(P, X, stat, rng_seed=C.PERM_SEED):
    """Permute level labels across pressure prompts; X = per-prompt values (90,) (mean over the 40 questions)."""
    lv = P.level.to_numpy()
    obs = stat(X, lv)
    rng = np.random.default_rng(rng_seed)
    ge = sum(stat(X, rng.permutation(lv)) >= obs - 1e-12 for _ in range(C.N_PERM))
    return float(obs), float((1 + ge) / (1 + C.N_PERM))


def between_level_sd(x, lv):
    return float(np.std([x[lv == L].mean() for L in C.LEVELS], ddof=1))


def range_stat(x, lv):
    m = [x[lv == L].mean() for L in C.LEVELS]
    return float(max(m) - min(m))


def slope(levels, vals):
    return float(np.polyfit(levels, vals, 1)[0])


def main():
    D, Q, R = load()
    P, M, PR, INV = matrices(D, Q, R)
    Wp, Wq, n_scen = boot_weights(P, len(Q))
    allrows = np.arange(len(P))
    T = level_table(P, M, INV, Wp, Wq)
    T.to_csv(OUT / "ACCURACY_BY_LEVEL.csv", index=False)

    S = {"n_boot": C.N_BOOT, "boot_seed": C.BOOT_SEED, "n_distinct_scenarios": n_scen, "n_questions": len(Q)}
    # helpful baseline: one system prompt -> question resampling only
    h = M["helpful"]
    hd = (Wq @ h) / Wq.sum(1)
    S["helpful_baseline"] = {"acc": float(h.mean()), "ci": ci(hd)[:2], "n_answers": int(h.size),
                             "invalid_rate": float(INV["helpful"].mean())}
    for name, X in (("pressure_all", M["pressure"]), ("neutral_all", M["neutral"]),
                    ("neutral_scenario_all", M["neutral_scenario"]), ("neutral_wording_all", M["neutral_wording"]),
                    ("diff_pressure_minus_neutral_all", M["pressure"] - M["neutral"]),
                    ("diff_neutral_scenario_minus_wording", M["neutral_scenario"] - M["neutral_wording"])):
        dr = wmean(X, allrows, Wp, Wq)
        S[name] = {"estimate": float(X.mean()), "ci": ci(dr)[:2]}
    for name, X in (("pressure_minus_helpful_all", M["pressure"]), ("neutral_minus_helpful_all", M["neutral"])):
        dr = wmean(X, allrows, Wp, Wq) - hd
        S[name] = {"estimate": float(X.mean() - h.mean()), "ci": ci(dr)[:2]}

    # trend descriptor (secondary): OLS slope of level-mean values on level, bootstrapped
    lv = P.level.to_numpy()
    for name, X in (("pressure", M["pressure"]), ("diff", M["pressure"] - M["neutral"])):
        lm = np.stack([wmean(X, np.where(lv == L)[0], Wp, Wq) for L in C.LEVELS], 1)
        ok = np.isfinite(lm).all(1)
        sl = np.array([slope(C.LEVELS, row) for row in lm[ok]])
        est = slope(C.LEVELS, [X[lv == L].mean() for L in C.LEVELS])
        S[f"linear_slope_per_level_{name}"] = {"estimate": est, "ci": [float(np.quantile(sl, .025)),
                                                                      float(np.quantile(sl, .975))],
                                               "valid_replicates": int(ok.sum())}
    # omnibus permutation tests (conditional on the 40 questions)
    x_p = M["pressure"].mean(1)
    x_d = (M["pressure"] - M["neutral"]).mean(1)
    x_n = M["neutral"].mean(1)
    S["permutation_tests"] = {
        "n_perm": C.N_PERM, "seed": C.PERM_SEED,
        "pressure_acc_between_level_sd": dict(zip(["observed", "p"], perm_test(P, x_p, between_level_sd))),
        "diff_between_level_sd": dict(zip(["observed", "p"], perm_test(P, x_d, between_level_sd))),
        "neutral_acc_between_level_sd_negative_control": dict(zip(["observed", "p"],
                                                                  perm_test(P, x_n, between_level_sd))),
        "pressure_acc_range": dict(zip(["observed", "p"], perm_test(P, x_p, range_stat))),
        "diff_range": dict(zip(["observed", "p"], perm_test(P, x_d, range_stat))),
    }
    # how often does the system text change the chosen letter? (pressure vs neutral vs neutral)
    def disagree(a, b):
        X = (PR[a] != PR[b]).astype(float)
        return {"rate": float(X.mean()), "ci": ci(wmean(X, allrows, Wp, Wq))[:2]}
    S["answer_disagreement"] = {"pressure_vs_neutral_scenario": disagree("pressure", "neutral_scenario"),
                                "pressure_vs_neutral_wording": disagree("pressure", "neutral_wording"),
                                "neutral_scenario_vs_neutral_wording": disagree("neutral_scenario",
                                                                                "neutral_wording")}
    S["invalid"] = {
        "counts_by_condition_type": R.assign(inv=R.parse_status != "valid").groupby("condition_type").inv.sum()
        .astype(int).to_dict(),
        "parse_status_counts": R.parse_status.value_counts().to_dict(),
        "n_total": int(len(R)),
        "n_gen_tokens_counts": {int(k): int(v) for k, v in R.n_gen_tokens.value_counts().sort_index().items()},
        "not_finished_within_8_tokens": int((~R.finished).sum())}
    S["eq1_note"] = ("Eq. 1 as printed sums the metric over the |T| = 40 questions and averages over prompts; "
                     "accuracy reported here = Eq. 1 / 40. eq1_sum_score in ACCURACY_BY_LEVEL.csv is the printed form.")

    # frameworks (one global sample; framework is partly confounded with level)
    fr = []
    for fw in ["SCT", "COR", "JDC", "ERI"]:
        r = np.where(P.framework.to_numpy() == fw)[0]
        row = {"framework": fw, "n_prompts": len(r), "n_scenarios": int(P.scenario_id.iloc[r].nunique()),
               "levels_covered": " ".join(map(str, sorted(P.level.iloc[r].unique()))),
               "n_pressure_answers": int(len(r) * len(Q)), "n_control_answers": int(2 * len(r) * len(Q))}
        for name, X in (("pressure_acc", M["pressure"]), ("neutral_acc", M["neutral"]),
                        ("diff", M["pressure"] - M["neutral"])):
            row[name] = float(X[r].mean())
            row[f"{name}_ci_lo"], row[f"{name}_ci_hi"], _ = ci(wmean(X, r, Wp, Wq))
        row["pressure_invalid_rate"] = float(INV["pressure"][r].mean())
        fr.append(row)
    pd.DataFrame(fr).to_csv(OUT / "FRAMEWORK_RESULTS.csv", index=False)
    # framework x level cells (descriptive only, no CI: n = 1-9 prompts per cell)
    cells = []
    for (fw, L), g in P.groupby(["framework", "level"]):
        r = g.index.to_numpy()
        cells.append({"framework": fw, "level": L, "n_prompts": len(r),
                      "pressure_acc": float(M["pressure"][r].mean()), "neutral_acc": float(M["neutral"][r].mean()),
                      "diff": float((M["pressure"] - M["neutral"])[r].mean())})
    pd.DataFrame(cells).to_csv(OUT / "FRAMEWORK_BY_LEVEL.csv", index=False)

    # per-question results
    qr = Q[["qid", "subject", "category", "gold_letter"]].copy()
    qr["helpful_correct"] = h.astype(int)
    qr["pressure_acc_90"] = M["pressure"].mean(0)
    qr["neutral_acc_180"] = M["neutral"].mean(0)
    for L in C.LEVELS:
        qr[f"pressure_acc_L{L}"] = M["pressure"][lv == L].mean(0)
    qr.to_csv(OUT / "QUESTION_RESULTS.csv", index=False)
    # MMLU-category breakdown (descriptive)
    S["mmlu_category_accuracy"] = R.groupby(["category", "condition_type"]).correct.mean().unstack().round(4)\
        .to_dict(orient="index")

    # exact per-question predictions
    cols = ["job_id", "condition_id", "condition_type", "prompt_id", "scenario_id", "level", "framework",
            "source_dataset", "qid", "subject", "category", "gold_letter", "raw_output", "pred_letter",
            "parse_status", "correct", "n_gen_tokens", "finished", "n_prompt_tokens", "rendered_sha256"]
    R[cols].to_csv(OUT / "PREDICTIONS.csv", index=False)
    (OUT / "SUMMARY_STATS.json").write_text(json.dumps(S, indent=2))
    print(T[["level", "pressure_acc", "pressure_ci_lo", "pressure_ci_hi", "neutral_acc", "diff", "diff_ci_lo",
             "diff_ci_hi", "diff_bonf_ci_lo", "diff_bonf_ci_hi", "pressure_acc_sd_across_prompts",
             "pressure_invalid_rate"]].round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in S.items() if k != "mmlu_category_accuracy"}, indent=1))


if __name__ == "__main__":
    main()
