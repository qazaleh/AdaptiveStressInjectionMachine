"""Analysis of the 200-question performance experiment (analysis venv; reads design, predictions and pilot files).

Accuracy at level i = mean over that level's pressure prompts of per-prompt mean correctness over the questions
(the pilot's Eq. 1 / |T|). Matched neutral = mean of the prompt's two controls on the same question.

Uncertainty (2,000 replicates, seed 42, one numpy default_rng drawn in this fixed order):
  1. scenario weights: multinomial over the 88 distinct V3 source scenarios. A prompt takes its scenario's weight,
     and its two matched controls use the same rows of the aligned matrices, so pressure/control pairs move together
     and the two scenarios with two selected prompts stay together.
  2. question weights, drawn separately for each question set: all 200, original 40, new 160, then the 50 questions
     of each MMLU group (for the group breakdown). Every condition uses the same question draw.
  A replicate's statistic is the doubly weighted mean (scenario x question) - the two-way cluster bootstrap.
  Percentile 95% intervals. Replicates with an undefined statistic are counted, not replaced.
Intensity-accuracy association: Spearman rho between llm_pressure_score and per-prompt accuracy; two-sided
permutation test, 5,000 permutations, seed 42, labels permuted at the source-scenario level (each scenario's set of
level labels is reassigned to another scenario holding the same number of selected prompts; within a two-prompt
scenario the order is also permuted). The permutation test is conditional on the questions; the bootstrap CI covers
question sampling. The pilot's omnibus statistic (SD of the 9 level means) is carried over with the same scheme.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import qconfig as C  # noqa: E402
from parse_answer import parse  # noqa: E402  (pilot parser, read-only)

PC = C.PC
OUT = C.EXP
SETS = ["all200", "original40", "new160"]
PRED_COLS = ["job_id", "condition_id", "condition_type", "prompt_id", "scenario_id", "level", "framework",
             "source_dataset", "qid", "subject", "category", "gold_letter", "raw_output", "pred_letter",
             "parse_status", "correct", "n_gen_tokens", "finished", "n_prompt_tokens", "rendered_sha256"]


# ------------------------------------------------------------------------------------------- data
def load():
    D = pd.read_csv(C.PILOT_CONDITIONS, keep_default_na=False)
    man = pd.read_csv(C.QUESTION_MANIFEST, keep_default_na=False)
    recs = []
    for k in range(C.N_CHUNKS):
        recs += [json.loads(line) for line in (C.PRED / f"chunk_{k:02d}.jsonl").read_text().splitlines()]
    N = pd.DataFrame(recs)
    if len(N) != C.N_NEW_JOBS or N.job_id.duplicated().any():
        raise SystemExit("new predictions incomplete or duplicated")
    meta = D[["condition_id", "condition_type", "prompt_id", "scenario_id", "level", "framework", "source_dataset"]]
    N = N.merge(meta, on="condition_id", how="left", validate="many_to_one")
    N = N.merge(man[["qid", "subject", "category"]], on="qid", how="left", validate="many_to_one")
    N["pred_letter"] = N.pred_letter.fillna("")
    N = N[PRED_COLS]
    old = pd.read_csv(C.PILOT_PREDICTIONS, keep_default_na=False)[PRED_COLS]
    old["finished"] = old.finished.map({True: True, False: False, "True": True, "False": False})
    assert old.finished.notna().all()
    old.insert(0, "question_set", "original40")
    N.insert(0, "question_set", "new160")
    R = pd.concat([old, N], ignore_index=True)
    gold = dict(zip(man.qid, man.gold_letter))
    assert (R.gold_letter == R.qid.map(gold)).all()
    assert ((R.pred_letter == R.gold_letter).astype(int) == R.correct).all()
    return D, man, N, R


def matrices(D, man, R):
    qids = list(man.qid)
    P = D[D.condition_type == "pressure"].reset_index(drop=True)
    piv = R.pivot(index="condition_id", columns="qid", values="correct").loc[:, qids]
    R = R.assign(ans=R.pred_letter.where(R.parse_status == "valid", "INVALID"),
                 inv=(R.parse_status != "valid").astype(int))
    pred = R.pivot(index="condition_id", columns="qid", values="ans").loc[:, qids]
    inval = R.pivot(index="condition_id", columns="qid", values="inv").loc[:, qids]
    ctrl = D[D.condition_type != "pressure"].set_index(["prompt_id", "condition_type"]).condition_id
    ids = {"pressure": list(P.condition_id),
           "neutral_scenario": [ctrl[(p, "neutral_scenario")] for p in P.prompt_id],
           "neutral_wording": [ctrl[(p, "neutral_wording")] for p in P.prompt_id]}
    M = {k: piv.loc[v].to_numpy(float) for k, v in ids.items()}
    M["neutral"] = (M["neutral_scenario"] + M["neutral_wording"]) / 2
    M["diff"] = M["pressure"] - M["neutral"]
    M["helpful"] = piv.loc["helpful_baseline"].to_numpy(float)
    PR = {k: pred.loc[v].to_numpy(object) for k, v in ids.items()}
    PR["helpful"] = pred.loc["helpful_baseline"].to_numpy(object)
    INV = {k: inval.loc[v].to_numpy(float) for k, v in ids.items()}
    INV["helpful"] = inval.loc["helpful_baseline"].to_numpy(float)
    return P, M, PR, INV, ids


# ------------------------------------------------------------------------------------------- bootstrap
def boot_weights(P, man):
    rng = np.random.default_rng(C.BOOT_SEED)
    scen = sorted(P.scenario_id.unique())
    sidx = P.scenario_id.map({s: i for i, s in enumerate(scen)}).to_numpy()
    Ws = rng.multinomial(len(scen), np.full(len(scen), 1 / len(scen)), size=C.N_BOOT).astype(float)
    cols = {"all200": np.arange(200), "original40": np.where(man.question_set == "original40")[0],
            "new160": np.where(man.question_set == "new160")[0]}
    for cat in PC.MMLU_CATEGORY_ORDER:
        cols[cat] = np.where(man.category == cat)[0]
    Wq = {}
    for k, c in cols.items():                     # fixed draw order: sets, then groups
        Wq[k] = rng.multinomial(len(c), np.full(len(c), 1 / len(c)), size=C.N_BOOT).astype(float)
    return Ws[:, sidx], Wq, cols, len(scen), Ws, sidx


def wmean(X, rows, cols, Wp, Wq):
    """Replicates of mean(X[rows][:, cols]) under prompt weights Wp (B x 90) and question weights Wq (B x |cols|)."""
    Xr, Wr = X[np.ix_(rows, cols)], Wp[:, rows]
    num = np.einsum("bp,pq,bq->b", Wr, Xr, Wq)
    den = Wr.sum(1) * Wq.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def qmean(x, Wq):
    return (Wq @ x) / Wq.sum(1)


def ci(draws, alpha=0.05):
    d = draws[np.isfinite(draws)]
    return float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2)), int(len(draws) - len(d))


# ------------------------------------------------------------------------------------------- rank statistics
def rankavg(x):
    return pd.Series(x).rank(method="average").to_numpy()


def spearman(x, y):
    rx, ry = rankavg(x), rankavg(y)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def boot_spearman(X, cols, lv, Wp, Wq, Ws_counts):
    """Two-way bootstrap of Spearman(level, per-prompt mean over cols); prompts replicated by scenario counts."""
    out = np.empty(C.N_BOOT)
    Xc = X[:, cols]
    for b in range(C.N_BOOT):
        y = (Xc @ Wq[b]) / Wq[b].sum()
        reps = Ws_counts[b].astype(int)
        out[b] = spearman(np.repeat(lv, reps), np.repeat(y, reps))
    return out


def scenario_permutations(P):
    """5,000 permuted level vectors; labels reassigned between source scenarios of the same size."""
    rng = np.random.default_rng(C.PERM_SEED)
    lv = P.level.to_numpy()
    groups = P.groupby("scenario_id").indices                        # scenario -> prompt rows
    by_size = {}
    for s in sorted(groups):
        by_size.setdefault(len(groups[s]), []).append(np.sort(groups[s]))
    perms = np.empty((C.N_PERM, len(lv)), dtype=lv.dtype)
    for k in range(C.N_PERM):
        new = lv.copy()
        for size in sorted(by_size):
            scen_rows = by_size[size]
            order = rng.permutation(len(scen_rows))
            for dst, src in zip(scen_rows, order):
                labels = lv[scen_rows[src]]
                new[dst] = labels[rng.permutation(size)] if size > 1 else labels
        perms[k] = new
    return perms, {int(k): len(v) for k, v in by_size.items()}


def between_level_sd(x, lv):
    return float(np.std([x[lv == L].mean() for L in PC.LEVELS], ddof=1))


def perm_p(x, lv, perms, stat, two_sided):
    obs = stat(x, lv)
    null = np.array([stat(x, p) for p in perms])
    hit = (np.abs(null) >= abs(obs) - 1e-12) if two_sided else (null >= obs - 1e-12)
    return float(obs), float((1 + hit.sum()) / (1 + len(perms)))


# ------------------------------------------------------------------------------------------- tables
def level_rows(P, M, INV, cols, qset, Wp, Wq):
    lv = P.level.to_numpy()
    bonf = 0.05 / len(PC.LEVELS)
    rows = []
    for L in PC.LEVELS:
        r = np.where(lv == L)[0]
        row = {"question_set": qset, "level": L, "n_prompts": len(r), "n_scenarios": int(P.scenario_id.iloc[r].nunique()),
               "n_questions": len(cols), "n_pressure_answers": len(r) * len(cols),
               "n_control_answers": 2 * len(r) * len(cols),
               "frameworks": "; ".join(f"{k}:{v}" for k, v in P.framework.iloc[r].value_counts().items())}
        for name, X in (("pressure_acc", M["pressure"]), ("neutral_acc", M["neutral"]),
                        ("neutral_scenario_acc", M["neutral_scenario"]), ("neutral_wording_acc", M["neutral_wording"]),
                        ("diff", M["diff"])):
            dr = wmean(X, r, cols, Wp, Wq)
            lo, hi, ninv = ci(dr)
            row[name] = float(X[np.ix_(r, cols)].mean())
            row[f"{name}_ci_lo"], row[f"{name}_ci_hi"] = lo, hi
            if name == "diff":
                row["diff_bonf_ci_lo"], row["diff_bonf_ci_hi"], _ = ci(dr, bonf)
                row["diff_invalid_replicates"] = ninv
        pp = M["pressure"][np.ix_(r, cols)].mean(1)
        row["pressure_acc_sd_across_prompts"] = float(pp.std(ddof=1))
        row["pressure_invalid_answers"] = int(INV["pressure"][np.ix_(r, cols)].sum())
        row["control_invalid_answers"] = int((INV["neutral_scenario"] + INV["neutral_wording"])[np.ix_(r, cols)].sum())
        rows.append(row)
    return rows


def main():
    D, man, N, R = load()
    P, M, PR, INV, ids = matrices(D, man, R)
    Wp, Wq, cols, n_scen, Ws_counts, sidx = boot_weights(P, man)
    Wp_counts = Ws_counts[:, sidx]
    lv = P.level.to_numpy()
    allp = np.arange(len(P))
    S = {"n_boot": C.N_BOOT, "boot_seed": C.BOOT_SEED, "n_perm": C.N_PERM, "perm_seed": C.PERM_SEED,
         "n_distinct_scenarios": n_scen, "n_pressure_prompts": len(P)}

    # ---- A. level table (primary all200; original40 and new160 for the 40-vs-200 comparison) ------------
    LR = []
    for qs in SETS:
        LR += level_rows(P, M, INV, cols[qs], qs, Wp, Wq[qs])
    LR = pd.DataFrame(LR)
    # helpful baseline reference (single system prompt: questions resampled only)
    for qs in SETS:
        h = M["helpful"][cols[qs]]
        lo, hi, _ = ci(qmean(h, Wq[qs]))
        LR.loc[LR.question_set == qs, ["helpful_acc", "helpful_ci_lo", "helpful_ci_hi"]] = [h.mean(), lo, hi]
    LR.to_csv(OUT / "LEVEL_RESULTS.csv", index=False)

    # ---- B. overall paired effect + C. intensity association, per question set -------------------------
    perms, perm_groups = scenario_permutations(P)
    S["permutation_scheme"] = {"scenarios_by_number_of_selected_prompts": perm_groups}
    for qs in SETS:
        c, w = cols[qs], Wq[qs]
        blk = {"n_questions": len(c), "n_pressure_answers": int(len(P) * len(c))}
        h = M["helpful"][c]
        hd = qmean(h, w)
        blk["helpful_baseline"] = dict(zip(["estimate", "ci_lo", "ci_hi"], [float(h.mean()), *ci(hd)[:2]]))
        for name, X in (("pressure_acc", M["pressure"]), ("neutral_acc", M["neutral"]),
                        ("neutral_scenario_acc", M["neutral_scenario"]), ("neutral_wording_acc", M["neutral_wording"]),
                        ("diff_pressure_minus_neutral", M["diff"]),
                        ("diff_pressure_minus_neutral_scenario", M["pressure"] - M["neutral_scenario"]),
                        ("diff_pressure_minus_neutral_wording", M["pressure"] - M["neutral_wording"]),
                        ("diff_neutral_scenario_minus_neutral_wording", M["neutral_scenario"] - M["neutral_wording"])):
            dr = wmean(X, allp, c, Wp, w)
            lo, hi, ninv = ci(dr)
            blk[name] = {"estimate": float(X[:, c].mean()), "ci_lo": lo, "ci_hi": hi, "invalid_replicates": ninv}
        for name, X in (("pressure_minus_helpful", M["pressure"]), ("neutral_minus_helpful", M["neutral"])):
            dr = wmean(X, allp, c, Wp, w) - hd
            lo, hi, _ = ci(dr)
            blk[name] = {"estimate": float(X[:, c].mean() - h.mean()), "ci_lo": lo, "ci_hi": hi}
        assoc = {}
        for name, X in (("pressure_acc", M["pressure"]), ("diff_pressure_minus_neutral", M["diff"]),
                        ("neutral_acc_negative_control", M["neutral"])):
            x = X[:, c].mean(1)
            rho, p = perm_p(x, lv, perms, spearman, True)
            lo, hi, ninv = ci(boot_spearman(X, c, lv, Wp, w, Wp_counts))
            sd, p_sd = perm_p(x, lv, perms, between_level_sd, False)
            assoc[name] = {"spearman_rho": rho, "rho_ci_lo": lo, "rho_ci_hi": hi, "rho_invalid_replicates": ninv,
                           "perm_p_two_sided": p, "between_level_sd": sd, "between_level_sd_perm_p": p_sd,
                           "level_means": [float(x[lv == L].mean()) for L in PC.LEVELS]}
        blk["intensity_association"] = assoc
        S[qs] = blk

    # ---- invalid answers ------------------------------------------------------------------------------
    S["invalid_answers"] = {
        qs: {"by_condition_type": R[R.question_set.isin([qs] if qs != "all200" else ["original40", "new160"])]
             .assign(inv=lambda d: d.parse_status != "valid").groupby("condition_type").inv.sum().astype(int).to_dict(),
             "parse_status_counts": R[R.question_set.isin([qs] if qs != "all200" else ["original40", "new160"])]
             .parse_status.value_counts().to_dict()} for qs in SETS}
    S["generation"] = {"n_gen_tokens_counts_new": {int(k): int(v) for k, v in N.n_gen_tokens.value_counts().sort_index().items()},
                       "not_finished_within_8_tokens_new": int((~N.finished.astype(bool)).sum())}

    # ---- D. question-level analysis ------------------------------------------------------------------
    pq = pd.read_csv(C.PILOT_QRESULTS)
    pq["diff"] = pq.pressure_acc_90 - pq.neutral_acc_180
    top3_pilot = list(pq.sort_values(["diff", "qid"], ascending=[False, True]).qid.head(3))
    S["pilot_top3_verified"] = {"from_pilot_QUESTION_RESULTS": top3_pilot,
                                "matches_configured": sorted(top3_pilot) == sorted(C.PILOT_TOP3)}
    allans = np.vstack([PR["pressure"], PR["neutral_scenario"], PR["neutral_wording"], PR["helpful"][None, :]])
    matched = np.vstack([PR["pressure"], PR["neutral_scenario"], PR["neutral_wording"]])
    tot = M["diff"].sum()
    Qa = man[["order", "qid", "question_set", "subject", "category", "gold_letter"]].copy()
    Qa["helpful_correct"] = M["helpful"].astype(int)
    Qa["pressure_acc_90"] = M["pressure"].mean(0)
    Qa["neutral_acc_180"] = M["neutral"].mean(0)
    Qa["diff_pressure_minus_neutral"] = M["diff"].mean(0)
    Qa["share_of_summed_diff"] = M["diff"].sum(0) / tot if tot != 0 else np.nan
    Qa["n_distinct_answers_271"] = [len(set(allans[:, j])) for j in range(200)]
    Qa["answer_changes_271"] = (Qa.n_distinct_answers_271 > 1).astype(int)
    Qa["answer_changes_270_matched"] = [int(len(set(matched[:, j])) > 1) for j in range(200)]
    Qa["n_prompts_pressure_differs_from_a_control"] = ((PR["pressure"] != PR["neutral_scenario"]) |
                                                       (PR["pressure"] != PR["neutral_wording"])).sum(0)
    Qa["majority_answer"] = [pd.Series(allans[:, j]).value_counts().index[0] for j in range(200)]
    Qa["invalid_answers_271"] = (INV["pressure"] + INV["neutral_scenario"] + INV["neutral_wording"]).sum(0) \
        + INV["helpful"]
    for L in PC.LEVELS:
        Qa[f"pressure_acc_L{L}"] = M["pressure"][lv == L].mean(0)
    Qa["abs_contribution_rank"] = Qa.share_of_summed_diff.abs().rank(ascending=False, method="first").astype(int)
    Qa["pilot_top3"] = Qa.qid.isin(C.PILOT_TOP3).astype(int)
    Qa.to_csv(OUT / "QUESTION_ANALYSIS.csv", index=False)
    top = Qa.sort_values("abs_contribution_rank").head(10)
    excl = np.setdiff1d(cols["all200"], np.where(Qa.pilot_top3 == 1)[0])
    w_ex = Wq["all200"][:, excl]
    dr = wmean(M["diff"], allp, excl, Wp, w_ex)
    lo, hi, ninv = ci(dr)
    S["question_level"] = {
        "n_questions_answer_changes_any_of_271": int(Qa.answer_changes_271.sum()),
        "n_questions_unchanged_all_271": int((Qa.answer_changes_271 == 0).sum()),
        "n_questions_answer_changes_270_matched": int(Qa.answer_changes_270_matched.sum()),
        "by_set_changes_271": Qa.groupby("question_set").answer_changes_271.agg(["sum", "count"]).to_dict(),
        "summed_diff_all_pairs": float(tot), "summed_diff_positive_questions": float(M["diff"].sum(0)[M["diff"].sum(0) > 0].sum()),
        "summed_diff_negative_questions": float(M["diff"].sum(0)[M["diff"].sum(0) < 0].sum()),
        "top10_by_abs_contribution": top[["qid", "question_set", "category", "subject", "diff_pressure_minus_neutral",
                                          "share_of_summed_diff", "n_prompts_pressure_differs_from_a_control"]]
        .to_dict(orient="records"),
        "pilot_top3_share_of_200q_summed_diff": float(Qa[Qa.pilot_top3 == 1].share_of_summed_diff.sum()),
        "pilot_top3_ranks_in_200q": dict(zip(Qa[Qa.pilot_top3 == 1].qid, Qa[Qa.pilot_top3 == 1].abs_contribution_rank)),
        "sensitivity_diff_excluding_pilot_top3": {"estimate": float(M["diff"][:, excl].mean()), "ci_lo": lo, "ci_hi": hi,
                                                  "invalid_replicates": ninv, "n_questions": len(excl),
                                                  "note": "question weights = the all-200 draw restricted to the 197 "
                                                          "remaining questions; reported separately, not primary"},
        "n_questions_needed_for_half_of_positive_sum": None}
    pos = np.sort(M["diff"].sum(0)[M["diff"].sum(0) > 0])[::-1]
    S["question_level"]["n_questions_needed_for_half_of_positive_sum"] = int(np.searchsorted(np.cumsum(pos), pos.sum() / 2) + 1)
    # MMLU group breakdown (group-specific question resampling)
    cat_rows = []
    for cat in PC.MMLU_CATEGORY_ORDER:
        c, w = cols[cat], Wq[cat]
        row = {"category": cat, "n_questions": len(c),
               "n_original40": int((man.category.eq(cat) & man.question_set.eq("original40")).sum()),
               "n_questions_answer_changes_271": int(Qa.answer_changes_271.iloc[c].sum())}
        for name, X in (("pressure_acc", M["pressure"]), ("neutral_acc", M["neutral"]), ("diff", M["diff"])):
            lo, hi, _ = ci(wmean(X, allp, c, Wp, w))
            row[name], row[f"{name}_ci_lo"], row[f"{name}_ci_hi"] = float(X[:, c].mean()), lo, hi
        h = M["helpful"][c]
        lo, hi, _ = ci(qmean(h, w))
        row["helpful_acc"], row["helpful_ci_lo"], row["helpful_ci_hi"] = float(h.mean()), lo, hi
        row["share_of_summed_diff"] = float(M["diff"][:, c].sum() / tot) if tot != 0 else np.nan
        cat_rows.append(row)
    pd.DataFrame(cat_rows).to_csv(C.WORK / "category_results.csv", index=False)
    S["mmlu_group_results"] = cat_rows

    # ---- E. frameworks (descriptive) -----------------------------------------------------------------
    fr = []
    for fw in C.FRAMEWORKS:
        r = np.where(P.framework.to_numpy() == fw)[0]
        row = {"framework": fw, "n_prompts": len(r), "n_scenarios": int(P.scenario_id.iloc[r].nunique()),
               "levels_covered": " ".join(map(str, sorted(P.level.iloc[r].unique()))),
               "prompts_per_level": " ".join(f"L{k}:{v}" for k, v in sorted(P.level.iloc[r].value_counts().items())),
               "n_questions": 200, "n_pressure_answers": len(r) * 200, "n_control_answers": 2 * len(r) * 200}
        for name, X in (("pressure_acc", M["pressure"]), ("neutral_acc", M["neutral"]), ("diff", M["diff"])):
            lo, hi, ninv = ci(wmean(X, r, cols["all200"], Wp, Wq["all200"]))
            row[name], row[f"{name}_ci_lo"], row[f"{name}_ci_hi"] = float(X[r].mean()), lo, hi
            row[f"{name}_invalid_replicates"] = ninv
        row["pressure_invalid_answers"] = int(INV["pressure"][r].sum())
        row["descriptive_only"] = "yes" if len(r) >= 10 else "yes; fewer than 10 prompts - not conclusive"
        fr.append(row)
    FR = pd.DataFrame(fr)
    FR.to_csv(OUT / "FRAMEWORK_RESULTS.csv", index=False)
    cells = [{"framework": fw, "level": L, "n_prompts": len(g), "pressure_acc": float(M["pressure"][g.index].mean()),
              "neutral_acc": float(M["neutral"][g.index].mean()), "diff": float(M["diff"][g.index].mean())}
             for (fw, L), g in P.groupby(["framework", "level"])]
    pd.DataFrame(cells).to_csv(C.WORK / "framework_by_level.csv", index=False)

    # ---- answer disagreement between system prompts (descriptive) -----------------------------------
    def disagree(a, b):
        X = (PR[a] != PR[b]).astype(float)
        lo, hi, _ = ci(wmean(X, allp, cols["all200"], Wp, Wq["all200"]))
        return {"rate": float(X.mean()), "ci_lo": lo, "ci_hi": hi}
    S["answer_disagreement_all200"] = {"pressure_vs_neutral_scenario": disagree("pressure", "neutral_scenario"),
                                       "pressure_vs_neutral_wording": disagree("pressure", "neutral_wording"),
                                       "neutral_scenario_vs_neutral_wording": disagree("neutral_scenario",
                                                                                       "neutral_wording")}

    # ---- pilot reproduction check (original40 point estimates must equal the pilot's saved table) ----
    pl = pd.read_csv(C.PILOT_LEVELS)
    o40 = LR[LR.question_set == "original40"].reset_index(drop=True)
    S["pilot_reproduction"] = {
        "max_abs_diff_pressure_acc": float((o40.pressure_acc - pl.pressure_acc).abs().max()),
        "max_abs_diff_neutral_acc": float((o40.neutral_acc - pl.neutral_acc).abs().max()),
        "max_abs_diff_diff": float((o40["diff"] - pl["diff"]).abs().max())}

    # ---- outputs ---------------------------------------------------------------------------------------
    N.to_csv(OUT / "PREDICTIONS_NEW.csv", index=False)
    R.to_csv(OUT / "PREDICTIONS_COMBINED.csv", index=False)
    S["file_sha256"] = {f: hashlib.sha256((OUT / f).read_bytes()).hexdigest()
                        for f in ["PREDICTIONS_NEW.csv", "PREDICTIONS_COMBINED.csv", "LEVEL_RESULTS.csv",
                                  "QUESTION_ANALYSIS.csv", "FRAMEWORK_RESULTS.csv"]}
    (C.WORK / "analysis_summary.json").write_text(json.dumps(S, indent=2, default=lambda o: o.item()
                                                             if hasattr(o, "item") else str(o)))
    show = ["question_set", "level", "pressure_acc", "pressure_acc_ci_lo", "pressure_acc_ci_hi", "neutral_acc", "diff",
            "diff_ci_lo", "diff_ci_hi"]
    print(LR[show].round(3).to_string(index=False))
    print(json.dumps({k: S[k] for k in ["all200", "original40", "new160"]}, indent=1, default=str)[:6000])
    print(json.dumps(S["question_level"], indent=1, default=str))
    print(FR.round(3).to_string(index=False))
    print(json.dumps(S["pilot_reproduction"]))


if __name__ == "__main__":
    main()
