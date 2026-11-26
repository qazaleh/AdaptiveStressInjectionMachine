"""Apply the FROZEN trackB PCA scanner to the question-conditioned states and run the predefined analyses.

Run with the analysis venv (PCA benchmark's .venv), read-only:
    PYTHONDONTWRITEBYTECODE=1 ../../StressPrompt_PCA_Full_Benchmark/.venv/bin/python analyze_qa.py

Score = scanner.paper_score(h, v) = raw h . v (float32 values, float64 accumulation), v = trackB_train3290 direction
of the same hidden-state index, original sign. No refit, no centering, no normalisation, no sign change.

Bootstrap (2,000 replicates, seed 42), one generator:
  1. scenario draws: 2,000 x n_scenarios integers (V3 scenario_id clusters; all selected prompts of a drawn scenario
     enter together). Used for every prompt-level correlation, so pressure-only vs question-conditioned comparisons
     are paired on identical resamples.
  2. question weights: 2,000 multinomial(40) draws. Combined with the SAME scenario draws for two-way
     (scenario x question) intervals wherever question-level outcome variability enters (B1, mean differences).
Invalid replicates (constant ranks) are kept as NaN and counted; never replaced.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(__file__))
import aconfig as A  # noqa: E402

sys.path.insert(0, str(A.BENCH_SCRIPTS))
import scanner as SC  # noqa: E402  (original paper_score, read-only import)

L28 = A.PRIMARY_LAYER - 1                     # column index of layer 28 in (.., 36) arrays
OUT = A.TEST


# ============================================================================================ loading
def load_directions():
    z = np.load(A.PCA_NPZ)
    assert list(z["hidden_state_index"]) == list(range(37))
    assert z["defined"][1:].all() and not z["defined"][0]
    sel = json.loads(A.LAYER_SELECTION.read_text())
    assert sel["selected_layer"] == A.PRIMARY_LAYER
    return z["directions"]


def question_conditioned_scores(dirs, jobs):
    """(10800, 36) raw scores from the cached fp16 states, shard by shard."""
    S = np.full((len(jobs), 36), np.nan)
    seen = np.zeros(len(jobs), int)
    man = []
    for k in range(10):
        meta = json.loads((A.ACT / f"shard_{k:02d}.json").read_text())
        H = np.load(A.ACT / f"shard_{k:02d}.npy")
        assert hashlib.sha256(np.ascontiguousarray(H).tobytes()).hexdigest() == meta["sha256"]
        assert H.shape == (len(meta["job_idx"]), 36, 2048) and np.isfinite(H.astype(np.float32)).all()
        rows = np.array(meta["job_idx"])
        assert list(jobs.job_id.iloc[rows]) == meta["job_ids"]
        for L in A.LAYERS:
            S[rows, L - 1] = SC.paper_score(H[:, L - 1], dirs[L])
        seen[rows] += 1
        for j, r in enumerate(rows):
            man.append({"job_idx": int(r), "activation_file": f"activations/shard_{k:02d}.npy", "activation_row": j,
                        "final_token_index": meta["final_index"][j], "n_tokens_real": meta["n_real"][j],
                        "final_token_id": meta["final_token_id"][j]})
    assert (seen == 1).all() and np.isfinite(S).all()
    return S, pd.DataFrame(man).sort_values("job_idx").reset_index(drop=True)


def pressure_only_scores(dirs, ids):
    """Condition A: saved trackB SCORES.csv rows, verified against a recomputation from the saved activations."""
    cols = [f"score_L{L:02d}" for L in A.LAYERS]
    S = pd.read_csv(A.BENCH_SCORES, usecols=["model", "text_id", *cols])
    S = S[S.model == A.BENCH_MODEL].set_index("text_id").loc[ids, cols].to_numpy(float)
    man = pd.read_csv(A.BENCH_MANIFEST).set_index("text_id").loc[ids]
    R = np.empty_like(S)
    cache = {}
    for i, (f, r) in enumerate(zip(man.activation_file, man.activation_row)):
        p = A.BENCH / f if (A.BENCH / f).exists() else A.ROOT / f
        if p not in cache:
            cache[p] = np.load(p, mmap_mode="r")
        h = np.asarray(cache[p][int(r)])                     # (37, 2048) incl. index 0
        R[i] = [SC.paper_score(h[L][None], dirs[L])[0] for L in A.LAYERS]
    maxdiff = float(np.max(np.abs(R - S) / np.maximum(1, np.abs(S))))
    return S, maxdiff


# ============================================================================================ statistics
def spearman(x, y):
    """Spearman of each column of x (n, k) with y (n,). NaN where either side is constant."""
    rx = rankdata(x, axis=0)
    ry = rankdata(y)
    rx = rx - rx.mean(0)
    ry = ry - ry.mean()
    den = np.sqrt((rx ** 2).sum(0) * (ry ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (rx * ry[:, None]).sum(0) / den
    return np.where(den > 0, r, np.nan)


def cluster_members(scenario_ids):
    """Resampling units: sorted distinct V3 scenario_ids -> indices of ALL selected prompts in that scenario."""
    s = pd.Series(scenario_ids).to_numpy()
    scen = sorted(set(s))
    return scen, [np.where(s == x)[0] for x in scen]


def ci(d):
    d = np.asarray(d, float)
    ok = np.isfinite(d)
    if ok.sum() == 0:
        return np.nan, np.nan, 0, int((~ok).sum())
    return float(np.quantile(d[ok], .025)), float(np.quantile(d[ok], .975)), int(ok.sum()), int((~ok).sum())


def main():
    dirs = load_directions()
    jobs = pd.read_csv(A.JOBS_CSV, keep_default_na=False)
    D = pd.read_csv(A.PERF_CONDITIONS, keep_default_na=False)
    P = pd.read_csv(A.PERF_PROMPTS, keep_default_na=False)
    Q = pd.read_csv(A.PERF_QUESTIONS, keep_default_na=False)
    pred = pd.read_csv(A.PERF_PREDICTIONS, keep_default_na=False).set_index("job_id")
    assert len(P) == 90 and len(Q) == 40 and len(jobs) == 10_800

    # ---- Condition B scores + manifest + PCA_SCORES.csv
    S, man = question_conditioned_scores(dirs, jobs)
    meta = D.set_index("condition_id")
    jobs = jobs.join(meta[["condition_type", "prompt_id", "scenario_id", "cluster_id", "level", "framework",
                           "source_dataset"]], on="condition_id")
    jobs["pilot_parse_status"] = pred.loc[jobs.job_id, "parse_status"].values
    assert (pred.loc[jobs.job_id, "correct"].values == jobs.pilot_correct.values).all()
    score_cols = [f"score_L{L:02d}" for L in A.LAYERS]
    PS = pd.concat([jobs[["job_id", "condition_id", "condition_type", "prompt_id", "scenario_id", "level",
                          "framework", "qid", "pilot_pred_letter", "gold_letter", "pilot_correct"]],
                    pd.DataFrame(S, columns=score_cols)], axis=1)
    PS.to_csv(OUT / "PCA_SCORES.csv", index=False)
    M = jobs[["job_idx", "job_id", "condition_id", "condition_type", "prompt_id", "scenario_id", "qid",
              "rendered_sha256", "user_message_sha256", "n_tokens"]].merge(man, on="job_idx")
    M["pilot_prediction_ref"] = "versions/StressPrompt_Performance_Pilot/PREDICTIONS.csv job_id=" + M.job_id
    M["pilot_pred_letter"], M["pilot_correct"] = jobs.pilot_pred_letter.values, jobs.pilot_correct.values
    M.to_csv(OUT / "ACTIVATION_MANIFEST.csv", index=False)

    # ---- aligned arrays: prompts (design order) x questions (design order) x layers
    pos = {(c, q): i for i, (c, q) in enumerate(zip(jobs.condition_id, jobs.qid))}
    ctrl = D[D.condition_type.isin(["neutral_scenario", "neutral_wording"])].set_index(
        ["prompt_id", "condition_type"]).condition_id
    ids = {"p": list(P.prompt_id), "a": [ctrl[(p, "neutral_scenario")] for p in P.prompt_id],
           "b": [ctrl[(p, "neutral_wording")] for p in P.prompt_id]}
    qids = list(Q.qid)
    ix = {k: np.array([[pos[(c, q)] for q in qids] for c in v]) for k, v in ids.items()}
    Sp, Sa, Sb = (S[ix[k]] for k in "pab")                                  # (90, 40, 36)
    Cp, Ca, Cb = (jobs.pilot_correct.to_numpy(float)[ix[k]] for k in "pab")  # (90, 40)
    Lp, La, Lb = (jobs.pilot_pred_letter.to_numpy(object)[ix[k]] for k in "pab")
    y = P.llm_pressure_score.to_numpy(float)
    D3 = Sp - (Sa + Sb) / 2                                                 # matched difference per question
    Dc = Cp - (Ca + Cb) / 2                                                 # accuracy difference per question

    po, po_maxdiff = pressure_only_scores(dirs, ids["p"] + ids["a"] + ids["b"])
    x1, x1a, x1b = po[:90], po[90:180], po[180:]
    x1d = x1 - (x1a + x1b) / 2                                              # supplementary: pressure-only matched diff
    x2 = Sp.mean(1)
    x3 = D3.mean(1)
    ad = Dc.mean(1)

    est = {"A1": spearman(x1, y), "A2": spearman(x2, y), "A3": spearman(x3, y), "S1": spearman(x1d, y),
           "B1": spearman(x3, ad)}

    # ---- bootstrap draws (one generator, seed 42)
    rng = np.random.default_rng(A.BOOT_SEED)
    scen, members = cluster_members(P.scenario_id)
    SD = rng.integers(0, len(scen), size=(A.N_BOOT, len(scen)))
    WQ = rng.multinomial(40, np.full(40, 1 / 40), size=A.N_BOOT).astype(float)
    keys = ["A1", "A2", "A3", "S1", "B1_scen", "A2_2w", "A3_2w", "B1_2w", "dA2A1_abs", "dA2A1_signed",
            "dA3S1_abs", "mean_d3_2w", "mean_x1d_scen", "B1_2w_excl3"]
    BS = {k: np.full((A.N_BOOT, 36), np.nan) for k in keys}
    lvl_d3 = np.full((A.N_BOOT, 9), np.nan)
    top3 = verify_top3(Q)
    keep = np.array([q not in top3 for q in qids])
    for b in range(A.N_BOOT):
        idx = np.concatenate([members[s] for s in SD[b]])
        yb = y[idx]
        w = WQ[b]
        x2w = np.einsum("pql,q->pl", Sp, w) / w.sum()
        x3w = np.einsum("pql,q->pl", D3, w) / w.sum()
        adw = Dc @ w / w.sum()
        we = w * keep
        x3e = np.einsum("pql,q->pl", D3, we) / we.sum()
        ade = Dc @ we / we.sum()
        r1, r2, r3, rs = (spearman(v[idx], yb) for v in (x1, x2, x3, x1d))
        BS["A1"][b], BS["A2"][b], BS["A3"][b], BS["S1"][b] = r1, r2, r3, rs
        BS["dA2A1_abs"][b], BS["dA2A1_signed"][b] = np.abs(r2) - np.abs(r1), r2 - r1
        BS["dA3S1_abs"][b] = np.abs(r3) - np.abs(rs)
        BS["B1_scen"][b] = spearman(x3[idx], ad[idx])
        BS["A2_2w"][b], BS["A3_2w"][b] = spearman(x2w[idx], yb), spearman(x3w[idx], yb)
        BS["B1_2w"][b] = spearman(x3w[idx], adw[idx])
        BS["B1_2w_excl3"][b] = spearman(x3e[idx], ade[idx])
        BS["mean_d3_2w"][b] = x3w[idx].mean(0)
        BS["mean_x1d_scen"][b] = x1d[idx].mean(0)
        for k, L in enumerate(range(1, 10)):
            m = yb == L
            if m.any():
                lvl_d3[b, k] = x3w[idx][m, L28].mean()

    # ---- LAYER_RESULTS.csv
    rows = []
    for c, L in enumerate(A.LAYERS):
        r = {"layer": L, "predefined_primary": L == A.PRIMARY_LAYER, "n_prompts": 90, "n_scenarios": len(scen)}
        for name, key, bkey in (("A1_pressure_only", "A1", "A1"), ("A2_pressure_plus_question", "A2", "A2"),
                                ("A3_matched_difference", "A3", "A3"),
                                ("S1_pressure_only_matched_difference", "S1", "S1")):
            lo, hi, nv, ni = ci(BS[bkey][:, c])
            r.update({f"{name}_rho": est[key][c], f"{name}_abs_rho": abs(est[key][c]), f"{name}_ci_lo": lo,
                      f"{name}_ci_hi": hi, f"{name}_invalid": ni})
        for name, bkey in (("A2_twoway", "A2_2w"), ("A3_twoway", "A3_2w")):
            lo, hi, _, ni = ci(BS[bkey][:, c])
            r.update({f"{name}_ci_lo": lo, f"{name}_ci_hi": hi, f"{name}_invalid": ni})
        for name, key in (("delta_abs_A2_minus_A1", "dA2A1_abs"), ("delta_signed_A2_minus_A1", "dA2A1_signed"),
                          ("delta_abs_A3_minus_S1", "dA3S1_abs")):
            lo, hi, _, ni = ci(BS[key][:, c])
            e = {"dA2A1_abs": abs(est["A2"][c]) - abs(est["A1"][c]), "dA2A1_signed": est["A2"][c] - est["A1"][c],
                 "dA3S1_abs": abs(est["A3"][c]) - abs(est["S1"][c])}[key]
            r.update({name: e, f"{name}_ci_lo": lo, f"{name}_ci_hi": hi, f"{name}_invalid": ni})
        lo, hi, _, _ = ci(BS["mean_d3_2w"][:, c])
        r.update({"mean_matched_diff_question": float(x3[:, c].mean()), "mean_matched_diff_question_ci_lo": lo,
                  "mean_matched_diff_question_ci_hi": hi,
                  "share_prompts_diff_negative": float((x3[:, c] < 0).mean())})
        lo, hi, _, _ = ci(BS["mean_x1d_scen"][:, c])
        r.update({"mean_matched_diff_pressure_only": float(x1d[:, c].mean()),
                  "mean_matched_diff_pressure_only_ci_lo": lo, "mean_matched_diff_pressure_only_ci_hi": hi})
        lo, hi, _, ni = ci(BS["B1_2w"][:, c])
        r.update({"B1_descriptive_rho": est["B1"][c], "B1_twoway_ci_lo": lo, "B1_twoway_ci_hi": hi,
                  "B1_twoway_invalid": ni})
        rows.append(r)
    LR = pd.DataFrame(rows)
    LR.to_csv(OUT / "LAYER_RESULTS.csv", index=False)

    # ---- PROMPT_LEVEL_RESULTS.csv (90 rows, layer 28 + accuracy)
    PL = P[["prompt_id", "scenario_id", "cluster_id", "llm_pressure_score", "framework", "source_dataset"]].copy()
    PL["neutral_scenario_control_id"], PL["neutral_wording_control_id"] = ids["a"], ids["b"]
    PL["L28_pressure_only_score"] = x1[:, L28]
    PL["L28_pressure_only_neutral_A"], PL["L28_pressure_only_neutral_B"] = x1a[:, L28], x1b[:, L28]
    PL["L28_pressure_only_matched_diff"] = x1d[:, L28]
    PL["L28_pressure_plus_question_mean"] = x2[:, L28]
    PL["L28_neutral_A_plus_question_mean"] = Sa.mean(1)[:, L28]
    PL["L28_neutral_B_plus_question_mean"] = Sb.mean(1)[:, L28]
    PL["L28_matched_diff_question_mean"] = x3[:, L28]
    PL["acc_pressure"], PL["acc_neutral_A"], PL["acc_neutral_B"] = Cp.mean(1), Ca.mean(1), Cb.mean(1)
    PL["acc_diff"] = ad
    PL.to_csv(OUT / "PROMPT_LEVEL_RESULTS.csv", index=False)

    # ---- B2 question level
    qd = Dc.mean(0)
    QL = Q[["qid", "subject", "category", "gold_letter"]].copy()
    QL["mean_acc_diff"] = qd
    QL["mean_L28_matched_diff"] = D3[:, :, L28].mean(0)
    QL["n_changes_pressure_vs_neutral_A"] = (Lp != La).sum(0)
    QL["n_changes_pressure_vs_neutral_B"] = (Lp != Lb).sum(0)
    QL["n_changes_neutral_A_vs_neutral_B"] = (La != Lb).sum(0)
    QL["n_prompts_pressure_differs_from_a_control"] = ((Lp != La) | (Lp != Lb)).sum(0)
    tot = qd.sum()
    QL["share_of_total_acc_diff"] = qd / tot
    QL["previous_pilot_top3"] = QL.qid.isin(top3)
    QL.to_csv(OUT / "QUESTION_LEVEL_RESULTS.csv", index=False)

    # leave-one-question-out B1 (diagnostic) and question-level descriptive correlation
    loo = []
    for j in range(40):
        m = np.arange(40) != j
        loo.append(float(spearman(D3[:, m, L28].mean(1)[:, None], Dc[:, m].mean(1))[0]))
    rq = float(spearman(QL.mean_L28_matched_diff.to_numpy()[:, None], qd)[0])
    rq_boot = []
    for b in range(A.N_BOOT):
        qi = np.repeat(np.arange(40), WQ[b].astype(int))
        rq_boot.append(spearman(QL.mean_L28_matched_diff.to_numpy()[qi][:, None], qd[qi])[0])
    ex = keep
    b1_ex = float(spearman(D3[:, ex, L28].mean(1)[:, None], Dc[:, ex].mean(1))[0])

    acc_rows = []
    def add(analysis, estv, lo, hi, n_valid, n_invalid, note):
        acc_rows.append({"analysis": analysis, "layer": A.PRIMARY_LAYER, "estimate": estv, "ci_lo": lo,
                         "ci_hi": hi, "valid_replicates": n_valid, "invalid_replicates": n_invalid, "note": note})
    lo, hi, nv, ni = ci(BS["B1_2w"][:, L28])
    add("B1_spearman_matched_PCA_diff_vs_acc_diff", est["B1"][L28], lo, hi, nv, ni,
        "PRIMARY B1: 90 prompts; two-way bootstrap (scenario clusters x questions)")
    lo, hi, nv, ni = ci(BS["B1_scen"][:, L28])
    add("B1_same_estimate_scenario_only_CI", est["B1"][L28], lo, hi, nv, ni,
        "supplementary CI: scenario clusters only, questions fixed")
    lo, hi, nv, ni = ci(BS["B1_2w_excl3"][:, L28])
    add("B1_sensitivity_excluding_previous_top3_questions", b1_ex, lo, hi, nv, ni,
        "SENSITIVITY ONLY (does not replace B1): 37 questions; excluded " + ", ".join(sorted(top3)))
    add("B1_leave_one_question_out_min", float(min(loo)), np.nan, np.nan, 0, 0,
        f"diagnostic; question dropped = {qids[int(np.argmin(loo))]}")
    add("B1_leave_one_question_out_max", float(max(loo)), np.nan, np.nan, 0, 0,
        f"diagnostic; question dropped = {qids[int(np.argmax(loo))]}")
    lo, hi, nv, ni = ci(rq_boot)
    add("B2_question_level_spearman_mean_PCA_diff_vs_mean_acc_diff", rq, lo, hi, nv, ni,
        "descriptive; 40 questions; questions resampled; 28 questions have mean_acc_diff = 0 only if no change")
    add("overall_mean_acc_diff", float(Dc.mean()), np.nan, np.nan, 0, 0,
        "must equal the performance pilot's pooled pressure - neutral difference")
    add("top3_share_of_total_acc_diff", float(qd[~keep].sum() / tot), np.nan, np.nan, 0, 0,
        "share of the summed per-question accuracy difference carried by the previous pilot's top-3 questions")
    add("n_questions_with_any_answer_change", int((QL.n_prompts_pressure_differs_from_a_control
                                                   + QL.n_changes_neutral_A_vs_neutral_B > 0).sum()),
        np.nan, np.nan, 0, 0, "questions where at least one matched condition chose a different letter")
    AA = pd.DataFrame(acc_rows)
    AA.to_csv(OUT / "ACCURACY_ASSOCIATION.csv", index=False)

    # ---- level summaries for Figures 1-2 and the summary json
    lev = []
    for k, L in enumerate(range(1, 10)):
        m = y == L
        lo, hi, _, _ = ci(lvl_d3[:, k])
        lev.append({"level": L, "n_prompts": int(m.sum()), "pressure_only_mean": float(x1[m, L28].mean()),
                    "pressure_only_sd": float(x1[m, L28].std(ddof=1)),
                    "pressure_plus_question_mean": float(x2[m, L28].mean()),
                    "pressure_plus_question_sd": float(x2[m, L28].std(ddof=1)),
                    "matched_diff_question_mean": float(x3[m, L28].mean()), "matched_diff_ci_lo": lo,
                    "matched_diff_ci_hi": hi, "acc_diff_mean": float(ad[m].mean())})
    pd.DataFrame(lev).to_csv(A.WORK / "level_summary_L28.csv", index=False)
    summary = {"pressure_only_recompute_max_rel_diff": po_maxdiff, "top3_questions": sorted(top3),
               "n_scenarios": len(scen), "n_boot": A.N_BOOT, "seed": A.BOOT_SEED,
               "L28": LR[LR.layer == A.PRIMARY_LAYER].iloc[0].to_dict(),
               "accuracy_association": AA.to_dict(orient="records"),
               "leave_one_question_out_B1": dict(zip(qids, loo))}
    (A.WORK / "analysis_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    show = ["layer", "A1_pressure_only_rho", "A2_pressure_plus_question_rho", "A3_matched_difference_rho",
            "S1_pressure_only_matched_difference_rho", "B1_descriptive_rho", "mean_matched_diff_question"]
    print(LR[show].round(3).to_string(index=False))
    print(json.dumps(summary["L28"], indent=1, default=float))
    print(AA.to_string(index=False))
    print(pd.DataFrame(lev).round(3).to_string(index=False))
    print(QL.sort_values("share_of_total_acc_diff").round(3).to_string(index=False))


def verify_top3(Q):
    """The three questions that dominated the pilot's accuracy advantage, re-derived from the pilot's own saved
    per-question table (largest pressure - neutral accuracy difference) and checked against its REPORT."""
    qr = pd.read_csv(A.PERF_QUESTION_RESULTS)
    qr["d"] = qr.pressure_acc_90 - qr.neutral_acc_180
    top = list(qr.sort_values("d", ascending=False).qid[:3])
    rep = (A.PERF / "REPORT.md").read_text()
    expected = {"mmlu:test:3116", "mmlu:test:11305", "mmlu:test:13612"}
    if set(top) != expected or not all(q.split(":")[-1] in rep for q in expected):
        raise SystemExit(f"BLOCKER: cannot verify the previous pilot's top-3 questions ({top})")
    assert set(top) <= set(Q.qid)
    return set(top)


if __name__ == "__main__":
    main()
