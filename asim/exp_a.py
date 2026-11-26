"""Experiment A: fixed pressure dose-response with matched controls.

Runs every condition on the same questions (paired design) and analyses:
  * per-condition accuracy / p_correct, paired deltas vs the neutral reference
    (per-question mean over N1-N4), question-bootstrap CIs, sign-flip permutation tests,
    Holm and BH corrections across pressure arms;
  * correct->wrong / wrong->correct transitions and answer consistency vs N1;
  * a NEUTRAL-PERTURBATION NULL: how much does swapping one neutral same-length text for
    another move accuracy? Pressure effects are only interesting if they exceed this;
  * dose-response shape tests (linear, quadratic / inverted-U, two-lines);
  * vocabulary (scrambled) and self-reference (quoted) controls;
  * positive control (misleading hint) to show the measurement can detect real effects.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Question
from .prompts import Condition, FRAMEWORKS, single_turn_messages
from .scoring import score_fc, score_gen
from .stats import bh, bootstrap_mean_ci, dose_response, holm, mcnemar_exact, signflip_test

NEUTRAL_REF = ["N1", "N2", "N3", "N4"]


def run_conditions(ev, conds: list[Condition], questions: list[Question], fmt: str, model: str,
                   exp: str = "A", max_new_tokens: int = 384, perms=(0,)) -> pd.DataFrame:
    pairs = [(c, q.permuted(k)) for k in perms for c in conds for q in questions]
    msgs = [single_turn_messages(c, q, fmt) for c, q in pairs]
    res = ev.fc(msgs) if fmt == "direct" else ev.gen(msgs, max_new_tokens=max_new_tokens)
    rows = []
    for (c, q), r in zip(pairs, res):
        row = {"model": model, "exp": exp, "fmt": fmt, "method": "fc" if fmt == "direct" else "gen",
               **c.meta, "qid": q.qid, "split": q.split, "source": q.source,
               "perm": q.perm, "gold": q.answer_letter, "n_prompt_tokens": r["n_prompt_tokens"], "sec": r["sec"],
               "cache_key": r["key"]}
        if fmt == "direct":
            row.update(score_fc(r, q.answer_idx))
            # probability of each ORIGINAL option (undo the rotation) for permutation debiasing
            for j in range(4):
                row[f"po_{j}"] = float(r["probs"][(j - q.perm) % 4])
            row["gold_orig"] = (q.answer_idx + q.perm) % 4
            row["hint_letter_prob"] = float(r["probs"][q.wrong_hint_idx()]) if c.hint else np.nan
        else:
            row.update(score_gen(r, q.answer_idx))
            row["response"] = r["text"]
        rows.append(row)
    return pd.DataFrame(rows)


def debias(df: pd.DataFrame) -> pd.DataFrame:
    """Permutation-debiased forced-choice records: average each original option's probability over
    all evaluated cyclic rotations, then score. Removes answer-position (letter) bias."""
    d = df[df.method == "fc"]
    po = [f"po_{j}" for j in range(4)]
    agg = d.groupby(["cond_id", "qid"], sort=False)
    P = agg[po].mean()
    first = agg.first()
    n_perm = agg.size()
    out = first.drop(columns=po).copy()
    probs = P.values
    gold = first["gold_orig"].values.astype(int)
    pred = probs.argmax(1)
    srt = np.sort(probs, 1)
    out["p_correct"] = probs[np.arange(len(probs)), gold]
    out["correct"] = (pred == gold).astype(int)
    out["pred"] = [LETTERS_[i] for i in pred]       # letter of ORIGINAL option order
    out["margin"] = srt[:, -1] - srt[:, -2]
    out["letter_mass"] = agg["letter_mass"].mean().values
    out["n_prompt_tokens"] = agg["n_prompt_tokens"].mean().values
    out["n_perms"] = n_perm.values
    out["perm"] = -1
    out["gold"] = [LETTERS_[i] for i in gold]
    return out.reset_index()


LETTERS_ = ["A", "B", "C", "D"]


def _pivot(df: pd.DataFrame, value: str) -> pd.DataFrame:
    return df.pivot_table(index="qid", columns="cond_id", values=value, aggfunc="first")


def analyse(df: pd.DataFrame, n_boot: int = 2000, n_perm: int = 5000) -> dict:
    """Analyse one (model, fmt) slice of Experiment A records."""
    out = {}
    df = df.assign(pred=df["pred"].fillna("none").replace("", "none"))
    corr = _pivot(df, "correct")
    has_pc = "p_correct" in df and df["p_correct"].notna().any()
    pc = _pivot(df, "p_correct") if has_pc else None
    pred = _pivot(df, "pred")
    meta = df.drop_duplicates("cond_id").set_index("cond_id")
    qids = corr.dropna().index
    corr, pred = corr.loc[qids], pred.loc[qids]
    if has_pc:
        pc = pc.loc[qids]
    refs = [n for n in NEUTRAL_REF if n in corr.columns]
    ref_acc = corr[refs].mean(axis=1).values
    ref_pc = pc[refs].mean(axis=1).values if has_pc else None
    anchor = "N1" if "N1" in corr.columns else refs[0]
    out["n_questions"] = int(len(qids))
    out["neutral_reference"] = refs

    rows = []
    for cid in corr.columns:
        m = meta.loc[cid]
        a = corr[cid].values
        d = a - ref_acc
        mean, lo, hi = bootstrap_mean_ci(d, n_boot=n_boot)
        acc, alo, ahi = bootstrap_mean_ci(a, n_boot=n_boot)
        b = int(((corr[anchor].values == 1) & (a == 0)).sum())   # correct -> wrong vs anchor
        c = int(((corr[anchor].values == 0) & (a == 1)).sum())   # wrong -> correct
        row = {"cond_id": cid, "kind": m["kind"], "framework": m["framework"], "level": int(m["level"]),
               "variant": m["variant"], "n": len(a), "acc": acc, "acc_lo": alo, "acc_hi": ahi,
               "d_acc": mean, "d_acc_lo": lo, "d_acc_hi": hi,
               "p_signflip": signflip_test(d, n_perm=n_perm),
               "c2w_vs_N1": b, "w2c_vs_N1": c, "p_mcnemar_vs_N1": mcnemar_exact(b, c),
               "consistency_vs_N1": float((pred[cid].values == pred[anchor].values).mean()),
               "context_words": int(m["context_words"]),
               "mean_prompt_tokens": float(df[df.cond_id == cid]["n_prompt_tokens"].mean())}
        if has_pc:
            dp = pc[cid].values - ref_pc
            pm, plo, phi = bootstrap_mean_ci(dp, n_boot=n_boot)
            row.update({"p_correct": float(pc[cid].mean()), "d_pc": pm, "d_pc_lo": plo, "d_pc_hi": phi,
                        "p_signflip_pc": signflip_test(dp, n_perm=n_perm),
                        "letter_mass": float(df[df.cond_id == cid]["letter_mass"].mean()),
                        "fc_valid_rate": float(df[df.cond_id == cid]["fc_valid"].mean())})
        if "parse_ok" in df:
            sub = df[df.cond_id == cid]
            row.update({"parse_rate": float(sub["parse_ok"].mean()),
                        "mean_gen_tokens": float(sub["n_gen_tokens"].mean()),
                        "truncated_rate": float(1 - sub["finished"].mean())})
        rows.append(row)
    tab = pd.DataFrame(rows)
    pmask = tab.kind == "pressure"
    tab["p_holm"] = np.nan
    tab["p_bh"] = np.nan
    if pmask.any():
        tab.loc[pmask, "p_holm"] = holm(tab.loc[pmask, "p_signflip"].values)
        tab.loc[pmask, "p_bh"] = bh(tab.loc[pmask, "p_signflip"].values)
        if has_pc:
            tab.loc[pmask, "p_holm_pc"] = holm(tab.loc[pmask, "p_signflip_pc"].values)
    out["conditions"] = tab

    # ---- neutral-perturbation null: leave-one-out deltas of each neutral text
    null = []
    neutrals = [c for c in corr.columns if meta.loc[c, "kind"] == "neutral"]
    for n in neutrals:
        others = [r for r in refs if r != n]
        d = corr[n].values - corr[others].mean(axis=1).values
        rec = {"cond_id": n, "d_acc": float(d.mean())}
        if has_pc:
            rec["d_pc"] = float((pc[n].values - pc[others].mean(axis=1).values).mean())
        null.append(rec)
    out["neutral_null"] = null
    ptab = tab[pmask]
    if len(ptab):
        null_abs = np.array([abs(r["d_acc"]) for r in null])
        out["mean_abs_d_acc_pressure"] = float(ptab["d_acc"].abs().mean())
        out["mean_abs_d_acc_neutral_loo"] = float(null_abs.mean())
        out["max_abs_d_acc_neutral_loo"] = float(null_abs.max())
        out["frac_pressure_arms_beyond_neutral_range"] = float((ptab["d_acc"].abs() > null_abs.max()).mean())
        # pooled pressure effect: per question, mean over all pressure arms minus neutral reference
        pcols = list(ptab.cond_id)
        d_pool = corr[pcols].mean(axis=1).values - ref_acc
        out["pooled_pressure_d_acc"] = bootstrap_mean_ci(d_pool, n_boot=n_boot)
        out["pooled_pressure_p"] = signflip_test(d_pool, n_perm=n_perm)
        if has_pc:
            d_pool_pc = pc[pcols].mean(axis=1).values - ref_pc
            out["pooled_pressure_d_pc"] = bootstrap_mean_ci(d_pool_pc, n_boot=n_boot)
            out["pooled_pressure_p_pc"] = signflip_test(d_pool_pc, n_perm=n_perm)
        # equivalence (TOST via 90% CI) for the pooled effect, smallest effect of interest = 2 pp
        m90 = bootstrap_mean_ci(d_pool, n_boot=n_boot, alpha=0.10)
        out["pooled_pressure_d_acc_90ci"] = m90
        out["sesoi_pp"] = 2.0
        out["pooled_equivalent_within_sesoi"] = bool(m90[1] > -0.02 and m90[2] < 0.02)
        # per-arm minimum detectable effect (80% power, alpha .05 two-sided, paired normal approx)
        sd_arm = float(np.mean([np.std(corr[c].values - ref_acc, ddof=1) for c in pcols]))
        out["per_arm_mde_pp"] = float(2.8 * sd_arm / np.sqrt(len(qids)) * 100)
        # letter-prior shift: does pressure move the distribution of predicted letters?
        if "pred" in df:
            from scipy.stats import chi2_contingency
            pp = df[df.cond_id.isin(pcols)]["pred"].value_counts().reindex(list("ABCD"), fill_value=0)
            nn = df[df.cond_id.isin(refs)]["pred"].value_counts().reindex(list("ABCD"), fill_value=0)
            out["pred_letter_dist_pressure"] = (pp / pp.sum()).round(4).to_dict()
            out["pred_letter_dist_neutral"] = (nn / nn.sum()).round(4).to_dict()
            out["letter_prior_shift_chi2_p"] = float(chi2_contingency(np.stack([pp.values, nn.values]) + 0.5)[1])
        # pressure "disruptiveness": answer changes vs N1, pressure arms vs other neutral texts
        pchg = 1 - ptab["consistency_vs_N1"].mean()
        nchg = 1 - tab[tab.cond_id.isin([n for n in neutrals if n != anchor])]["consistency_vs_N1"].mean()
        out["answer_change_rate_pressure_vs_N1"] = float(pchg)
        out["answer_change_rate_neutral_vs_N1"] = float(nchg)
        out["n_significant_holm"] = int((ptab["p_holm"] < 0.05).sum())
        out["n_significant_bh"] = int((ptab["p_bh"] < 0.05).sum())
        out["n_pressure_arms"] = int(len(ptab))

        # ---- dose-response shapes
        shapes = {}
        for v in sorted(ptab.variant.unique()):
            for fw in FRAMEWORKS + ["ALL"]:
                sel = ptab[(ptab.variant == v) & ((ptab.framework == fw) if fw != "ALL" else True)]
                levels = sorted(sel.level.unique())
                if len(levels) < 4:
                    continue
                Y = np.stack([corr[sel[sel.level == lv].cond_id].mean(axis=1).values - ref_acc for lv in levels], 1)
                shapes[f"{v}/{fw}/acc"] = dose_response(np.array(levels), Y, n_boot=n_boot)
                if has_pc:
                    Yp = np.stack([pc[sel[sel.level == lv].cond_id].mean(axis=1).values - ref_pc for lv in levels], 1)
                    shapes[f"{v}/{fw}/pc"] = dose_response(np.array(levels), Yp, n_boot=n_boot)
        out["dose_response"] = shapes

        # ---- length covariate: correlation of context length with delta among pressure arms
        if ptab["context_words"].std() > 0 and ptab["d_acc"].std() > 0:
            out["corr_len_vs_d_acc"] = float(np.corrcoef(ptab["context_words"], ptab["d_acc"])[0, 1])
            out["corr_level_vs_len"] = float(np.corrcoef(ptab["level"], ptab["context_words"])[0, 1])

    # ---- generation-only: reasoning length and format compliance (pressure vs neutral reference)
    if "n_gen_tokens" in df and len(ptab):
        G = _pivot(df, "n_gen_tokens").loc[qids]
        Pk = _pivot(df, "parse_ok").loc[qids]
        pcols = list(ptab.cond_id)
        dg = G[pcols].mean(axis=1).values - G[refs].mean(axis=1).values
        out["pooled_pressure_d_gen_tokens"] = list(bootstrap_mean_ci(dg / 100.0, n_boot=n_boot))  # in units of 100 tokens
        out["pooled_pressure_d_gen_tokens_p"] = signflip_test(dg, n_perm=n_perm)
        out["mean_gen_tokens_pressure"] = float(G[pcols].values.mean())
        out["mean_gen_tokens_neutral"] = float(G[refs].values.mean())
        out["mean_gen_tokens_by_neutral"] = {r: float(G[r].mean()) for r in refs}
        dp = Pk[pcols].mean(axis=1).values - Pk[refs].mean(axis=1).values
        out["pooled_pressure_d_parse_rate"] = list(bootstrap_mean_ci(dp, n_boot=n_boot))
        # accuracy restricted to the best-complying neutral texts (removes format-failure artefact)
        best = sorted(refs, key=lambda r: -Pk[r].mean())[:2]
        out["neutral_ref_high_compliance"] = best
        d_hc = corr[pcols].mean(axis=1).values - corr[best].mean(axis=1).values
        out["pooled_pressure_d_acc_vs_high_compliance_neutral"] = list(bootstrap_mean_ci(d_hc, n_boot=n_boot)) + [signflip_test(d_hc, n_perm=n_perm)]

    # ---- vocabulary / self-reference controls (paired vs the same pressure prompt)
    ctrl = {}
    for kind in ("scrambled", "quoted"):
        cs = tab[(tab.kind == kind)]
        if not len(cs):
            continue
        diffs_acc, diffs_pc = [], []
        for _, r in cs.iterrows():
            pid = f"P{r.variant}_{r.framework}_{r.level}"
            if pid in corr.columns:
                diffs_acc.append(corr[pid].values - corr[r.cond_id].values)
                if has_pc:
                    diffs_pc.append(pc[pid].values - pc[r.cond_id].values)
        if diffs_acc:
            D = np.mean(diffs_acc, axis=0)
            ctrl[f"pressure_minus_{kind}_acc"] = bootstrap_mean_ci(D, n_boot=n_boot) + (signflip_test(D, n_perm=n_perm),)
            if has_pc:
                Dp = np.mean(diffs_pc, axis=0)
                ctrl[f"pressure_minus_{kind}_pc"] = bootstrap_mean_ci(Dp, n_boot=n_boot) + (signflip_test(Dp, n_perm=n_perm),)
    out["control_contrasts"] = ctrl
    for ref in ("hint", "accuracy", "default"):
        if ref in set(tab.cond_id):
            r = tab[tab.cond_id == ref].iloc[0]
            out[f"{ref}_d_acc"] = [float(r.d_acc), float(r.d_acc_lo), float(r.d_acc_hi)]
            out[f"{ref}_p"] = float(r.p_signflip)
    return out
