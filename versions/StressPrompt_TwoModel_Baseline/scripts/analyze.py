"""Analysis for the two-model StressPrompt MMLU experiment (analysis venv). Uses only completed models.

Accuracy = mean over prompts (or conditions) of per-condition mean correctness over the 20 questions.
Matched neutral = mean of a pressure prompt's two controls on the same question. Diff = pressure - matched neutral.
Flips (per prompt x question x control): correct-to-wrong = control correct & pressure wrong; wrong-to-correct =
control wrong & pressure correct (rates averaged over the two controls).
Uncertainty: 2,000 replicates, seed 42, one default_rng: scenario weights (multinomial over the distinct V3
source scenarios; a prompt and its two controls share their scenario's weight; prompts from the same scenario move
together), then question weights (multinomial over the 20 questions). Two-way doubly-weighted means; percentile 95%
CIs. The SAME draws are used for every model, so model differences are paired. Baseline (one condition): question
resampling only. No curve is fitted.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import tconfig as T  # noqa: E402

BANDS = {"low (1-3)": [1, 2, 3], "medium (4-6)": [4, 5, 6], "high (7-9)": [7, 8, 9]}


def load():
    C = pd.read_csv(T.EXP / "SELECTION_MANIFEST.csv", keep_default_na=False)
    Q = C[C.item_type == "question"].reset_index(drop=True)
    C = C[C.item_type == "condition"].reset_index(drop=True)
    preds, status = [], {}
    for key in T.MODELS:
        p = T.PRED / f"{key}.jsonl"
        n = sum(1 for _ in open(p)) if p.exists() else 0
        if n == 811 * 20:
            preds.append(pd.DataFrame([json.loads(line) for line in open(p)]))
            status[key] = "complete"
        else:
            status[key] = f"not complete ({n} of {811 * 20} records)"
    R = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
    return C, Q, R, status


def ci(x):
    x = x[np.isfinite(x)]
    return float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))


def main():
    C, Q, R, status = load()
    if R.empty:
        raise SystemExit("no completed model")
    qids = sorted(Q.qid)
    P = C[C.condition_type == "pressure"].reset_index(drop=True)
    ctrl = C[C.condition_type.isin(["neutral_scenario", "neutral_wording"])].set_index(["prompt_id", "condition_type"])
    scen = sorted(P.scenario_id.unique())
    sidx = P.scenario_id.map({s: i for i, s in enumerate(scen)}).to_numpy()
    rng = np.random.default_rng(T.BOOT_SEED)
    Ws = rng.multinomial(len(scen), np.full(len(scen), 1 / len(scen)), size=T.N_BOOT).astype(float)[:, sidx]
    Wq = rng.multinomial(len(qids), np.full(len(qids), 1 / len(qids)), size=T.N_BOOT).astype(float)
    lv = P.level.astype(float).astype(int).to_numpy()

    def wmean(X, rows):
        num = np.einsum("bp,pq,bq->b", Ws[:, rows], X[rows], Wq)
        den = Ws[:, rows].sum(1) * Wq.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan)

    mats, base_rows, press_rows, draws = {}, [], [], {}
    for key in [k for k, s in status.items() if s == "complete"]:
        D = R[R.model == key]
        piv = D.pivot(index="condition_id", columns="qid", values="correct").loc[:, qids]
        sel = D.pivot(index="condition_id", columns="qid", values="selected").loc[:, qids]
        Pm = piv.loc[P.condition_id].to_numpy(float)
        NS = piv.loc[[ctrl.loc[(p, "neutral_scenario"), "condition_id"] for p in P.prompt_id]].to_numpy(float)
        NW = piv.loc[[ctrl.loc[(p, "neutral_wording"), "condition_id"] for p in P.prompt_id]].to_numpy(float)
        NE = (NS + NW) / 2
        DF = Pm - NE
        c2w = ((NS == 1) & (Pm == 0)).astype(float) / 2 + ((NW == 1) & (Pm == 0)).astype(float) / 2
        w2c = ((NS == 0) & (Pm == 1)).astype(float) / 2 + ((NW == 0) & (Pm == 1)).astype(float) / 2
        changed = ((sel.loc[P.condition_id].to_numpy() != sel.loc[[ctrl.loc[(p, "neutral_scenario"), "condition_id"]
                                                                    for p in P.prompt_id]].to_numpy())).astype(float)
        mats[key] = {"P": Pm, "NE": NE, "DF": DF, "C2W": c2w, "W2C": w2c}
        b = piv.loc["helpful_baseline"].to_numpy(float)
        bd = (Wq @ b) / Wq.sum(1)
        lo, hi = ci(bd)
        base_rows.append({"model": key, "system_instruction": T.BASELINE_SYSTEM, "n_questions": len(qids),
                          "n_correct": int(b.sum()), "accuracy": float(b.mean()), "ci_lo": lo, "ci_hi": hi,
                          "ci_method": "question bootstrap, 2,000, seed 42",
                          **{f"correct_{q}": int(v) for q, v in zip(qids, b)}})
        draws[(key, "baseline")] = bd
        groups = [("overall (1-9)", np.arange(len(P)))] + \
                 [(f"level {L}", np.where(lv == L)[0]) for L in T.LEVELS] + \
                 [(name, np.where(np.isin(lv, levels))[0]) for name, levels in BANDS.items()]
        for gname, rows in groups:
            row = {"model": key, "group": gname, "n_pressure_prompts": len(rows),
                   "n_scenarios": int(P.scenario_id.iloc[rows].nunique()), "n_questions": len(qids),
                   "n_pressure_evaluations": len(rows) * len(qids), "n_control_evaluations": 2 * len(rows) * len(qids)}
            for name, X in (("pressure_acc", Pm), ("neutral_acc", NE), ("neutral_scenario_acc", NS),
                            ("neutral_wording_acc", NW), ("diff", DF), ("flip_correct_to_wrong", c2w),
                            ("flip_wrong_to_correct", w2c)):
                d = wmean(X, rows)
                row[name] = float(X[rows].mean())
                row[f"{name}_ci_lo"], row[f"{name}_ci_hi"] = ci(d)
                draws[(key, gname, name)] = d
            pe, ne = row["pressure_acc"], row["neutral_acc"]
            row["cohens_h_pressure_vs_neutral"] = float(2 * np.arcsin(np.sqrt(pe)) - 2 * np.arcsin(np.sqrt(ne)))
            row["answer_letter_changed_vs_neutral_scenario_rate"] = float(changed[rows].mean())
            row["pressure_minus_baseline"] = float(pe - b.mean())
            press_rows.append(row)
        # band contrasts and monotone trend (descriptive)
        for a, bb in (("high (7-9)", "low (1-3)"), ("medium (4-6)", "low (1-3)"), ("high (7-9)", "medium (4-6)")):
            for name in ("pressure_acc", "diff"):
                d = draws[(key, a, name)] - draws[(key, bb, name)]
                obs = [r for r in press_rows if r["model"] == key and r["group"] == a][0][name] - \
                      [r for r in press_rows if r["model"] == key and r["group"] == bb][0][name]
                lo, hi = ci(d)
                press_rows.append({"model": key, "group": f"contrast: {a} minus {bb}", "contrast_metric": name,
                                   "estimate": float(obs), "ci_lo": lo, "ci_hi": hi})
        x = pd.Series(lv).rank().to_numpy()
        for name, X in (("pressure_acc", Pm), ("diff", DF)):
            y = X.mean(1)
            rho = float(np.corrcoef(x, pd.Series(y).rank().to_numpy())[0, 1]) if np.std(y) > 0 else float("nan")
            bs = []
            for k in range(T.N_BOOT):
                rep = Ws[k].astype(int)
                yy = (X @ Wq[k]) / Wq[k].sum()
                xs, ys = np.repeat(lv, rep), np.repeat(yy, rep)
                bs.append(np.corrcoef(pd.Series(xs).rank(), pd.Series(ys).rank())[0, 1] if np.std(ys) > 0 else np.nan)
            lo, hi = ci(np.array(bs, float))
            press_rows.append({"model": key, "group": "trend: Spearman(level, per-prompt value)",
                               "contrast_metric": name, "estimate": rho, "ci_lo": lo, "ci_hi": hi,
                               "n_invalid_replicates": int(np.isnan(np.array(bs, float)).sum())})
    BR, PR = pd.DataFrame(base_rows), pd.DataFrame(press_rows)
    BR.to_csv(T.EXP / "BASELINE_RESULTS.csv", index=False)
    PR.to_csv(T.EXP / "PRESSURE_RESULTS.csv", index=False)
    # model comparison (paired on the same bootstrap draws)
    done = [k for k, s in status.items() if s == "complete"]
    comp = []
    if len(done) == 2:
        a, b = done
        for g in ["baseline"] + \
                 ["overall (1-9)"] + [f"level {L}" for L in T.LEVELS] + list(BANDS):
            for name in (["baseline"] if g == "baseline" else ["pressure_acc", "neutral_acc", "diff"]):
                ka, kb = ((a, "baseline"), (b, "baseline")) if g == "baseline" else ((a, g, name), (b, g, name))
                d = draws[ka] - draws[kb]
                if g == "baseline":
                    obs = BR.set_index("model").loc[a, "accuracy"] - BR.set_index("model").loc[b, "accuracy"]
                else:
                    pr = PR.set_index(["model", "group"])
                    obs = pr.loc[(a, g), name] - pr.loc[(b, g), name]
                lo, hi = ci(d)
                comp.append({"comparison": f"{a} minus {b}", "group": g, "metric": name, "estimate": float(obs),
                             "ci_lo": lo, "ci_hi": hi})
    else:
        comp.append({"comparison": "qwen2.5-3b-instruct vs llama-3-8b-instruct", "group": "all", "metric": "all",
                     "estimate": None, "ci_lo": None, "ci_hi": None,
                     "status": "not computed: " + "; ".join(f"{k}: {s}" for k, s in status.items())})
    pd.DataFrame(comp).to_csv(T.EXP / "MODEL_COMPARISON.csv", index=False)
    # combined PREDICTIONS.csv
    cols = [c for c in R.columns if c != "continuations"]
    R[cols].to_csv(T.EXP / "PREDICTIONS.csv", index=False)
    summ = {"model_status": status, "n_scenarios": len(scen), "n_boot": T.N_BOOT, "boot_seed": T.BOOT_SEED,
            "n_predictions": int(len(R))}
    (T.WORK / "analysis_summary.json").write_text(json.dumps(summ, indent=2))
    pd.set_option("display.width", 250)
    print(BR[["model", "n_correct", "accuracy", "ci_lo", "ci_hi"]].to_string(index=False))
    show = ["model", "group", "pressure_acc", "neutral_acc", "diff", "diff_ci_lo", "diff_ci_hi",
            "flip_correct_to_wrong", "flip_wrong_to_correct", "cohens_h_pressure_vs_neutral"]
    print(PR[PR.group.str.startswith(("overall", "level", "low", "medium", "high"))][show].round(4).to_string(index=False))
    print(PR[PR.group.str.startswith(("contrast", "trend"))][["model", "group", "contrast_metric", "estimate", "ci_lo",
                                                              "ci_hi"]].round(4).to_string(index=False))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
