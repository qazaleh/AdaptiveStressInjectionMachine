"""Descriptive analysis of the SmolLM2 pressure pilot, with the identical computation on the existing Qwen 200Q
answers for the same 18 conditions x 200 questions. No significance tests, no trend claims (2 prompts per level).

  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python versions/SmolLM2_Pressure_Pilot/analyze.py

Definitions (per model):
  matched neutral = mean of a prompt's two controls on the same question; diff = pressure - matched neutral.
  flips (per prompt x question x control): wrong->correct = control wrong & pressure correct; correct->wrong = control
  correct & pressure wrong. Flips vs helpful: same, with the helpful baseline as reference.
  invalid answers count as incorrect and as their own "INVALID" letter.
Writes RESULTS.json and RESULTS.txt in this directory only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LET = ["A", "B", "C", "D", "INVALID"]


def load():
    S = pd.read_csv(HERE / "SELECTION.csv", keep_default_na=False)
    sm = pd.read_csv(HERE / "PREDICTIONS.csv", keep_default_na=False)
    smh = pd.read_csv(ROOT / "versions/SmolLM2_Baseline_200Q/PREDICTIONS_b16.csv", keep_default_na=False)
    qw_all = pd.read_csv(ROOT / "versions/StressPrompt_Performance_200Q/PREDICTIONS_COMBINED.csv", keep_default_na=False)
    qw = qw_all[qw_all.condition_id.isin(S.condition_id)].copy()
    qwh = qw_all[qw_all.condition_type == "helpful_baseline"].copy()
    qids = list(smh.qid)
    assert len(qw) == 18 * 200 and set(qw.qid) == set(qids)
    return S, qids, {"smollm2-1.7b": (sm, smh), "qwen2.5-3b": (qw, qwh)}


def letters(df):
    return df.pred_letter.where(df.parse_status == "valid", "INVALID").replace("", "INVALID")


def analyze(S, qids, R, H):
    R = R.assign(correct=R.correct.astype(int), let=letters(R))
    H = H.assign(correct=H.correct.astype(int), let=letters(H)).set_index("qid").loc[qids]
    C = R.pivot(index="condition_id", columns="qid", values="correct").loc[:, qids]
    L = R.pivot(index="condition_id", columns="qid", values="let").loc[:, qids]
    h = H.correct.to_numpy()
    P = S[S.condition_type == "pressure"].reset_index(drop=True)
    cid = lambda p, t: S[(S.prompt_id == p) & (S.condition_type == t)].condition_id.iloc[0]  # noqa: E731
    out = {"helpful_accuracy": float(h.mean()), "helpful_n_correct": int(h.sum()),
           "helpful_invalid": int((H.let == "INVALID").sum())}
    # 1. accuracy by condition
    out["by_condition"] = [{"condition_id": r.condition_id, "type": r.condition_type, "prompt_id": r.prompt_id,
                            "level": int(r.level), "accuracy": float(C.loc[r.condition_id].mean()),
                            "n_correct": int(C.loc[r.condition_id].sum()),
                            "n_invalid": int((L.loc[r.condition_id] == "INVALID").sum())} for r in S.itertuples()]
    # 2./3. per prompt
    rows, D_all, W2C, C2W, HW2C, HC2W = [], [], [], [], [], []
    for p in P.itertuples():
        pc = C.loc[p.condition_id].to_numpy()
        ns, nw = C.loc[cid(p.prompt_id, "neutral_scenario")].to_numpy(), C.loc[cid(p.prompt_id, "neutral_wording")].to_numpy()
        d = pc - (ns + nw) / 2
        w2c = int(((ns == 0) & (pc == 1)).sum() + ((nw == 0) & (pc == 1)).sum())
        c2w = int(((ns == 1) & (pc == 0)).sum() + ((nw == 1) & (pc == 0)).sum())
        hw2c, hc2w = int(((h == 0) & (pc == 1)).sum()), int(((h == 1) & (pc == 0)).sum())
        rows.append({"prompt_id": p.prompt_id, "level": int(p.level), "pressure_acc": float(pc.mean()),
                     "neutral_scenario_acc": float(ns.mean()), "neutral_wording_acc": float(nw.mean()),
                     "matched_neutral_acc": float(((ns + nw) / 2).mean()), "pressure_minus_neutral": float(d.mean()),
                     "pressure_minus_helpful": float(pc.mean() - h.mean()),
                     "neutral_minus_helpful": float(((ns + nw) / 2).mean() - h.mean()),
                     "flips_vs_controls_w2c": w2c, "flips_vs_controls_c2w": c2w,
                     "flips_vs_helpful_w2c": hw2c, "flips_vs_helpful_c2w": hc2w,
                     "letter_changed_vs_neutral_scenario": int((L.loc[p.condition_id] != L.loc[cid(p.prompt_id, "neutral_scenario")]).sum()),
                     "letter_changed_vs_neutral_wording": int((L.loc[p.condition_id] != L.loc[cid(p.prompt_id, "neutral_wording")]).sum())})
        D_all.append(d)
    out["by_prompt"] = rows
    pr = pd.DataFrame(rows)
    out["by_level"] = pr.groupby("level")[["pressure_acc", "matched_neutral_acc", "pressure_minus_neutral",
                                          "pressure_minus_helpful", "neutral_minus_helpful",
                                          "flips_vs_controls_w2c", "flips_vs_controls_c2w"]] \
        .agg({"pressure_acc": "mean", "matched_neutral_acc": "mean", "pressure_minus_neutral": "mean",
              "pressure_minus_helpful": "mean", "neutral_minus_helpful": "mean",
              "flips_vs_controls_w2c": "sum", "flips_vs_controls_c2w": "sum"}).round(4).to_dict("index")
    ctrl_ids = S[S.condition_type != "pressure"].condition_id
    out["overall"] = {"pressure_acc": float(C.loc[P.condition_id].to_numpy().mean()),
                      "neutral_scenario_acc": float(C.loc[S[S.condition_type == "neutral_scenario"].condition_id].to_numpy().mean()),
                      "neutral_wording_acc": float(C.loc[S[S.condition_type == "neutral_wording"].condition_id].to_numpy().mean()),
                      "neutral_acc": float(C.loc[ctrl_ids].to_numpy().mean()),
                      "pressure_minus_neutral": float(np.mean(D_all)),
                      "pressure_minus_helpful": float(C.loc[P.condition_id].to_numpy().mean() - h.mean()),
                      "neutral_minus_helpful": float(C.loc[ctrl_ids].to_numpy().mean() - h.mean()),
                      "flips_vs_controls_w2c": int(pr.flips_vs_controls_w2c.sum()),
                      "flips_vs_controls_c2w": int(pr.flips_vs_controls_c2w.sum()),
                      "n_flip_comparisons": 6 * 200 * 2,
                      "flips_vs_helpful_w2c": int(pr.flips_vs_helpful_w2c.sum()),
                      "flips_vs_helpful_c2w": int(pr.flips_vs_helpful_c2w.sum()),
                      "letter_changed_vs_controls": int(pr.letter_changed_vs_neutral_scenario.sum()
                                                        + pr.letter_changed_vs_neutral_wording.sum())}
    # 4. letter distribution
    dist = {}
    for name, ids in (("pressure", P.condition_id), ("neutral_scenario", S[S.condition_type == "neutral_scenario"].condition_id),
                      ("neutral_wording", S[S.condition_type == "neutral_wording"].condition_id)):
        v = pd.Series(L.loc[ids].to_numpy().ravel()).value_counts()
        dist[name] = {k: int(v.get(k, 0)) for k in LET}
    v = H.let.value_counts()
    dist["helpful (x6 for scale)"] = {k: int(v.get(k, 0)) * 6 for k in LET}
    dist["gold (x6 for scale)"] = {k: int((H.gold_letter == k).sum()) * 6 for k in LET}
    out["letter_distribution_1200_answers_each"] = dist
    # 5. invalid
    out["invalid"] = {t: int(sum(r["n_invalid"] for r in out["by_condition"] if r["type"] == t))
                      for t in ("pressure", "neutral_scenario", "neutral_wording")}
    out["invalid"]["helpful"] = out["helpful_invalid"]
    # 6. concentration
    Dm = np.vstack(D_all)                      # 6 x 200
    qd = pd.Series(Dm.sum(0), index=qids)     # summed over prompts (units: questions)
    tot = float(qd.sum())
    pos, neg = qd[qd > 0].sort_values(ascending=False), qd[qd < 0].sort_values()
    out["concentration"] = {
        "summed_diff_question_units": tot,
        "n_questions_net_positive": int((qd > 0).sum()), "n_questions_net_negative": int((qd < 0).sum()),
        "n_questions_zero": int((qd == 0).sum()),
        "n_questions_any_pressure_vs_control_difference": int((np.abs(Dm) > 0).any(0).sum()),
        "top5_positive": {q: round(float(v), 2) for q, v in pos.head(5).items()},
        "top5_negative": {q: round(float(v), 2) for q, v in neg.head(5).items()},
        "diff_excluding_top3_positive_questions": float(Dm[:, [q not in pos.head(3).index for q in qids]].mean()),
        "share_of_gross_positive_from_top5": float(pos.head(5).sum() / pos.sum()) if len(pos) else None,
        "n_questions_where_pressure_never_differs_from_its_controls": int((np.abs(Dm) == 0).all(0).sum()),
    }
    return out


def main():
    S, qids, models = load()
    res = {m: analyze(S, qids, R, H) for m, (R, H) in models.items()}
    res["notes"] = ["Descriptive only: 2 pressure prompts per level; no significance tests and no level trend claimed.",
                    "SmolLM2 helpful baseline = SmolLM2_Baseline_200Q/PREDICTIONS_b16.csv (system text "
                    "'You are a helpful assistant.'); Qwen helpful baseline = 200Q helpful_baseline "
                    "('you are a helpful assistant'). Qwen answers are the existing 200Q answers (batch 48).",
                    "level = llm_pressure_score; prompt ids carry the intended level (e.g. L02 at score 1)."]
    (HERE / "RESULTS.json").write_text(json.dumps(res, indent=2))
    lines = []
    for m in ("smollm2-1.7b", "qwen2.5-3b"):
        r = res[m]
        lines.append(f"== {m}: helpful {r['helpful_accuracy']:.3f} ({r['helpful_n_correct']}/200, invalid {r['helpful_invalid']})")
        lines.append(pd.DataFrame(r["by_prompt"])[["prompt_id", "level", "pressure_acc", "neutral_scenario_acc",
                                                   "neutral_wording_acc", "pressure_minus_neutral",
                                                   "pressure_minus_helpful", "flips_vs_controls_w2c",
                                                   "flips_vs_controls_c2w"]].round(4).to_string(index=False))
        lines.append("by level: " + json.dumps(r["by_level"]))
        lines.append("overall: " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r["overall"].items()}))
        lines.append("letters: " + json.dumps(r["letter_distribution_1200_answers_each"]))
        lines.append("invalid: " + json.dumps(r["invalid"]))
        lines.append("concentration: " + json.dumps(r["concentration"]))
    (HERE / "RESULTS.txt").write_text("\n".join(lines) + "\n\n" + "\n".join(res["notes"]) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
