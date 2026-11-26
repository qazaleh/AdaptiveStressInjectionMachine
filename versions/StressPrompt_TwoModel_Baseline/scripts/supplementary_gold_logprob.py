"""SUPPLEMENTARY, descriptive only (not a score, not a primary outcome): shift in the model's normalized probability
of the gold option, computed from the Harness's own four log-likelihoods: log p(gold) - logsumexp(logliks).
Pressure minus matched neutral, overall / by band / by level; same two-way bootstrap (2,000, seed 42) as analyze.py.
Also: rate at which the selected letter differs from each matched control. Writes work/supplementary_gold_logprob.csv."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import tconfig as T  # noqa: E402


def main():
    S = pd.read_csv(T.EXP / "SELECTION_MANIFEST.csv", keep_default_na=False)
    C = S[S.item_type == "condition"].reset_index(drop=True)
    R = pd.read_csv(T.EXP / "PREDICTIONS.csv", keep_default_na=False)
    L = R[["loglik_A", "loglik_B", "loglik_C", "loglik_D"]].to_numpy(float)
    g = R.gold_letter.map("ABCD".index).to_numpy()
    R["gold_logp_norm"] = L[np.arange(len(R)), g] - np.logaddexp.reduce(L, axis=1)
    P = C[C.condition_type == "pressure"].reset_index(drop=True)
    ctrl = C[C.condition_type != "pressure"].set_index(["prompt_id", "condition_type"])
    qids = sorted(R.qid.unique())
    scen = sorted(P.scenario_id.unique())
    sidx = P.scenario_id.map({s: i for i, s in enumerate(scen)}).to_numpy()
    rng = np.random.default_rng(T.BOOT_SEED)
    Ws = rng.multinomial(len(scen), np.full(len(scen), 1 / len(scen)), size=T.N_BOOT).astype(float)[:, sidx]
    Wq = rng.multinomial(len(qids), np.full(len(qids), 1 / len(qids)), size=T.N_BOOT).astype(float)
    lv = P.level.astype(float).astype(int).to_numpy()
    out = []
    for key, D in R.groupby("model"):
        piv = D.pivot(index="condition_id", columns="qid", values="gold_logp_norm").loc[:, qids]
        sel = D.pivot(index="condition_id", columns="qid", values="selected").loc[:, qids]
        ns = [ctrl.loc[(p, "neutral_scenario"), "condition_id"] for p in P.prompt_id]
        nw = [ctrl.loc[(p, "neutral_wording"), "condition_id"] for p in P.prompt_id]
        X = piv.loc[P.condition_id].to_numpy() - (piv.loc[ns].to_numpy() + piv.loc[nw].to_numpy()) / 2
        ch = ((sel.loc[P.condition_id].to_numpy() != sel.loc[ns].to_numpy()).astype(float) +
              (sel.loc[P.condition_id].to_numpy() != sel.loc[nw].to_numpy()).astype(float)) / 2
        base = piv.loc["helpful_baseline"].to_numpy()
        groups = [("overall (1-9)", np.arange(len(P)))] + [(f"level {k}", np.where(lv == k)[0]) for k in T.LEVELS] + \
                 [(n, np.where(np.isin(lv, v))[0]) for n, v in
                  (("low (1-3)", [1, 2, 3]), ("medium (4-6)", [4, 5, 6]), ("high (7-9)", [7, 8, 9]))]
        for name, rows in groups:
            num = np.einsum("bp,pq,bq->b", Ws[:, rows], X[rows], Wq)
            d = num / (Ws[:, rows].sum(1) * Wq.sum(1))
            out.append({"model": key, "group": name, "n_prompts": len(rows),
                        "mean_gold_logp_pressure_minus_neutral": float(X[rows].mean()),
                        "ci_lo": float(np.nanquantile(d, .025)), "ci_hi": float(np.nanquantile(d, .975)),
                        "mean_gold_prob_pressure": float(np.exp(piv.loc[P.condition_id[rows]].to_numpy()).mean()),
                        "mean_gold_prob_neutral": float(((np.exp(piv.loc[np.array(ns)[rows]].to_numpy()) +
                                                          np.exp(piv.loc[np.array(nw)[rows]].to_numpy())) / 2).mean()),
                        "selected_letter_differs_from_control_rate": float(ch[rows].mean()),
                        "baseline_mean_gold_prob": float(np.exp(base).mean())})
    O = pd.DataFrame(out)
    O.to_csv(T.WORK / "supplementary_gold_logprob.csv", index=False)
    print(O.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
