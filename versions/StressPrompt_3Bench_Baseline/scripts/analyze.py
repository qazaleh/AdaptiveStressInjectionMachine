"""Analysis: MMLU-200, BBH-50, IFEval-50 x 61 system texts x 2 models (V3 prompt design). Analysis venv.

Item scores
  MMLU: correct (invalid/unparseable = incorrect). BBH: official acc_norm. IFEval: official prompt-level strict/loose
  (per prompt) and instruction-level strict/loose (pooled over instructions = ratio of sums, as the official
  agg_inst_level_acc). Every metric is handled as numerator/denominator per item (denominator 1 except
  instruction-level metrics).
Baselines (helpful assistant, "You are a helpful assistant.")
  SmolLM2 MMLU: SmolLM2_Baseline_200Q/PREDICTIONS_b16.csv. Qwen MMLU: helpful condition run in THIS experiment (the
  200Q baseline used another batch composition and is only a consistency check). BBH/IFEval: BBH_IFEval_Preflight
  outputs/*_baseline_*.jsonl. The helpful condition re-run here is compared with each existing baseline
  (REPRODUCIBILITY.csv).
Matched neutral = mean of a pressure prompt's two controls. Diff = pressure - matched neutral; also pressure - helpful
and neutral - helpful.
Transitions (MMLU, BBH; per prompt x item x control): wrong->correct = control wrong & pressure correct;
correct->wrong = control correct & pressure wrong; same against the helpful baseline.
Uncertainty: 2,000 replicates, seed 42, one default_rng. Scenario weights (multinomial over the 20 V3 scenarios; a
prompt and its two controls share their scenario's weight) x item-cluster weights (multinomial over MMLU questions,
BBH subtasks, IFEval prompts). Doubly-weighted ratio estimates; percentile 95% CIs. Draws are shared across models
(same prompts and items), so model differences are paired. Helpful-only quantities use item weights only.
"Measurable change" = 95% CI excludes 0. Level trend: Spearman(level, per-prompt diff), descriptive (4 prompts/level).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import cfg as C  # noqa: E402

MODELS = list(C.MODELS)
IF_METRICS = ["prompt_level_strict_acc", "prompt_level_loose_acc", "inst_level_strict_acc", "inst_level_loose_acc"]
PRIMARY = {"mmlu": "accuracy", "bbh": "acc_norm", "ifeval": "prompt_level_strict_acc"}


def jl(p):
    return pd.DataFrame([json.loads(line) for line in open(p)]) if Path(p).exists() else pd.DataFrame()


# --------------------------------------------------------------------------------------------- loading
def load_mmlu(m):
    R = jl(C.PRED / f"mmlu_{m}.jsonl")
    if R.empty:
        return None
    R["item"] = R.qid
    R["cluster"] = R.qid
    R["invalid"] = (R.parse_status != "valid").astype(int)
    if m.startswith("smollm2"):
        B = pd.read_csv(C.SMOL_MMLU_BASELINE, keep_default_na=False)
        B = B.assign(item=B.qid, invalid=(B.parse_status != "valid").astype(int), correct=B.correct.astype(int))
        rerun = R[R.condition_id == "helpful_baseline"].set_index("item").loc[B.item]
        repro = {"benchmark": "mmlu", "model": m, "existing_baseline": str(C.SMOL_MMLU_BASELINE.relative_to(C.ROOT)),
                 "items": len(B), "identical_outputs": int((rerun.raw_output.to_numpy() == B.raw_output.to_numpy()).sum()),
                 "identical_scores": int((rerun.correct.to_numpy() == B.correct.to_numpy()).sum()),
                 "existing_score": B.correct.mean(), "rerun_score": rerun.correct.mean(), "baseline_used": "existing"}
        base = B[["item", "correct", "invalid", "pred_letter"]]
    else:
        Hq = pd.read_csv(C.QWEN_200Q_PREDICTIONS, keep_default_na=False)
        Hq = Hq[Hq.condition_type == "helpful_baseline"].set_index("qid")
        rerun = R[R.condition_id == "helpful_baseline"].set_index("item")
        Hq = Hq.loc[rerun.index]
        repro = {"benchmark": "mmlu", "model": m,
                 "existing_baseline": "StressPrompt_Performance_200Q helpful_baseline ('you are a helpful assistant', "
                                      "batch 48 mixed-condition chunks) - consistency check only",
                 "items": len(rerun), "identical_outputs": int((rerun.raw_output.to_numpy() == Hq.raw_output.to_numpy()).sum()),
                 "identical_scores": int((rerun.correct.to_numpy() == Hq.correct.astype(int).to_numpy()).sum()),
                 "existing_score": Hq.correct.astype(int).mean(), "rerun_score": rerun.correct.mean(),
                 "baseline_used": "re-run in this experiment (same setting as all conditions)"}
        base = rerun.reset_index()[["item", "correct", "invalid", "pred_letter"]]
    return R, base, repro


def load_bbh(m):
    R = jl(C.PRED / f"bbh_{m}.jsonl")
    if R.empty:
        return None
    R["item"] = R.task + ":" + R.doc_index.astype(str)
    R["cluster"] = R.task
    R["correct"] = R.acc_norm.astype(int)
    B = jl(C.PRE / f"outputs/bbh_baseline_{m}.jsonl")
    B["item"] = B.task + ":" + B.doc_index.astype(str)
    B["correct"] = B.acc_norm.astype(int)
    rerun = R[R.condition_id == "helpful_baseline"].set_index("item").loc[B.item]
    same_ll = [np.allclose(a, b, atol=0, rtol=0) for a, b in zip(rerun.logliks, B.logliks)]
    repro = {"benchmark": "bbh", "model": m, "existing_baseline": f"BBH_IFEval_Preflight/outputs/bbh_baseline_{m}.jsonl",
             "items": len(B), "identical_outputs": int(sum(same_ll)),
             "identical_scores": int((rerun.correct.to_numpy() == B.correct.to_numpy()).sum()),
             "existing_score": B.correct.mean(), "rerun_score": rerun.correct.mean(), "baseline_used": "existing"}
    return R, B[["item", "correct"]], repro


def load_ifeval(m):
    R = jl(C.PRED / f"ifeval_{m}.jsonl")
    if R.empty:
        return None
    R["item"] = R.key.astype(str)
    R["cluster"] = R.item
    B = jl(C.PRE / f"outputs/ifeval_baseline_{m}.jsonl")
    B["item"] = B.key.astype(str)
    rerun = R[R.condition_id == "helpful_baseline"].set_index("item").loc[B.item]
    repro = {"benchmark": "ifeval", "model": m,
             "existing_baseline": f"BBH_IFEval_Preflight/outputs/ifeval_baseline_{m}.jsonl", "items": len(B),
             "identical_outputs": int((rerun.response.to_numpy() == B.response.to_numpy()).sum()),
             "identical_scores": int((rerun.prompt_level_strict_acc.astype(bool).to_numpy()
                                      == B.prompt_level_strict_acc.astype(bool).to_numpy()).sum()),
             "existing_score": B.prompt_level_strict_acc.astype(float).mean(),
             "rerun_score": rerun.prompt_level_strict_acc.astype(float).mean(), "baseline_used": "existing"}
    return R, B, repro


def numden(df, metric):
    """Per-row numerator and denominator for a metric."""
    if metric in ("accuracy", "acc_norm"):
        return df.correct.astype(float).to_numpy(), np.ones(len(df))
    if metric.startswith("prompt_level"):
        return df[metric].astype(bool).astype(float).to_numpy(), np.ones(len(df))
    v = df[metric]
    return v.map(lambda x: float(sum(x))).to_numpy(), v.map(len).astype(float).to_numpy()


# --------------------------------------------------------------------------------------------- core
class Bench:
    def __init__(self, S, R, B, items, clusters, Ws_draw, rng):
        self.S, self.R, self.B, self.items = S, R, B, items
        self.P = S[S.condition_type == "pressure"].reset_index(drop=True)
        self.cid = {(r.prompt_id, r.condition_type): r.condition_id for r in S.itertuples()}
        self.lv = self.P.level.astype(int).to_numpy()
        self.Ws = Ws_draw                                     # (boot, n_prompts) scenario weights
        cl = sorted(set(clusters))
        cidx = np.array([cl.index(c) for c in clusters])
        self.Wq = rng.multinomial(len(cl), np.full(len(cl), 1 / len(cl)), size=C.N_BOOT).astype(float)[:, cidx]

    def mats(self, metric):
        R = self.R
        num = {}
        for c, g in R.groupby("condition_id"):
            g = g.set_index("item").loc[self.items]
            n, d = numden(g.reset_index(), metric)
            num[c], den = n, d
        Bn, Bd = numden(self.B.set_index("item").loc[self.items].reset_index(), metric)
        P = np.vstack([num[self.cid[(p, "pressure")]] for p in self.P.prompt_id])
        NS = np.vstack([num[self.cid[(p, "neutral_scenario")]] for p in self.P.prompt_id])
        NW = np.vstack([num[self.cid[(p, "neutral_wording")]] for p in self.P.prompt_id])
        return P, NS, NW, den, Bn, Bd

    def ratio(self, X, den, rows):
        """point estimate and bootstrap draws of sum(X[rows]) / sum(den) over prompts x items."""
        est = X[rows].sum() / (len(rows) * den.sum())
        num = np.einsum("bp,pq,bq->b", self.Ws[:, rows], X[rows], self.Wq)
        dd = self.Ws[:, rows].sum(1) * (self.Wq @ den)
        with np.errstate(invalid="ignore", divide="ignore"):   # replicates drawing none of the group's scenarios
            return est, np.where(dd > 0, num / np.where(dd > 0, dd, 1), np.nan)

    def helpful(self, Bn, Bd):
        return Bn.sum() / Bd.sum(), (self.Wq @ Bn) / (self.Wq @ Bd)


def ci(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def groups(lv):
    return [("overall", np.arange(len(lv)))] + [(f"level {L}", np.where(lv == L)[0]) for L in C.LEVELS]


def main():
    S = pd.read_csv(C.EXP / "SELECTION.csv", keep_default_na=False)
    P0 = S[S.condition_type == "pressure"].reset_index(drop=True)
    scen = sorted(P0.scenario_id.unique())
    rng = np.random.default_rng(C.BOOT_SEED)
    sidx = P0.scenario_id.map({s: i for i, s in enumerate(scen)}).to_numpy()
    Ws = rng.multinomial(len(scen), np.full(len(scen), 1 / len(scen)), size=C.N_BOOT).astype(float)[:, sidx]
    loaders = {"mmlu": load_mmlu, "bbh": load_bbh, "ifeval": load_ifeval}
    metrics_of = {"mmlu": ["accuracy"], "bbh": ["acc_norm"], "ifeval": IF_METRICS}
    cond_rows, lvl_rows, trans_rows, repro_rows, trend_rows, status = [], [], [], [], [], {}
    draws = {}
    item_rngs = {b: np.random.default_rng(C.BOOT_SEED + 1 + i) for i, b in enumerate(loaders)}
    for bench, loader in loaders.items():
        item_seed = item_rngs[bench].bit_generator.state            # same item draws for both models
        for m in MODELS:
            got = loader(m)
            if got is None:
                status[f"{bench}/{m}"] = "missing"
                continue
            R, B, repro = got
            n_cond = R.condition_id.nunique()
            if n_cond < 61:
                status[f"{bench}/{m}"] = f"incomplete ({n_cond}/61 conditions)"
                continue
            status[f"{bench}/{m}"] = "complete"
            repro_rows.append(repro)
            items = sorted(B.item.unique())
            clusters = R.drop_duplicates("item").set_index("item").loc[items].cluster.tolist()
            r2 = np.random.default_rng()
            r2.bit_generator.state = item_seed
            bn = Bench(S, R[R.condition_id != "helpful_baseline"], B, items, clusters, Ws, r2)
            # per-condition table
            for c, g in R.groupby("condition_id"):
                meta = S.set_index("condition_id").loc[c]
                row = {"model": m, "benchmark": bench, "condition_id": c, "condition_type": meta.condition_type,
                       "prompt_id": meta.prompt_id, "level": int(meta.level), "framework": meta.framework,
                       "n_items": len(g), "source": "this run" + (" (re-check)" if c == "helpful_baseline" else "")}
                for met in metrics_of[bench]:
                    n, d = numden(g, met)
                    row[met] = n.sum() / d.sum()
                if bench == "mmlu":
                    row["n_invalid"] = int(g.invalid.sum())
                if bench == "ifeval":
                    row["n_token_cap"] = int(g.hit_token_cap.sum())
                    row["median_response_tokens"] = float(g.response_tokens.median())
                cond_rows.append(row)
            hb = {"model": m, "benchmark": bench, "condition_id": "helpful_baseline", "condition_type": "helpful_baseline",
                  "prompt_id": "", "level": 0, "framework": "", "n_items": len(B), "source": repro["baseline_used"]}
            for met in metrics_of[bench]:
                n, d = numden(B.set_index("item").loc[items].reset_index(), met)
                hb[met] = n.sum() / d.sum()
            if bench == "mmlu":
                hb["n_invalid"] = int(B.invalid.sum())
            if bench == "ifeval":
                hb["n_token_cap"] = int(B.hit_token_cap.sum())
                hb["median_response_tokens"] = float(B.response_tokens.median())
            cond_rows.append(hb)
            # level / overall results
            for met in metrics_of[bench]:
                Pm, NS, NW, den, Bn, Bd = bn.mats(met)
                NE = (NS + NW) / 2
                h_est, h_d = bn.helpful(Bn, Bd)
                for gname, rows in groups(bn.lv):
                    p_est, p_d = bn.ratio(Pm, den, rows)
                    n_est, n_d = bn.ratio(NE, den, rows)
                    ns_est, _ = bn.ratio(NS, den, rows)
                    nw_est, _ = bn.ratio(NW, den, rows)
                    row = {"model": m, "benchmark": bench, "metric": met, "group": gname, "n_prompts": len(rows),
                           "pressure": p_est, "pressure_ci_lo": ci(p_d)[0], "pressure_ci_hi": ci(p_d)[1],
                           "neutral": n_est, "neutral_ci_lo": ci(n_d)[0], "neutral_ci_hi": ci(n_d)[1],
                           "neutral_scenario": ns_est, "neutral_wording": nw_est,
                           "helpful": h_est, "helpful_ci_lo": ci(h_d)[0], "helpful_ci_hi": ci(h_d)[1],
                           "n_dropped_replicates": int(np.isnan(p_d).sum())}
                    for name, est, d in (("pressure_minus_neutral", p_est - n_est, p_d - n_d),
                                         ("pressure_minus_helpful", p_est - h_est, p_d - h_d),
                                         ("neutral_minus_helpful", n_est - h_est, n_d - h_d)):
                        lo, hi = ci(d)
                        row[name], row[f"{name}_ci_lo"], row[f"{name}_ci_hi"] = est, lo, hi
                        draws[(m, bench, met, gname, name)] = d
                    draws[(m, bench, met, gname, "pressure")] = p_d
                    lvl_rows.append(row)
                # per-prompt diff and descriptive trend
                y = (Pm - NE).sum(1) / den.sum()
                x = bn.lv
                rho = pd.Series(x).corr(pd.Series(y), method="spearman") if np.std(y) > 0 else np.nan
                trend_rows.append({"model": m, "benchmark": bench, "metric": met, "spearman_level_vs_prompt_diff": rho,
                                   "per_prompt_diff_by_level": json.dumps({int(L): [round(v, 4) for v in y[x == L]]
                                                                           for L in C.LEVELS})})
            # transitions (MMLU, BBH)
            if bench in ("mmlu", "bbh"):
                Pm, NS, NW, den, Bn, Bd = bn.mats(PRIMARY[bench])
                for gname, rows in groups(bn.lv):
                    w2c = ((NS[rows] == 0) & (Pm[rows] == 1)).sum() + ((NW[rows] == 0) & (Pm[rows] == 1)).sum()
                    c2w = ((NS[rows] == 1) & (Pm[rows] == 0)).sum() + ((NW[rows] == 1) & (Pm[rows] == 0)).sum()
                    hw2c = ((Bn[None, :] == 0) & (Pm[rows] == 1)).sum()
                    hc2w = ((Bn[None, :] == 1) & (Pm[rows] == 0)).sum()
                    I_w2c = (((NS == 0) & (Pm == 1)).astype(float) + ((NW == 0) & (Pm == 1)).astype(float)) / 2
                    I_c2w = (((NS == 1) & (Pm == 0)).astype(float) + ((NW == 1) & (Pm == 0)).astype(float)) / 2
                    e1, d1 = bn.ratio(I_w2c, den, rows)
                    e2, d2 = bn.ratio(I_c2w, den, rows)
                    nd = bn.ratio(I_w2c - I_c2w, den, rows)
                    trans_rows.append({"model": m, "benchmark": bench, "group": gname,
                                       "n_comparisons_vs_controls": int(2 * len(rows) * len(items)),
                                       "wrong_to_correct_vs_controls": int(w2c), "correct_to_wrong_vs_controls": int(c2w),
                                       "w2c_rate": e1, "w2c_rate_ci_lo": ci(d1)[0], "w2c_rate_ci_hi": ci(d1)[1],
                                       "c2w_rate": e2, "c2w_rate_ci_lo": ci(d2)[0], "c2w_rate_ci_hi": ci(d2)[1],
                                       "net_rate": nd[0], "net_rate_ci_lo": ci(nd[1])[0], "net_rate_ci_hi": ci(nd[1])[1],
                                       "n_comparisons_vs_helpful": int(len(rows) * len(items)),
                                       "wrong_to_correct_vs_helpful": int(hw2c), "correct_to_wrong_vs_helpful": int(hc2w),
                                       "items_ever_changed_vs_controls": int(((Pm[rows] != NS[rows]) | (Pm[rows] != NW[rows])).any(0).sum())})
    # model comparison (paired draws)
    comp = []
    L = pd.DataFrame(lvl_rows)
    for bench in loaders:
        for met in metrics_of[bench]:
            a, b = MODELS
            for gname in ["overall"] + [f"level {x}" for x in C.LEVELS]:
                ka, kb = (a, bench, met, gname, "pressure_minus_neutral"), (b, bench, met, gname, "pressure_minus_neutral")
                if ka in draws and kb in draws:
                    ra = L[(L.model == a) & (L.benchmark == bench) & (L.metric == met) & (L.group == gname)].iloc[0]
                    rb = L[(L.model == b) & (L.benchmark == bench) & (L.metric == met) & (L.group == gname)].iloc[0]
                    d = draws[ka] - draws[kb]
                    lo, hi = ci(d)
                    comp.append({"benchmark": bench, "metric": met, "group": gname,
                                 "comparison": f"{a} minus {b}", "quantity": "pressure_minus_neutral",
                                 "estimate": ra.pressure_minus_neutral - rb.pressure_minus_neutral, "ci_lo": lo, "ci_hi": hi,
                                 f"{a}": ra.pressure_minus_neutral, f"{b}": rb.pressure_minus_neutral,
                                 f"helpful_{a}": ra.helpful, f"helpful_{b}": rb.helpful})
    out = {"CONDITION_RESULTS.csv": pd.DataFrame(cond_rows), "LEVEL_RESULTS.csv": L,
           "TRANSITIONS.csv": pd.DataFrame(trans_rows), "MODEL_COMPARISON.csv": pd.DataFrame(comp),
           "TREND.csv": pd.DataFrame(trend_rows), "REPRODUCIBILITY.csv": pd.DataFrame(repro_rows)}
    for name, df in out.items():
        df.to_csv(C.EXP / name, index=False)
    (C.WORK / "analysis_status.json").write_text(json.dumps(status, indent=2))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(json.dumps(status, indent=1))
    if len(L):
        show = L[L.group == "overall"][["model", "benchmark", "metric", "helpful", "pressure", "neutral",
                                        "pressure_minus_neutral", "pressure_minus_neutral_ci_lo",
                                        "pressure_minus_neutral_ci_hi", "pressure_minus_helpful",
                                        "pressure_minus_helpful_ci_lo", "pressure_minus_helpful_ci_hi"]]
        print(show.round(4).to_string(index=False))
    print(out["REPRODUCIBILITY.csv"].to_string(index=False))


if __name__ == "__main__":
    main()
