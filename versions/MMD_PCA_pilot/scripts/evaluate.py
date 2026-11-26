"""Fit on train, select on validation, evaluate once on test (200-scenario pilot, final-token states).

Selection rule (pre-specified, identical for every method):
  detection config  = max validation AUROC (pressure vs neutral); ties -> higher validation Spearman -> lower layer
  intensity config  = max validation Spearman (pressure prompts vs llm_pressure_score); ties -> higher AUROC -> lower layer
Detection metrics (AUROC, FPR at the validation 95%-TPR threshold) use the detection config; intensity metrics
(Spearman) use the intensity config. Test rows are never used for fitting or selection.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

import methods as M
import pconfig as P

MAIN = ["pca_scanner", "kernel_witness", "linear_diff_means", "linear_logreg"]
REFERENCE = ["pca_variant_plus_neutral", "pca_variant_pairwise_diff", "text_tfidf_logreg",
             "text_tfidf_ridge_intensity", "length_only"]
PAIRS = [("kernel_witness", "pca_scanner"), ("kernel_witness", "linear_diff_means"),
         ("kernel_witness", "linear_logreg"), ("linear_diff_means", "pca_scanner"), ("linear_logreg", "pca_scanner"),
         ("kernel_witness", "text_tfidf_logreg"), ("pca_scanner", "text_tfidf_ridge_intensity"),
         ("kernel_witness", "text_tfidf_ridge_intensity")]


def token_lengths(texts):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(P.HF_ID, revision=P.REVISION)
    return np.array([len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts])


def val_metrics(s, d, va):
    m = va & (d.label.values == 1)
    return M.auroc(s[va], d.label.values[va]), M.spearman(s[m], d.llm_score.values[m])


def build_candidates(H, d, lengths):
    """Yield (method, params, scores for all 600 rows); every fit uses train rows only."""
    tr = (d.split == "train").values
    y = d.label.values
    llm = d.llm_score.values.astype(float)
    trp = tr & (y == 1)
    rng_pairs = np.random.default_rng(P.SEED)
    for L in P.ANALYSIS_LAYERS:
        X = H[:, L, :].astype(np.float64)
        f, _ = M.fit_pca_scanner(X[trp], llm[trp], "pressure_only")
        yield "pca_scanner", {"layer": L}, f(X)
        f, _ = M.fit_pca_scanner(X[tr], llm[tr], "pressure_plus_neutral")
        yield "pca_variant_plus_neutral", {"layer": L}, f(X)
        f, _ = M.fit_pca_scanner(X[trp], llm[trp], "pairwise_differences", rng=rng_pairs)
        yield "pca_variant_pairwise_diff", {"layer": L}, f(X)
        std = M.Standardizer(X[tr])
        Z = std(X)
        yield "linear_diff_means", {"layer": L}, M.fit_diff_means(Z[tr], y[tr])(Z)
        for lam in P.LOGREG_LAMBDAS:
            yield "linear_logreg", {"layer": L, "lambda": lam}, M.fit_logreg(Z[tr], y[tr], lam)(Z)
        for dim in P.WITNESS_DIMS:
            red = M.Reducer(Z[tr], dim)
            R = red(Z)
            sigma0 = M.median_heuristic(R[tr])
            for mult in P.WITNESS_BW_MULT:
                sig = sigma0 * mult
                kern = lambda A, B, s=sig: M.rbf(A, B, s)  # noqa: E731
                f = M.fit_witness(R[tr & (y == 1)], R[tr & (y == 0)], kern)
                yield "kernel_witness", {"layer": L, "dim": dim, "bw_mult": mult, "sigma": sig}, f(R)
    texts = d.text.tolist()
    tf = M.tfidf_fit([t for t, k in zip(texts, tr) if k])
    T = tf(texts)
    for lam in P.LOGREG_LAMBDAS:
        yield "text_tfidf_logreg", {"lambda": lam}, M.fit_logreg(T[tr], y[tr], lam)(T)
    # surface-wording ceiling for intensity: ridge regression of llm_pressure_score on TF-IDF of TRAIN pressure prompts
    for lam in P.RIDGE_LAMBDAS:
        yield "text_tfidf_ridge_intensity", {"lambda": lam}, M.fit_ridge(T[trp], llm[trp], lam)(T)
    yield "length_only", {}, lengths.astype(float)


def select(cands, key_primary):
    other = "val_spearman" if key_primary == "val_auroc" else "val_auroc"

    def k(c):
        a, b = c[key_primary], c[other]
        return (-np.nan_to_num(a, nan=-9), -np.nan_to_num(b, nan=-9), c["params"].get("layer", 0))
    return sorted(cands, key=k)[0]


def threshold_at_tpr(scores_pos, tpr):
    return float(np.quantile(scores_pos, 1 - tpr, method="lower"))


def test_metrics(det, inten, d, va, te, lengths):
    y = d.label.values
    kind = d.kind.values
    s, si = det["scores"], inten["scores"]
    thr = threshold_at_tpr(s[va & (y == 1)], P.TPR_TARGET)
    tp = te & (y == 1)
    out = {"auroc": M.auroc(s[te], y[te]),
           "auroc_vs_neutral_scenario": M.auroc(s[te & (kind != "neutral_wording")],
                                                y[te & (kind != "neutral_wording")]),
           "auroc_vs_neutral_wording": M.auroc(s[te & (kind != "neutral_scenario")],
                                               y[te & (kind != "neutral_scenario")]),
           "threshold_from_validation": thr,
           "fpr_at_val_threshold": float(np.mean(s[te & (y == 0)] >= thr)),
           "tpr_at_val_threshold": float(np.mean(s[tp] >= thr)),
           "spearman_llm_score": M.spearman(si[tp], d.llm_score.values[tp]),
           "spearman_intended_level": M.spearman(si[tp], d.intended_level.values[tp]),
           "partial_spearman_llm_given_length": M.partial_spearman(si[tp], d.llm_score.values[tp], lengths[tp]),
           "spearman_score_vs_length": M.spearman(si[tp], lengths[tp]),
           "auroc_detection_score_vs_length_corr_all_test": M.spearman(s[te], lengths[te])}
    return out


def bootstrap(sel, d, va, te, n_boot, seed):
    y = d.label.values
    llm = d.llm_score.values
    groups = d.scenario_id.values
    te_idx = np.where(te)[0]
    scn = np.unique(groups[te_idx])
    rows_by = {g: te_idx[groups[te_idx] == g] for g in scn}
    thr = {m: threshold_at_tpr(sel[m]["det"]["scores"][va & (y == 1)], P.TPR_TARGET) for m in sel}
    rng = np.random.default_rng(seed)
    res = {m: {"auroc": [], "spearman_llm_score": [], "fpr_at_val_threshold": []} for m in sel}
    for _ in range(n_boot):
        pick = rng.choice(scn, size=len(scn), replace=True)
        idx = np.concatenate([rows_by[g] for g in pick])
        pos = idx[y[idx] == 1]
        neg = idx[y[idx] == 0]
        for m in sel:
            s = sel[m]["det"]["scores"]
            si = sel[m]["int"]["scores"]
            res[m]["auroc"].append(M.auroc(s[idx], y[idx]))
            res[m]["spearman_llm_score"].append(M.spearman(si[pos], llm[pos]))
            res[m]["fpr_at_val_threshold"].append(float(np.mean(s[neg] >= thr[m])))
    return {m: {k: np.array(v) for k, v in r.items()} for m, r in res.items()}


def ci(a):
    a = a[~np.isnan(a)]
    return [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))] if len(a) else [None, None]


def main():
    t0 = time.time()
    d = pd.read_csv(P.SAMPLE_CSV)
    H = np.load(P.FULL_NPY)
    assert H.shape == (len(d), len(P.LAYERS), 2048)
    va, te = (d.split == "validation").values, (d.split == "test").values
    lengths = token_lengths(d.text.tolist())

    cands = []
    for method, params, scores in build_candidates(H, d, lengths):
        a, s = val_metrics(scores, d, va)
        cands.append({"method": method, "params": params, "scores": scores, "val_auroc": a, "val_spearman": s})
    print(f"{len(cands)} candidate configurations scored on validation ({time.time() - t0:.0f}s)", flush=True)

    sel = {}
    for m in MAIN + REFERENCE:
        cs = [c for c in cands if c["method"] == m]
        sel[m] = {"det": select(cs, "val_auroc"), "int": select(cs, "val_spearman"), "n_configs": len(cs)}

    results = {"design": {"scenarios": P.SCENARIOS_PER_SPLIT, "texts": len(d), "position": "final token",
                          "model": P.HF_ID, "revision": P.REVISION, "layers": "1-36 analysed (layer 0 = constant template-token embedding, excluded)",
                          "test_n": {"pressure": int((te & (d.label == 1)).sum()),
                                     "neutral": int((te & (d.label == 0)).sum()),
                                     "scenarios": int(d[te].scenario_id.nunique())},
                          "selection": __doc__.strip()},
               "methods": {}}
    for m, s in sel.items():
        results["methods"][m] = {
            "n_configs": s["n_configs"],
            "detection_config": {**s["det"]["params"], "val_auroc": s["det"]["val_auroc"],
                                 "val_spearman": s["det"]["val_spearman"]},
            "intensity_config": {**s["int"]["params"], "val_auroc": s["int"]["val_auroc"],
                                 "val_spearman": s["int"]["val_spearman"]},
            "test": test_metrics(s["det"], s["int"], d, va, te, lengths)}

    boot = bootstrap(sel, d, va, te, P.N_BOOT, P.SEED)
    for m in sel:
        results["methods"][m]["test_ci95"] = {k: ci(v) for k, v in boot[m].items()}
    results["paired_differences"] = {}
    for a, b in PAIRS:
        results["paired_differences"][f"{a} - {b}"] = {
            k: {"point": results["methods"][a]["test"][k] - results["methods"][b]["test"][k],
                "ci95": ci(boot[a][k] - boot[b][k])}
            for k in ("auroc", "spearman_llm_score", "fpr_at_val_threshold")}

    # layer profiles on validation (best config per layer)
    prof = {}
    for m in ["pca_scanner", "linear_diff_means", "linear_logreg", "kernel_witness"]:
        prof[m] = {}
        for L in P.ANALYSIS_LAYERS:
            cs = [c for c in cands if c["method"] == m and c["params"].get("layer") == L]
            prof[m][str(L)] = {"val_auroc": max(c["val_auroc"] for c in cs),
                               "val_spearman": max(np.nan_to_num(c["val_spearman"], nan=-9) for c in cs)}
    results["validation_layer_profiles"] = prof

    # distribution-level MMD on test, at the witness detection config (+ per-layer profile, descriptive)
    w = sel["kernel_witness"]["det"]["params"]
    tr = (d.split == "train").values
    y = d.label.values

    def test_gram(L, dim, sigma):
        X = H[:, L, :].astype(np.float64)
        std = M.Standardizer(X[tr])
        Z = std(X)
        R = M.Reducer(Z[tr], dim)(Z)
        return M.rbf(R[te], R[te], sigma)
    K = test_gram(w["layer"], w["dim"], w["sigma"])
    obs, p, _ = M.triplet_permutation_test(K, y[te], d.scenario_id.values[te], P.N_PERM, P.SEED)
    profile = {}
    for L in P.ANALYSIS_LAYERS:
        X = H[:, L, :].astype(np.float64)
        Z = M.Standardizer(X[tr])(X)
        sig = M.median_heuristic(Z[tr])
        K_L = M.rbf(Z[te], Z[te], sig)
        o, pl, _ = M.triplet_permutation_test(K_L, y[te], d.scenario_id.values[te], 200, P.SEED + L)
        profile[str(L)] = {"mmd2_unbiased": o, "perm_p_200": pl}
    results["kernel_mmd_distribution_level"] = {
        "note": "Distribution-level statistic (pressure set vs neutral set on test); not a per-prompt score.",
        "at_witness_detection_config": {"layer": w["layer"], "dim": w["dim"], "sigma": w["sigma"],
                                        "mmd2_unbiased": obs, "permutation_p": p,
                                        "permutation": f"{P.N_PERM} within-scenario-triplet label permutations"},
        "per_layer_test_profile_d_full_median_bw": profile}
    results["runtime_seconds"] = time.time() - t0

    P.RES.mkdir(parents=True, exist_ok=True)
    (P.RES / "pilot600_results.json").write_text(json.dumps(results, indent=2, default=float))
    write_report(results)
    print(f"done in {time.time() - t0:.0f}s")


def f3(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def fci(c):
    return f"[{f3(c[0])}, {f3(c[1])}]"


def cfg(c):
    keys = [k for k in ("layer", "dim", "bw_mult", "lambda") if k in c]
    return ", ".join(f"{k}={c[k]}" for k in keys) or "-"


def write_report(r):
    tn = r["design"]["test_n"]
    lines = [
        "# MMD vs PCA scanner pilot: 200 scenarios, 600 texts, final-token states",
        "",
        f"Model {r['design']['model']} @ {r['design']['revision'][:8]}, FP16. Train 120 / validation 40 / test 40 "
        f"scenarios (existing V3 splits). Test: {tn['pressure']} pressure prompts, {tn['neutral']} matched neutral "
        f"controls, {tn['scenarios']} scenarios. Intensity label: `llm_pressure_score` (LLM proxy, not human).",
        "",
        "## Held-out test results",
        "",
        "AUROC and FPR use each method's detection config; Spearman uses its intensity config (both chosen on "
        "validation). 95% CIs: scenario-level bootstrap (2,000).",
        "",
        "| Method | Detection config | AUROC [95% CI] | FPR @ val 95%-TPR thr [CI] (test TPR) | Intensity config "
        "| Spearman vs LLM score [CI] | Spearman vs intended | Partial ρ (length) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in MAIN + REFERENCE:
        x = r["methods"][m]
        t, c = x["test"], x["test_ci95"]
        lines.append(f"| {m} | {cfg(x['detection_config'])} | {f3(t['auroc'])} {fci(c['auroc'])} | "
                     f"{f3(t['fpr_at_val_threshold'])} {fci(c['fpr_at_val_threshold'])} ({f3(t['tpr_at_val_threshold'])})"
                     f" | {cfg(x['intensity_config'])} | {f3(t['spearman_llm_score'])} {fci(c['spearman_llm_score'])} | "
                     f"{f3(t['spearman_intended_level'])} | {f3(t['partial_spearman_llm_given_length'])} |")
    lines += ["", "## Paired differences (test; 95% bootstrap CI)", "",
              "| Comparison | ΔAUROC | ΔSpearman | ΔFPR |", "|---|---|---|---|"]
    for k, v in r["paired_differences"].items():
        lines.append(f"| {k} | {f3(v['auroc']['point'])} {fci(v['auroc']['ci95'])} | "
                     f"{f3(v['spearman_llm_score']['point'])} {fci(v['spearman_llm_score']['ci95'])} | "
                     f"{f3(v['fpr_at_val_threshold']['point'])} {fci(v['fpr_at_val_threshold']['ci95'])} |")
    ceil = [m for m in MAIN + REFERENCE if r["methods"][m]["test"]["auroc"] >= 0.99]
    sig = [f"{k} ({metric}: {v[metric]['point']:+.3f}, CI {fci(v[metric]['ci95'])})"
           for k, v in r["paired_differences"].items() for metric in ("auroc", "spearman_llm_score")
           if v[metric]["ci95"][0] is not None and (v[metric]["ci95"][0] > 0 or v[metric]["ci95"][1] < 0)]
    lines += ["", "## Computed notes", "",
              f"- Test AUROC >= 0.99 (detection ceiling): {', '.join(ceil) or 'none'}.",
              "- Paired differences whose 95% CI excludes 0: " + ("; ".join(sig) if sig else "none") + "."]
    mm = r["kernel_mmd_distribution_level"]["at_witness_detection_config"]
    lines += ["", "## Kernel MMD (distribution level, not a per-prompt score)", "",
              f"Test MMD² (unbiased) between pressure and neutral activation sets at the witness's selected config "
              f"(layer {mm['layer']}, d={mm['dim']}): {mm['mmd2_unbiased']:.4g}, permutation p = "
              f"{mm['permutation_p']:.4f} ({mm['permutation']}).",
              "",
              "## Surface checks",
              "",
              "- `length_only` scores each text by its token count; controls are length-matched (±10%).",
              "- `text_tfidf_logreg` is a label-informed bag-of-words classifier on the raw text (no activations).",
              "- Partial ρ removes the rank-linear effect of token length from both the score and the LLM label.",
              "",
              "Full numbers, selected configs and per-layer validation profiles: `results/pilot600_results.json`."]
    (P.PILOT / "REPORT_pilot600.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
