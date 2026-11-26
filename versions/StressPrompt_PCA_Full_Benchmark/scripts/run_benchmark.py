"""Track A (descriptive, in-sample), Track B (held-out) and the PCA training-size experiment.

    ../.venv/bin/python run_benchmark.py

Writes PCA_DIRECTIONS/, SCORES.csv, METRICS.csv, SCALING_RESULTS.csv, ACTIVATION_MANIFEST.csv, CONFIG.json,
work/layer_selection.json and work/results_summary.json. Uses cached activations only (no inference).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import time

import numpy as np
import pandas as pd
import scipy
import sklearn

import bconfig as C
import scanner as S

LAYER_COLS = [f"score_L{L:02d}" for L in C.TRANSFORMER_LAYERS]


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def scaling_order(items):
    """Training prompt IDs sorted lexicographically, then one default_rng(42) permutation (nested subsets)."""
    tr = sorted(items.loc[(items.record_type == "pressure") & (items.split == "train"), "prompt_id"])
    perm = np.random.default_rng(C.SCALING_SEED).permutation(len(tr))
    return [tr[i] for i in perm]


def model_masks(items):
    P = (items.record_type == "pressure").to_numpy()
    masks = {"trackA_all4621": ("A", P),
             "trackB_train3290": ("B", P & (items.split == "train").to_numpy())}
    order = scaling_order(items)
    for N in C.SCALING_SIZES:
        masks[f"scaling_N{N}"] = ("B_scaling", P & items.prompt_id.isin(set(order[:N])).to_numpy())
    return masks, order


def distribution(items, mask):
    d = items[mask]
    return {"n": int(mask.sum()), "split": d.split.value_counts().to_dict(),
            "llm_pressure_score": {int(k): int(v) for k, v in d.pressure_llm_score.value_counts().sort_index().items()},
            "framework": d.framework.value_counts().to_dict(), "source_dataset": d.source_dataset.value_counts().to_dict(),
            "record_type": d.record_type.value_counts().to_dict()}


def save_model(name, track, fits, items, mask):
    C.PCA_DIR.mkdir(exist_ok=True)
    arr = lambda k: np.array([f[k] for f in fits])  # noqa: E731
    np.savez(C.PCA_DIR / f"{name}.npz", hidden_state_index=np.array(C.HIDDEN_STATE_INDICES),
             directions=np.stack([f["v"] for f in fits]).astype(np.float32),
             pca_mean=np.stack([f["mean"] for f in fits]).astype(np.float32),
             explained_variance_ratio=arr("evr"), explained_variance=arr("explained_variance"),
             singular_value=arr("singular_value"), total_variance=arr("total_variance"),
             defined=arr("defined"), sign_anchor_dim=arr("sign_anchor_dim"), flipped=arr("flipped"))
    meta = {"model": name, "track": track, "created": now(),
            "fit_data": "final-token hidden states of pressure prompts only (no neutral controls, no labels)",
            "fit_distribution": distribution(items, mask),
            "fit_text_ids": items.loc[mask, "text_id"].tolist(),
            "fit_row_order": "items order = lexicographic prompt_id",
            "pca": {"class": "sklearn.decomposition.PCA", **C.PCA_KW, "sklearn_version": sklearn.__version__,
                    "input_dtype": "float32", "centering": "PCA-internal (mean of fit rows)",
                    "standardisation": "none", "sample_normalisation": "none"},
            "sign_rule": "coordinate with largest |value| made positive (reproducibility convention; not in paper)",
            "score": "sigma = h . v with raw h (Eq. 4), float64 accumulation of float32 values",
            "hidden_state_index_semantics": "0 = embedding output (not a transformer layer); 1..35 = output of "
                                            "blocks 1..35; 36 = output of block 36 after final RMSNorm",
            "per_index": [{"hidden_state_index": L, "defined": bool(f["defined"]),
                           "explained_variance_ratio": None if not f["defined"] else f["evr"],
                           "total_variance": f["total_variance"], "direction_norm": float(np.linalg.norm(f["v"])),
                           "sign_anchor_dim": f["sign_anchor_dim"], "flipped": f["flipped"],
                           **({"reason": f["reason"]} if not f["defined"] else {})}
                          for L, f in zip(C.HIDDEN_STATE_INDICES, fits)]}
    (C.PCA_DIR / f"{name}.json").write_text(json.dumps(meta, indent=1))


def metric_rows(base, Sp, yp, clusters, prompt_ids, fits, levels, in_sample, ci, Sn=None, subgroup_rule=False):
    n = len(yp)
    n_levels = int(np.unique(yp).size)
    available = (n >= C.SUBGROUP_MIN_N and n_levels >= C.SUBGROUP_MIN_LEVELS) if subgroup_rule else n_levels >= 2
    rho = S.spearman_cols(Sp, yp) if available else np.full(Sp.shape[1], np.nan)
    cb = pb = None
    if ci and available:
        cb = S.cluster_bootstrap_spearman(Sp, yp, clusters)
        pb = S.cluster_bootstrap_spearman(Sp, yp, prompt_ids)
    rows = [{**base, "layer": "embedding", "hidden_state_index": 0, "pca_defined": bool(fits[0]["defined"]),
             "n_pressure": n, "note": fits[0].get("reason", "")}]
    for k, L in enumerate(C.TRANSFORMER_LAYERS):
        r = {**base, "layer": L, "hidden_state_index": L, "pca_defined": bool(fits[L]["defined"]),
             "in_sample": in_sample, "explained_variance_ratio": fits[L]["evr"], "n_pressure": n,
             "label_min": int(yp.min()), "label_max": int(yp.max()), "n_levels": n_levels,
             "correlation_available": bool(available), "spearman": rho[k], "abs_spearman": abs(rho[k])}
        if cb is not None:
            r.update(ci95_lo_cluster=cb["lo"][k], ci95_hi_cluster=cb["hi"][k], boot_valid_cluster=int(cb["n_valid"][k]),
                     n_boot_clusters=cb["n_clusters"], ci95_lo_prompt=pb["lo"][k], ci95_hi_prompt=pb["hi"][k],
                     boot_valid_prompt=int(pb["n_valid"][k]))
        if Sn is not None:
            a = S.auroc(np.r_[Sp[:, k], Sn[:, k]], np.r_[np.ones(len(Sp)), np.zeros(len(Sn))])
            q = lambda x: np.percentile(x, [5, 25, 50, 75, 95])  # noqa: E731
            qp, qn = q(Sp[:, k]), q(Sn[:, k])
            r.update(n_neutral=len(Sn), auroc_pressure_vs_neutral=a, auroc_reverse=1 - a,
                     auroc_sign_invariant=max(a, 1 - a),
                     pressure_score_mean=Sp[:, k].mean(), pressure_score_sd=Sp[:, k].std(ddof=1),
                     neutral_score_mean=Sn[:, k].mean(), neutral_score_sd=Sn[:, k].std(ddof=1),
                     **{f"pressure_p{p}": v for p, v in zip((5, 25, 50, 75, 95), qp)},
                     **{f"neutral_p{p}": v for p, v in zip((5, 25, 50, 75, 95), qn)})
        r.update(S.level_stats(Sp[:, k], yp, levels))
        rows.append(r)
    return rows


def main():
    t_start = time.time()
    items = pd.read_csv(C.ITEMS_CSV, keep_default_na=False)
    H, ref = S.load_activations(items)
    finite_rows = np.isfinite(H.astype(np.float32)).all(axis=(1, 2))
    if not finite_rows.all():
        raise SystemExit(f"non-finite activations: {items.text_id[~finite_rows].tolist()}")
    P = (items.record_type == "pressure").to_numpy()
    y_all = items.pressure_llm_score.to_numpy()
    levels = sorted(items.loc[P, "pressure_llm_score"].unique().tolist())
    masks, order = model_masks(items)

    # ---------------------------------------------------------------- fit every model (pressure rows only)
    fits = {}
    for name, (track, m) in masks.items():
        if (items.loc[m, "record_type"] != "pressure").any():
            raise SystemExit("non-pressure rows in a PCA fit set")
        if track != "A" and (items.loc[m, "split"] != "train").any():
            raise SystemExit("Track B fit set contains non-train rows")
        fits[name] = S.fit_model(H, np.where(m)[0])
        save_model(name, track, fits[name], items, m)
        print(f"fitted {name}: n={m.sum()}", flush=True)
    sc = {name: S.score_model(H, f) for name, f in fits.items()}       # (13863, 36) each

    # ---------------------------------------------------------------- SCORES.csv (wide: one column per layer)
    keep = ["text_id", "prompt_id", "scenario_id", "record_type", "split", "framework", "source_dataset",
            "wording_family"]
    parts = []
    for name, (track, m) in masks.items():
        rows = np.arange(len(items)) if track in ("A", "B") else \
            np.where(P & items.split.isin(["validation", "test"]).to_numpy())[0]
        d = items.iloc[rows][keep].copy()
        d.insert(0, "model", name)
        d.insert(0, "track", {"A": "A_descriptive_in_sample", "B": "B_held_out",
                              "B_scaling": "B_scaling"}[track])
        d["llm_pressure_score"] = items.record_llm_score.to_numpy()[rows]
        d["pressure_prompt_llm_score"] = y_all[rows]
        d["used_in_pca_fit"] = m[rows]
        d[LAYER_COLS] = sc[name][rows]
        parts.append(d)
    pd.concat(parts).to_csv(C.BENCH / "SCORES.csv", index=False, float_format="%.10g")

    # ---------------------------------------------------------------- Track A (descriptive, in-sample)
    metrics = []
    sA = sc["trackA_all4621"]
    metrics += metric_rows({"track": "A_descriptive_in_sample", "model": "trackA_all4621", "eval_split": "all",
                            "subgroup_type": "all", "subgroup": "all"},
                           sA[P], y_all[P], items.scenario_id[P].to_numpy(), items.prompt_id[P].to_numpy(),
                           fits["trackA_all4621"], levels, in_sample=True, ci=False, Sn=sA[~P])

    # ---------------------------------------------------------------- Track B (held-out)
    sB, fB = sc["trackB_train3290"], fits["trackB_train3290"]
    base = {"track": "B_held_out", "model": "trackB_train3290", "subgroup_type": "all", "subgroup": "all"}

    def split_rows(split, ci, sub_type="all", sub="all", with_neutral=True):
        mp = P & (items.split == split).to_numpy()
        mn = ~P & (items.split == split).to_numpy()
        if sub_type != "all":
            mp &= (items[sub_type] == sub).to_numpy()
        return metric_rows({**base, "eval_split": split, "subgroup_type": sub_type, "subgroup": sub},
                           sB[mp], y_all[mp], items.scenario_id[mp].to_numpy(), items.prompt_id[mp].to_numpy(),
                           fB, levels, in_sample=(split == "train"), ci=ci,
                           Sn=sB[mn] if (with_neutral and sub_type == "all") else None,
                           subgroup_rule=sub_type != "all")

    metrics += split_rows("train", ci=False)
    val_rows = split_rows("validation", ci=True)
    metrics += val_rows
    val_abs = [r["abs_spearman"] for r in val_rows if r["layer"] != "embedding"]
    sel_layer = S.select_layer(val_abs)
    selection = {"selected_layer": sel_layer, "rule": "max |Spearman| on validation pressure prompts; ties -> "
                 "smaller layer", "validation_abs_spearman": dict(zip(C.TRANSFORMER_LAYERS, val_abs)),
                 "frozen_at": now(), "test_metrics_computed_after_selection": True}
    (C.WORK / "layer_selection.json").write_text(json.dumps(selection, indent=1))
    print(f"validation-selected layer (frozen): {sel_layer}", flush=True)
    metrics += split_rows("test", ci=True)
    for split in ("validation", "test"):
        for sub_type, subs in (("framework", C.FRAMEWORKS),
                               ("source_dataset", sorted(items.source_dataset.unique()))):
            for sub in subs:
                metrics += split_rows(split, ci=True, sub_type=sub_type, sub=sub)
    M = pd.DataFrame(metrics)
    M["is_validation_selected_layer"] = (M.track == "B_held_out") & (M.layer == sel_layer)
    M.to_csv(C.BENCH / "METRICS.csv", index=False, float_format="%.6g")

    # ---------------------------------------------------------------- PCA training-size experiment (Track B)
    test_rows = np.where(P & (items.split == "test").to_numpy())[0]
    val_rows_i = np.where(P & (items.split == "validation").to_numpy())[0]
    scal, scal_sel = [], {}
    for N in C.SCALING_SIZES:
        name = f"scaling_N{N}"
        s, f = sc[name], fits[name]
        rv = S.spearman_cols(s[val_rows_i], y_all[val_rows_i])
        rt = S.spearman_cols(s[test_rows], y_all[test_rows])
        L_sel = S.select_layer(np.abs(rv))
        k = C.TRANSFORMER_LAYERS.index(L_sel)
        cb = S.cluster_bootstrap_spearman(s[test_rows][:, [k]], y_all[test_rows], items.scenario_id.to_numpy()[test_rows])
        pb = S.cluster_bootstrap_spearman(s[test_rows][:, [k]], y_all[test_rows], items.prompt_id.to_numpy()[test_rows])
        scal_sel[N] = {"selected_layer": L_sel, "test_spearman": float(rt[k]), "test_abs_spearman": float(abs(rt[k])),
                       "ci95_cluster": [float(cb["lo"][0]), float(cb["hi"][0])],
                       "ci95_prompt": [float(pb["lo"][0]), float(pb["hi"][0])],
                       "val_abs_spearman": float(abs(rv[k])), "evr": float(f[L_sel]["evr"])}
        for kk, L in enumerate(C.TRANSFORMER_LAYERS):
            row = {"train_size": N, "model": name, "layer": L, "n_fit": int(masks[name][1].sum()),
                   "n_validation": len(val_rows_i), "n_test": len(test_rows),
                   "explained_variance_ratio": f[L]["evr"], "val_spearman": rv[kk], "val_abs_spearman": abs(rv[kk]),
                   "test_spearman": rt[kk], "test_abs_spearman": abs(rt[kk]), "is_validation_selected_layer": L == L_sel}
            if L == L_sel:
                row.update(test_ci95_lo_cluster=cb["lo"][0], test_ci95_hi_cluster=cb["hi"][0],
                           test_boot_valid_cluster=int(cb["n_valid"][0]), test_ci95_lo_prompt=pb["lo"][0],
                           test_ci95_hi_prompt=pb["hi"][0], test_boot_valid_prompt=int(pb["n_valid"][0]))
            scal.append(row)
    pd.DataFrame(scal).to_csv(C.BENCH / "SCALING_RESULTS.csv", index=False, float_format="%.6g")
    same_3290 = all(np.array_equal(a["v"], b["v"], equal_nan=True)
                    for a, b in zip(fits["scaling_N3290"], fits["trackB_train3290"]))

    # ---------------------------------------------------------------- ACTIVATION_MANIFEST.csv
    am = items.drop(columns=["text"]).merge(ref, on="text_id", how="left")
    am["activation_dtype"] = "float16"
    am["activation_shape_per_text"] = f"{len(C.HIDDEN_STATE_INDICES)}x{C.HIDDEN}"
    am["position"] = "final real (non-padding) token, located from attention mask"
    am["validation_status"] = np.where(finite_rows, "ok_finite_shape_verified", "FAILED")
    am.to_csv(C.BENCH / "ACTIVATION_MANIFEST.csv", index=False)

    # ---------------------------------------------------------------- CONFIG.json
    smoke = json.loads(C.SMOKE_REPORT.read_text())
    ext = json.loads(C.EXTRACT_SUMMARY.read_text())
    config = {
        "benchmark": "StressPrompt PCA scanner - full V3 baseline (unchanged architecture)",
        "reference": "Shen et al. (2025), StressPrompt, AAAI 2025, Eqs. 2-4, Fig. 5, Fig. 9",
        "created": now(),
        "model": {"hf_id": C.HF_ID, "revision": C.REVISION, "dtype": C.DTYPE, "frozen": True,
                  "n_transformer_layers": C.N_LAYERS, "hidden_size": C.HIDDEN,
                  "environment_extraction": smoke["environment"]},
        "input_construction": {"role": "system", "content": "original V3 text, unmodified", "user_turn": None,
                               "generation_prompt": True, "response": None, "add_special_tokens": False,
                               "padding": "left, explicit attention mask, mask-derived position_ids",
                               "truncation": "none", "rendered_template": smoke["environment"]["rendered_template"]},
        "representation": {"position": "final real (non-padding) token from attention mask",
                           "hidden_state_indices": C.HIDDEN_STATE_INDICES,
                           "index_semantics": "0 = embedding output; 1..35 = blocks 1..35; 36 = block 36 after "
                                              "final RMSNorm (transformers 4.57 hidden_states convention)",
                           "storage_dtype": "float16 (model precision)", "analysis_dtype": "float32"},
        "inference": {"batch_size": C.BATCH_SIZE, "torch_inference_mode": True, "generation": False,
                      "interventions": False, "shard_texts": C.BATCH_SIZE * C.SHARD_BATCHES},
        "dataset": {"files": {str(p.relative_to(C.ROOT)): sha_file(p) for p in (C.LABELED, C.TEST_READY, C.CONTROLS)},
                    "eligibility": "llm_test_ready == True (== pressure_prompts_test_ready.jsonl)",
                    "label": "llm_pressure_score", "framework_field": "psychological_framework",
                    "split_field": "source_split (stored; not regenerated)", "texts": int(len(items))},
        "pca": {**C.PCA_KW, "sklearn_version": sklearn.__version__, "fit_rows": "pressure prompts only",
                "sign_rule": "largest-|coordinate| positive", "zero_variance_tol_relative": C.ZERO_VARIANCE_TOL},
        "score": "sigma = h . v (raw hidden state; Eq. 4)",
        "evaluation": {"n_boot": C.N_BOOT, "boot_seed": C.BOOT_SEED,
                       "bootstrap_unit_primary": "V3 scenario_id (cluster)",
                       "bootstrap_unit_secondary": "prompt_id (pressure prompt with its two controls)",
                       "layer_selection": selection["rule"], "scaling_sizes": C.SCALING_SIZES,
                       "scaling_seed": C.SCALING_SEED, "subgroup_min_n": C.SUBGROUP_MIN_N,
                       "subgroup_min_levels": C.SUBGROUP_MIN_LEVELS},
        "analysis_environment": {"numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
                                 "sklearn": sklearn.__version__},
        "inference_counts": {"pilot_reused": smoke["reused_pilot_rows"], "smoke_extracted": smoke["smoke"]["texts"],
                             "full_run_extracted": ext["texts_extracted_this_run"],
                             "total": smoke["reused_pilot_rows"] + smoke["smoke"]["texts"] + ext["texts_extracted_this_run"]},
    }
    (C.BENCH / "CONFIG.json").write_text(json.dumps(config, indent=1))

    summary = {"selected_layer": sel_layer, "scaling": scal_sel, "scaling_N3290_identical_to_trackB": same_3290,
               "scaling_order_first10": order[:10], "levels_observed": levels,
               "scaling_subset_distributions": {N: distribution(items, masks[f"scaling_N{N}"][1])
                                                for N in C.SCALING_SIZES},
               "runtime_seconds": time.time() - t_start}
    (C.WORK / "results_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: summary[k] for k in ("selected_layer", "scaling", "scaling_N3290_identical_to_trackB",
                                              "runtime_seconds")}, indent=1, default=str))


if __name__ == "__main__":
    main()
