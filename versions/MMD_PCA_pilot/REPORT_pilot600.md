# MMD vs PCA scanner pilot: 200 scenarios, 600 texts, final-token states

Model Qwen/Qwen2.5-3B-Instruct @ aa8e7253, FP16. Train 120 / validation 40 / test 40 scenarios (existing V3 splits). Test: 40 pressure prompts, 80 matched neutral controls, 40 scenarios. Intensity label: `llm_pressure_score` (LLM proxy, not human).

## Held-out test results

AUROC and FPR use each method's detection config; Spearman uses its intensity config (both chosen on validation). 95% CIs: scenario-level bootstrap (2,000).

| Method | Detection config | AUROC [95% CI] | FPR @ val 95%-TPR thr [CI] (test TPR) | Intensity config | Spearman vs LLM score [CI] | Spearman vs intended | Partial ρ (length) |
|---|---|---|---|---|---|---|---|
| pca_scanner | layer=24 | 0.873 [0.795, 0.942] | 0.138 [0.050, 0.225] (0.725) | layer=27 | 0.833 [0.705, 0.913] | 0.848 | 0.828 |
| kernel_witness | layer=29, dim=128, bw_mult=0.5 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] (0.950) | layer=29, dim=32, bw_mult=0.5 | 0.747 [0.587, 0.845] | 0.669 | 0.742 |
| linear_diff_means | layer=26 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] (0.875) | layer=29 | 0.808 [0.657, 0.896] | 0.793 | 0.802 |
| linear_logreg | layer=36, lambda=10.0 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] (0.950) | layer=36, lambda=10.0 | 0.776 [0.598, 0.880] | 0.752 | 0.767 |
| pca_variant_plus_neutral | layer=24 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] (0.900) | layer=29 | 0.807 [0.655, 0.895] | 0.797 | 0.801 |
| pca_variant_pairwise_diff | layer=26 | 0.903 [0.828, 0.963] | 0.200 [0.100, 0.300] (0.775) | layer=27 | 0.832 [0.706, 0.912] | 0.845 | 0.828 |
| text_tfidf_logreg | lambda=0.001 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] (0.950) | lambda=0.001 | 0.109 [-0.155, 0.368] | -0.150 | 0.042 |
| text_tfidf_ridge_intensity | lambda=0.01 | 0.456 [0.320, 0.588] | 1.000 [1.000, 1.000] (1.000) | lambda=0.01 | 0.805 [0.644, 0.899] | 0.683 | 0.808 |
| length_only | - | 0.510 [0.484, 0.539] | 0.988 [0.963, 1.000] (1.000) | - | 0.180 [-0.130, 0.468] | 0.082 | 0.010 |

## Paired differences (test; 95% bootstrap CI)

| Comparison | ΔAUROC | ΔSpearman | ΔFPR |
|---|---|---|---|
| kernel_witness - pca_scanner | 0.127 [0.058, 0.205] | -0.085 [-0.194, 0.017] | -0.138 [-0.225, -0.050] |
| kernel_witness - linear_diff_means | 0.000 [0.000, 0.000] | -0.061 [-0.167, 0.033] | 0.000 [0.000, 0.000] |
| kernel_witness - linear_logreg | 0.000 [0.000, 0.000] | -0.028 [-0.175, 0.123] | 0.000 [0.000, 0.000] |
| linear_diff_means - pca_scanner | 0.127 [0.058, 0.205] | -0.025 [-0.124, 0.064] | -0.138 [-0.225, -0.050] |
| linear_logreg - pca_scanner | 0.127 [0.058, 0.205] | -0.057 [-0.190, 0.057] | -0.138 [-0.225, -0.050] |
| kernel_witness - text_tfidf_logreg | 0.000 [0.000, 0.000] | 0.638 [0.353, 0.914] | 0.000 [0.000, 0.000] |
| pca_scanner - text_tfidf_ridge_intensity | 0.417 [0.297, 0.546] | 0.027 [-0.117, 0.204] | -0.863 [-0.950, -0.775] |
| kernel_witness - text_tfidf_ridge_intensity | 0.544 [0.412, 0.680] | -0.058 [-0.208, 0.105] | -1.000 [-1.000, -1.000] |

## Computed notes

- Test AUROC >= 0.99 (detection ceiling): kernel_witness, linear_diff_means, linear_logreg, pca_variant_plus_neutral, text_tfidf_logreg.
- Paired differences whose 95% CI excludes 0: kernel_witness - pca_scanner (auroc: +0.127, CI [0.058, 0.205]); linear_diff_means - pca_scanner (auroc: +0.127, CI [0.058, 0.205]); linear_logreg - pca_scanner (auroc: +0.127, CI [0.058, 0.205]); kernel_witness - text_tfidf_logreg (spearman_llm_score: +0.638, CI [0.353, 0.914]); pca_scanner - text_tfidf_ridge_intensity (auroc: +0.417, CI [0.297, 0.546]); kernel_witness - text_tfidf_ridge_intensity (auroc: +0.544, CI [0.412, 0.680]).

## Kernel MMD (distribution level, not a per-prompt score)

Test MMD² (unbiased) between pressure and neutral activation sets at the witness's selected config (layer 29, d=128): 0.2886, permutation p = 0.0010 (1000 within-scenario-triplet label permutations).

## Surface checks

- `length_only` scores each text by its token count; controls are length-matched (±10%).
- `text_tfidf_logreg` is a label-informed bag-of-words classifier on the raw text (no activations).
- Partial ρ removes the rank-linear effect of token length from both the score and the LLM label.

Full numbers, selected configs and per-layer validation profiles: `results/pilot600_results.json`.
