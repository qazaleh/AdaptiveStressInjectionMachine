# Paper reproduction: StressPrompt scanner, Equations 2–4

**Reference:** Shen et al. (2025), *StressPrompt: Does Stress Impact Large Language Models and Human Performance
Similarly?*, AAAI 2025. The relevant parts are the StressPrompt Analysis section (Eqs. 2–4), Figure 5 (Stress
Scanner) and Figure 9 (the last-token heatmap).

## Equation-to-code mapping

| Paper | Implementation |
|---|---|
| **Stage A:** S = {S1 … S10}, prompts grouped by stress level, used as system instructions | V3 test-ready pressure texts, unmodified, used as the system message. Grouping uses the actual `llm_pressure_score` (observed levels 1–9). See `scripts/build_items.py`. |
| **Eq. 2:** H(Si) = {h = f(s) \| s ∈ Si} | The final-real-token hidden state of frozen Qwen2.5-3B-Instruct at every hidden-state index (`scripts/extract.py: forward_final_token`). |
| **Eq. 3:** v = PCA(H(Si), i = 1..10)₁ | `scripts/scanner.py: fit_scanner`. For each transformer layer: `sklearn.decomposition.PCA(n_components=1, svd_solver="arpack", tol=1e-6, random_state=42)`, fitted on a float32 matrix (pressure prompts × 2048). v = `components_[0]` (unit norm). |
| **Eq. 4:** σ = h · v | `scripts/scanner.py: paper_score`, which returns `h @ v` with the **raw** hidden state h. This is not `PCA.transform`, which would return `(h − mean) @ v`. The unit test `test_unit_raw_vs_centred_dot_product` shows the two differ by the constant `mean · v`. |
| Figure 5 / Figure 9 (layer × level score picture) | Figures A and B: the mean σ per (layer, observed level). |

## 1. Details stated explicitly by the paper

- The scanner is a representation-reading method inspired by Representation Engineering (RepE), not a trained
  classifier.
- The input is a set of stress prompts grouped by level (10 levels) and applied as system instructions to
  instruction-tuned LLMs.
- Hidden representations of the stress prompts are collected (Eq. 2).
- The stress vector is the **first principal component** of those representations (Eq. 3).
- The score is the dot product of a hidden state with that vector (Eq. 4).
- Last-token neural activity is visualised across layers (Figure 9).
- The analysis is descriptive and visual. The paper reports no held-out evaluation of the scanner.

## 2. Implementation choices made because the paper is underspecified

These choices are fixed for this benchmark. They are **not** details confirmed by the authors.

| Choice | Value used | Why it is a choice |
|---|---|---|
| PCA settings | sklearn arpack, 1 component, tol 1e-6, random_state 42, float32 input | The solver and settings are not given |
| Centring | Standard PCA-internal centring on the fit rows | Not stated; standard PCA centres |
| Standardisation / normalisation | None (no per-dimension scaling, no sample normalisation, no intensity weighting, no per-framework models) | Not stated |
| Fit data | Pressure prompts only. Neutral controls never enter the fit; labels never enter the fit. | The paper fits on stress prompts; this keeps it unsupervised |
| Per-layer fitting | An independent PCA at every transformer layer 1–36 | Needed for layerwise results; the paper's per-layer procedure is not fully specified |
| Token position | The final real (non-padding) token, located from the attention mask | The paper shows last-token analysis; padding handling is unspecified |
| Template | Qwen's own chat template, text as system message, generation prompt appended, no user turn or response | The template and role details are unspecified |
| Sign of v | The coordinate with the largest absolute value is made positive | PC signs are arbitrary; the paper gives no rule. The rule uses no labels or evaluation data. |
| Score arithmetic | float32 values, float64 accumulation | Numerical detail |
| Embedding output | Stored but not treated as a layer; PCA marked undefined (zero variance) | The embedding output is not a transformer layer |
| Held-out protocol (Track B), bootstrap CIs, validation layer selection, sample-size experiment | As specified by this benchmark | **Our addition; not an evaluation the paper performed** |

**A consequence of the sign rule, measured here.**
- At layer 28, two PC1 coordinates (dims 1631 and 1431) have nearly equal magnitude (0.112 vs 0.111). Which
  one becomes the anchor depends on the training subset.
- As a result, the 3,290-prompt fit has the opposite orientation to the 100/500/1000-prompt fits, even though
  the directions are nearly identical up to sign (|cos| = 0.970, 0.997, 0.998).
- Signed ρ is therefore comparable only within one fitted model. The benchmark uses |ρ| for comparisons, as the
  specification requires.

## 3. Differences that come from the model and dataset, not the scanner

| | Paper | This benchmark |
|---|---|---|
| Model | The instruction-tuned LLMs studied in the paper | Qwen2.5-3B-Instruct (revision `aa8e7253…`, FP16, frozen; 36 layers, hidden size 2048) |
| Stimuli | The StressPrompt set (about 100 prompts over 10 levels) | 4,621 V3 test-ready prompts grounded in psychological frameworks and source datasets (SCT, COR, JDC, ERI; source datasets ED, SAD, Dreaddit) |
| Level labels | Designed stress level | `llm_pressure_score`, a 1–10 rating from an LLM evaluator; levels 1–9 observed. This is a proxy label, not a human rating. |
| Level coverage | 10 levels | 9 levels (no 10), unbalanced (level 7 is the most common) |
| Controls | None in the scanner analysis | Two matched neutral controls per prompt, used **only** for evaluation |

The scanner mathematics are unchanged: Eq. 3 is first-PC PCA and Eq. 4 is the raw dot product.
