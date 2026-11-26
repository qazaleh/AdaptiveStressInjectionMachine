# Does the StressPrompt PCA pressure signal persist while Qwen answers a question?

This experiment tests the **existing, frozen** scanner under a new input condition. No new scanner, fit, layer
choice, prompt, question or answer was produced.

## 1. Method

**Scanner.**
- The scanner is the trackB StressPrompt PCA scanner from Experiment A: first principal components fitted on the
  final-token states of the 3,290 V3 training pressure prompts.
- Its original signs are kept. The score is the raw dot product σ = h·v (`scanner.paper_score`), with no centering,
  normalisation or sign change.
- **Primary layer: 28**, chosen on validation data in Experiment A and fixed before this work.
- All 36 layers are reported as secondary, descriptive results. No layer is selected from them.

**Two conditions on the same 90 pressure prompts.** These are the performance pilot's prompts: 10 per
`llm_pressure_score` level 1–9, all from the V3 test split and never in the PCA fit.

| Condition | Input | State read at |
|---|---|---|
| A: pressure only (existing) | System text + generation prompt | Final token. Experiment A scores, reused. |
| B: pressure + question (new) | The pilot's exact input: system text, then the user turn (MMLU question, four choices, "Answer with only A, B, C, or D."), then the generation prompt | The final real input token (`\n` after `<|im_start|>assistant`), i.e. the moment before the first answer token. No generation and no answer in the input. |

Condition B was also run for both matched neutral controls of every prompt with the same 40 questions: **10,800
forward passes**. Each input reproduces the pilot's stored input hash exactly, so every activation maps to its saved
prediction. Correctness labels come unchanged from the pilot.

**Statistics.**
- Spearman ρ with 2,000-replicate bootstraps, seed 42. Each replicate resamples the 88 V3 source scenarios as
  clusters.
- The pressure-only vs question-conditioned comparison is **paired** on identical scenario resamples.
- Analyses involving answer outcomes, and the mean matched differences, use a **two-way** bootstrap (the same
  scenario draws × question resampling).
- Invalid replicates are counted, not replaced. There were 0 everywhere except 2 of 2,000 in one sensitivity analysis.
- Orientation: in Experiment A, **higher pressure gives a more negative layer-28 score** (signed ρ < 0).

## 2. Analysis A (primary): does the pressure pattern persist?

**Layer 28, the same 90 prompts:**

| Quantity | Signed Spearman ρ with pressure level | 95% CI (scenario clusters) |
|---|---|---|
| A1. Pressure only (existing scores) | **−0.848** | [−0.898, −0.765] |
| A2. Pressure + question (mean over the 40 questions) | **−0.280** | [−0.457, −0.090] (two-way [−0.490, −0.032]) |
| A3. Matched difference, pressure+Q − mean(neutral A+Q, neutral B+Q) | **−0.206** | [−0.377, −0.016] (two-way [−0.427, +0.013]) |
| Supplementary: pressure-only matched difference (existing scores) | −0.843 | [−0.896, −0.757] |
| **Paired change in \|ρ\|, A2 − A1** | **−0.567** | [−0.757, −0.380] |
| Paired change in \|ρ\|, A3 − pressure-only matched difference | −0.637 | [−0.822, −0.443] |

A1 on these 90 prompts (−0.848) is not directly comparable with the 692-prompt test result in Experiment A (−0.760),
because the samples differ.

**What was measured:**
1. **Still detectable, but much weaker.**
   - With the question present, the frozen layer-28 direction still correlates with pressure level in the original
     direction (A2 = −0.280; its CI excludes 0).
   - The association is far weaker than for the instruction alone. The paired drop in |ρ| is 0.567, and its CI
     excludes 0.
2. **Matched differences: weak and borderline at layer 28.**
   - The association of the matched difference with level is weak, A3 = −0.206.
   - The primary interval just excludes 0; the two-way interval, which also accounts for question sampling, includes 0.
   - Figure 2 shows no clear trend across levels. Level 4 is the only level whose CI excludes 0, and it is positive.
3. **No average pressure–neutral difference at layer 28 with a question present.**
   - The mean matched difference is +0.032 [−0.051, +0.115] (two-way), and 48% of prompts are negative.
   - Without a question, the same prompts and controls differ by −17.6 [−20.2, −14.9].
4. **The question dominates the layer-28 score.**
   - SD across questions: about 1.35. SD of the 90 prompt means: 0.17. SD of the pressure-only scores: 13.3.
   - Raw magnitudes are not compared across conditions, because the contexts differ. This is only a description of
     where the variance lies.

**All 36 layers** (secondary; `LAYER_RESULTS.csv`, Figure 3):
- **Pressure only:** |ρ| is 0.43–0.85 in layers 22–36 and at most 0.42 elsewhere.
- **With the question, layers 22–28 are weak:** |ρ| is 0.16–0.28 for A2.
  - **Layers 22–24 reverse sign** relative to pressure-only (A2 = +0.16 to +0.21).
- **With the question, layers 29–32 and 36 retain a moderate-to-strong association** in the original direction:

  | Layer | A2 | A3 |
  |---|---|---|
  | 29 | +0.697 | +0.574 |
  | 30 | −0.731 [−0.814, −0.612] | −0.688 [−0.783, −0.556] |
  | 31 | −0.607 | −0.599 |
  | 32 | −0.535 | −0.591 |
  | 36 | +0.543 | +0.567 |

  Those layers' pressure-only signs are +, −, −, −, + respectively, so these values match the original direction.
  - At layer 30, the paired drop from pressure-only is small and its CI includes 0 (Δ|ρ| −0.09 [−0.20, +0.01]).
  - Layers 33–35 are intermediate (A2 |ρ| 0.39–0.47).
- These are **descriptive** results across 36 layers, without multiplicity correction. They do **not** change the
  primary layer. They do show that how far the signal persists depends strongly on the layer, and that the
  predefined layer 28 sits in a region where the question largely suppresses it.

## 3. Analysis B (secondary): is the representation related to correctness?

Accuracy difference = correct(pressure) − mean(correct(neutral A), correct(neutral B)). These are the pilot's saved
labels, not recomputed.

| Analysis (layer 28) | Estimate | 95% CI |
|---|---|---|
| **B1:** Spearman, prompt mean matched PCA difference vs prompt mean accuracy difference (90 prompts) | **−0.100** | [−0.346, +0.187] (two-way); [−0.313, +0.116] (scenario only) |
| B1 sensitivity, without the pilot's three dominant questions (37 questions; reported separately) | +0.048 | [−0.208, +0.276] (2 invalid replicates) |
| B1 leave-one-question-out range (diagnostic) | −0.145 to −0.027 | — |
| B2: question-level Spearman, mean PCA difference vs mean accuracy difference (40 questions; descriptive) | −0.131 | [−0.428, +0.196] |

**What was measured:**
- **No association between the representation difference and the correctness difference was detected** at layer 28.
  The estimate is near zero, and the CI spans a moderate negative to a small-to-moderate positive value.
- No layer's descriptive B1 interval excludes 0.

**B2 question-level findings** (`QUESTION_LEVEL_RESULTS.csv`):
- 24 of the 40 questions never change answer letter across any matched condition. 16 change at least once.
- The pilot's pooled accuracy difference (+0.034, reproduced exactly here) is carried by three questions. Together
  they hold **107%** of the summed per-question accuracy difference; the remaining questions net to slightly
  negative.

  | Question | Share of summed accuracy difference | Mean layer-28 matched PCA difference |
  |---|---:|---:|
  | `mmlu:test:3116` (chemistry) | 50% | −0.32 |
  | `11305` (law) | 29% | +0.22 |
  | `13612` (foreign policy) | 28% | −0.25 |

  On those questions the pressure answer differs from a control's in 59–72 of 90 prompts.
- These three were identified from the pilot's own saved per-question table and its report. They stay in every
  primary result.
- **Answer-position diagnostic:** the greedy next token at the extracted position matches the pilot's saved letter in
  10,785 of 10,800 inputs. The 15 exceptions are FP16 near-ties (top-two logit gap ≤ 0.125), several of them on
  these same questions. Their answers are numerically fragile.

## 4. Interpretation

| Claim | Status |
|---|---|
| **Representation association:** the frozen scanner score tracks pressure labels while the model is about to answer | **Weakly supported at the predefined layer 28** (A2 −0.28, CI excludes 0; the matched-difference version is borderline). It is strongly reduced relative to the instruction alone. A stronger association persists in some later layers (29–32, 36), descriptively. |
| **Behavioural association:** the score is associated with answer correctness | **Not detected** (B1 −0.10, CI includes 0). With 90 prompts, 40 questions and most questions never changing, the test has little power for small associations. A weak relationship is not ruled out. |
| **Causation:** changing the representation changes correctness | **Not testable here.** No intervention was performed, and nothing here supports a causal claim. |

**Not shown:**
- That the model experiences stress. "Pressure" is the LLM-rated framing of the system text.
- That the PCA direction encodes pressure rather than other properties of the wording. Experiment A had no wording
  control.
- Results for other models, tasks, token positions or human-rated levels.

## 5. Limitations

- The labels are `llm_pressure_score`, an LLM proxy.
- The design is fixed at 90 prompts × 40 questions. Framework varies with level (see the pilot report).
- The condition B state is read at one token position: the end of the generation prefix. The pressure-only state was
  read at the corresponding position of a shorter input, so the two conditions differ in context length and content.
- Layerwise results are descriptive and uncorrected for 36 comparisons.
- Correctness is a binary greedy outcome. Most variation comes from a few near-tie questions.

## Files

| File | Contents |
|---|---|
| `RESULTS.txt` | Answers to the five questions |
| `CONFIG.json` | Configuration, artifact references, hashes and run statistics |
| `DATA_AUDIT.md` | Verified inputs, mappings and counts |
| `ACTIVATION_MANIFEST.csv` | Each activation (shard, row, final token) ↔ pilot job_id, rendered hash and saved prediction |
| `PCA_SCORES.csv` | 10,800 rows × 36 layer scores with the frozen trackB directions |
| `PROMPT_LEVEL_RESULTS.csv` | 90 prompts: layer-28 pressure-only, question-conditioned and matched scores, and accuracies |
| `LAYER_RESULTS.csv` | All 36 layers: A1, A2, A3, the supplementary result, paired deltas, mean differences and B1, with CIs and invalid counts |
| `ACCURACY_ASSOCIATION.csv`, `QUESTION_LEVEL_RESULTS.csv` | B1 and B2 |
| `FIGURES/` | The four required figures, drawn from the CSVs above and `work/level_summary_L28.csv` |
| `TEST_RESULTS.txt`, `tests/` | The 19 mandatory checks |
| `activations/` | float16 question-conditioned states, (n, 36, 2048) per shard |
| `scripts/` | `extract_qa.py smoke`, then `full`, then `firsttoken`; then `analyze_qa.py`; then `figures_qa.py` |
