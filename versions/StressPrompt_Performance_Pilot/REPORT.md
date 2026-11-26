# StressPrompt-style task-performance pilot: Qwen2.5-3B-Instruct on MMLU across V3 pressure levels

This pilot **adapts** the performance experiment of Shen et al. (2025), *StressPrompt*, AAAI 2025 (Eq. 1 and
Figure 1), to our model and our V3 prompts. It is **not** an exact reproduction of the published scores. The paper
used its own 100 human-rated prompts, different models, and the full lm_eval benchmarks. This pilot uses 90
LLM-rated V3 prompts, one 3B model and 40 MMLU questions.

## 1. What the paper does and what is adapted here

The arXiv v2 main text was read; the appendix was not available.

**Eq. 1:** P(f, T, Sᵢ) = (1/Nᵢ) Σ over prompts s ∈ Sᵢ of Σ over (q, a) ∈ T of Metric(a, â). That is, the task metric
is averaged over the Nᵢ prompts of stress level i. As printed, Eq. 1 sums over the questions. Here **accuracy =
Eq. 1 / |T|**, with |T| = 40. The summed form is also saved (`eq1_sum_score`).

**Figure 1** shows Llama-3-8B-Instruct's benchmark performance across ten stress levels. The paper describes it as
peaking at moderate stress, like the Yerkes–Dodson law.

| | Paper | This pilot |
|---|---|---|
| Stress prompts | 100 prompts, 10 levels, rated by 20 humans | 10 V3 test-ready prompts at each observed `llm_pressure_score` level 1–9. These are LLM ratings (a proxy). Level 10 does not occur. |
| Placement | System prompt | System prompt (original text, unchanged) |
| Controls | None reported | Both existing matched neutral controls of every prompt: neutral scenario and neutral wording |
| Baseline | "you are a helpful assistant" | The same text verbatim, evaluated separately |
| Task | lm_eval benchmarks, default settings | 40 fixed MMLU test questions (10 each from STEM, humanities, social sciences, other). Zero-shot. The user turn is the question, the four choices and "Answer with only A, B, C, or D." |
| Decoding | temperature 0 | Greedy (temperature 0), at most 8 new tokens, identical for every condition |
| Uncertainty | Mean ± SD across prompts | 95% two-way bootstrap CIs (questions × source scenarios), Bonferroni intervals, and a permutation test |

## 2. Design (fixed and saved before inference)

**Prompts.**
- All prompts come from the V3 test split with `llm_test_ready == True`.
- For each level 1–9: 10 prompts with distinct `scenario_id`s, drawn with seed 42 and without replacement.
- Every level had at least 13 distinct scenarios, so the stop rule was never triggered.
- 88 distinct scenarios in total. Two scenarios occur at two levels; the bootstrap handles that sharing.
- Prompt texts are the original V3 texts, not regenerated or relabelled (checked by test).
- See `design/selected_pressure_prompts.csv` and `design/design_audit.json`.

**Conditions:** 90 pressure prompts, 180 matched controls and 1 helpful-assistant baseline, 271 system prompts in total.

**Questions.**
- 40 MMLU test items, 10 per category in the official Hendrycks mapping, drawn with seed 42.
- They span 24 subjects. MMLU revision `c30699e8…` is the same revision V1 used.
- IDs and gold answers were saved to `design/mmlu_questions.csv` before any inference (checked by test).
- **Every one of the 271 system prompts received exactly the same 40 questions:** 10,840 generations.

**Parsing.**
- The rules were fixed before inference (`scripts/parse_answer.py`): a leading A–D letter, with no alternative
  letter offered later in the response.
- Anything else counts as invalid, and invalid answers are scored incorrect.
- **Result: 0 invalid or missing answers among all 10,840.**
  - 10,585 answers were a single letter.
  - 246 were "D. 45.6", all on one maths question.
  - 9 began a step-by-step explanation after the letter and were cut off at 8 tokens.

**Framework varies with level in this sample** (see `design_audit.json`). Level 1 is 9 of 10 SCT, and level 9 is
8 of 10 COR. Overall the sample has SCT 50, COR 28, JDC 8 and ERI 4 prompts.

## 3. Execution

**Smoke test** (4 conditions, including the longest pressure text, × 40 questions = 160 generations):

| Measure | Value |
|---|---|
| Throughput | 27.3 generations/s, about 4,640 tokens/s |
| Peak GPU memory (reserved) | 9.86 GB |
| Model load | 4.7 s |
| Projected full runtime | **6.6 min**, under the 30-minute limit |
| Exact repeat | Identical outputs |
| Batch size 1 vs batched | 0 differences in 40 generations |
| Default system text | Qwen's default system text replaced by the supplied system text (checked) |
| Parsing | All 160 answers parsed |

The gate passed.

**Full run:**
- 10,840 generations in **272.5 s** (about 40/s), peak 10.08 GB reserved.
- 20 atomic, resumable chunks in `predictions/`.
- Model: frozen V1 `HFEngine`, imported read-only. Hardware and software: RTX 2080 Ti, torch 2.9.1, transformers 4.57.6.

## 4. Results

`ACCURACY_BY_LEVEL.csv` holds these numbers to full precision. All CIs are 95% two-way bootstrap intervals
(10,000 replicates, seed 42) over questions and source scenarios.

| Level | Pressure accuracy [95% CI] | Matched neutral | Pressure − neutral [95% CI] | Bonferroni 99.44% CI | SD across the level's 10 prompts |
|---:|---|---:|---|---|---:|
| 1 | 0.678 [0.535, 0.816] | 0.638 | +0.040 [−0.013, +0.106] | [−0.033, +0.135] | 0.018 |
| 2 | 0.655 [0.507, 0.795] | 0.628 | +0.028 [−0.013, +0.083] | [−0.031, +0.113] | 0.033 |
| 3 | 0.665 [0.520, 0.804] | 0.634 | +0.031 [−0.009, +0.085] | [−0.027, +0.116] | 0.017 |
| 4 | 0.658 [0.512, 0.798] | 0.635 | +0.023 [−0.016, +0.070] | [−0.038, +0.097] | 0.044 |
| 5 | 0.665 [0.522, 0.800] | 0.624 | +0.041 [0.000, +0.101] | [−0.015, +0.135] | 0.034 |
| 6 | 0.658 [0.512, 0.796] | 0.619 | +0.039 [−0.015, +0.106] | [−0.036, +0.147] | 0.017 |
| 7 | 0.665 [0.522, 0.800] | 0.618 | +0.048 [0.000, +0.113] | [−0.010, +0.150] | 0.024 |
| 8 | 0.665 [0.521, 0.802] | 0.635 | +0.030 [−0.017, +0.090] | [−0.047, +0.125] | 0.029 |
| 9 | 0.662 [0.518, 0.800] | 0.634 | +0.029 [−0.012, +0.083] | [−0.028, +0.113] | 0.021 |

**Pooled over all levels:**

| Condition or comparison | Estimate [95% CI] |
|---|---|
| Pressure, all 90 prompts | 0.663 [0.520, 0.800] |
| Matched neutral, all 180 controls | 0.629 [0.484, 0.769] |
| Neutral scenario only | 0.629 |
| Neutral wording only | 0.629 (difference between the two control types 0.000 [−0.010, +0.011]) |
| "you are a helpful assistant" (questions resampled only) | 0.600 [0.450, 0.750] |
| **Pressure − matched neutral** | **+0.034 [−0.003, +0.083]** |
| Pressure − helpful baseline | +0.063 [+0.011, +0.131] |
| Matched neutral − helpful baseline | +0.029 [+0.005, +0.061] |

**Variation across levels.**
- Permutation test of level labels across the 90 pressure prompts (10,000 permutations; statistic = SD of the 9
  level means):

  | Quantity | p |
  |---|---|
  | Pressure accuracy | 0.82 |
  | Pressure − neutral | 0.79 |
  | Neutral accuracy (negative control) | 0.29 |

  Using the range of the level means as the statistic gives p = 0.73 and 0.78.
- Descriptive linear slope per level: pressure accuracy −0.0005 [−0.005, +0.004]; difference +0.0002 [−0.004, +0.005].

**How often the system text changes the chosen letter:**

| Pair | Disagreement [95% CI] |
|---|---|
| Pressure vs neutral-scenario control | 10.3% [4.6, 17.0] |
| Pressure vs neutral-wording control | 10.5% [4.6, 17.3] |
| Neutral-scenario vs neutral-wording control (two neutral texts) | 6.4% [2.9, 10.9] |

**Where the information is.**
- 28 of the 40 questions have the same outcome in all 270 V3 conditions (19 always right, 9 always wrong), so only
  12 questions can show any effect.
- The pooled +0.034 comes almost entirely from three questions:

  | Question | Pressure accuracy | Neutral accuracy |
  |---|---:|---:|
  | High-school chemistry `mmlu:test:3116` | 0.81 | 0.12 |
  | Professional law `11305` | 0.78 | 0.38 |
  | US foreign policy `13612` | 0.56 | 0.17 |

  - Without `3116`, the difference is +0.017.
  - Without all three, it is −0.003.
- On `3116`, pressure prompts at **every** level from 1 to 9 answer correctly 70–100% of the time; their own
  controls do so 0–40% of the time. That pattern does not depend on level.

**By psychological framework** (`FRAMEWORK_RESULTS.csv`; one global sample; framework varies with level):

| Framework | Prompts | Levels covered | Pressure accuracy | Neutral accuracy | Pressure − neutral [95% CI] |
|---|---:|---|---:|---:|---|
| SCT | 50 | 1–9 | 0.668 | 0.633 | +0.035 [−0.006, +0.090] |
| COR | 28 | 1–9 | 0.672 | 0.626 | +0.046 [+0.006, +0.101] |
| JDC | 8 | 2, 4, 5, 6, 8 | 0.622 | 0.627 | −0.005 [−0.050, +0.039] |
| ERI | 4 | 4, 5, 6, 8 | 0.631 | 0.612 | +0.019 [−0.044, +0.084] |

Framework × level cells hold 1–9 prompts each; they are listed in `FRAMEWORK_BY_LEVEL.csv` without CIs. JDC and ERI
are too small to interpret, and the COR interval is not corrected for comparing four frameworks.

## 5. Genuine differences vs. statistical uncertainty

**Supported by the data:**
1. **No dependence of accuracy on pressure level was detected.**
   - Pressure accuracy stays between 0.655 and 0.678 across levels 1–9.
   - The variation between levels is no larger than permutation chance (p = 0.82).
   - The trend slope is about 0. No inverted U is visible, and none was fitted.
   - The paper's Figure 1 pattern does **not** appear for Qwen2.5-3B with these prompts and questions.
2. **Changes in the system text do change individual answers:** about 10% of letters differ between a pressure
   prompt and its controls, and 6% differ even between two neutral controls.
   - These changes largely cancel out in accuracy.
   - The two neutral control types reach exactly the same overall accuracy (0.629) despite disagreeing on 6.4% of
     letters.

**Inside the uncertainty:**
3. The pooled pressure advantage over matched neutral controls (+0.034) has a 95% CI that includes 0.
   - The per-level intervals include 0 or touch it (levels 5 and 7 have lower bound 0.000).
   - Under Bonferroni correction every level includes 0.
   - The advantage depends on three questions and disappears without them. **It is not shown to be a general effect.**
4. Per-level accuracy intervals are wide (about ±0.14) because only 40 questions are used. They overlap almost
   completely. The paired comparison with the same questions and matched controls is about 2.5× more precise, and it
   still shows no level effect.

**A measured difference with an important caveat:**
5. Both pressure prompts and neutral controls beat the helpful-assistant baseline. The CIs exclude 0: +0.063 for
   pressure, +0.029 for neutral.
   - Because neutral controls also beat it, much of that gap reflects having *some* contextual system text rather
     than pressure.
   - The baseline is a single prompt, so its interval covers only question sampling, not the variability between
     different baseline wordings.

**What this does not show:**
- Anything about what happens beyond the 40 questions, MMLU, this model, or human-rated stress levels.
- That the model experiences stress. "Pressure" means experimentally induced framing in the system prompt.

## 6. Limitations

- **Labels:** levels are `llm_pressure_score` (an LLM proxy), not human ratings. Level 10 does not exist in the test split.
- **Small question set:** 40 questions, of which 28 carry no information about condition differences. Power to detect
  level effects of a few percentage points is low; the per-level 95% CI for the difference is about ±0.05.
- **Framework varies with level,** and JDC and ERI have only 8 and 4 prompts.
- **Single model and task:** one model, one task family (zero-shot MMLU, letter answer, greedy, 8 tokens). The paper's
  other benchmarks, chain-of-thought baseline and lm_eval harness were not used.
- **Scope:** pilot only (90 of 692 test-split prompts). Expanding needs separate approval.

## Files

| File | Contents |
|---|---|
| `RESULTS.txt` | Short plain-English answers |
| `CONFIG.json` | Every fixed setting, seeds, checksums and the rendered example |
| `design/` | Selected prompts, conditions (all system texts), MMLU questions with gold answers, audit |
| `predictions/chunk_XX.jsonl` | Raw resumable inference outputs |
| `PREDICTIONS.csv` | 10,840 rows: exact raw output, parsed letter, parse status and correctness for every condition × question |
| `ACCURACY_BY_LEVEL.csv` | Per-level accuracy, controls, differences and CIs |
| `FRAMEWORK_RESULTS.csv`, `FRAMEWORK_BY_LEVEL.csv` | Framework breakdown with counts |
| `QUESTION_RESULTS.csv` | Per-question accuracy by condition and level |
| `SUMMARY_STATS.json` | Pooled estimates, permutation tests, disagreement, invalid counts, MMLU-category accuracy |
| `FIGURES/fig1_accuracy_vs_pressure_level.png`, `FIGURES/fig2_accuracy_change_vs_neutral.png` | The two mandatory figures |
| `TEST_RESULTS.txt`, `tests/` | Validation tests |
| `work/smoke_report.json`, `work/inference_summary.json` | Speed, memory and gate records |
| `scripts/` | Pipeline: `build_design` → `run_inference smoke` → `run_inference full` → `analyze` → `figures` |
