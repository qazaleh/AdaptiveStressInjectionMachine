# StressPrompt performance experiment: 200 MMLU questions

This is a continuation of `versions/StressPrompt_Performance_Pilot`, not a new design. The model, the 90 pressure
prompts, the 180 matched neutral controls, the helpful-assistant baseline, the chat template, decoding, parser and
batch configuration are all the pilot's, imported read-only. Only the question set grew: from 40 to 200 MMLU
questions.

The pilot's 10,840 answers were reused unchanged. 43,360 new answers were generated, for a combined 54,200.

## 1. Design

| Item | Value |
|---|---|
| Model | Qwen2.5-3B-Instruct @ `aa8e7253…`, FP16, frozen; frozen V1 `HFEngine`, generation batch 48 |
| Decoding | Greedy, 8 new tokens, stop at EOS. Pilot parser, so an invalid or missing answer counts as incorrect. |
| System prompts | 90 pressure prompts (10 per `llm_pressure_score` 1–9, V3 test split), their 90 neutral-scenario and 90 neutral-wording controls, and "you are a helpful assistant". 271 in total. |
| User message | Pilot format: question, `A.`–`D.` choices, "Answer with only A, B, C, or D." |
| Questions | 40 original and 160 new. 50 per Hendrycks group: STEM, humanities, social sciences, other (business, health, misc.). |
| Answers | 271 × 200 = 54,200 (10,840 reused + 43,360 new) |

**Question selection** (saved to `QUESTION_MANIFEST.csv` and `design/new_questions_160.csv` before any inference):
- **Source:** the same pinned MMLU test parquet as the pilot (SHA-256 `74a41822…`, identical to the pilot's record) and
  the same official Hendrycks group mapping.
- **Pilot check:** before selecting, I re-derived the pilot's 40 questions from the parquet with the pilot's own
  procedure. Every text, choice, gold answer and message hash matched.
- **Eligible questions,** within each group:
  - all test rows of the group,
  - minus the original 40 IDs,
  - minus every row whose exact question text (stripped) appears more than once in the 14,042-row test split.
    That removes 327 rows, including one duplicate of an original question and generic stems such as "Which of the
    following is true?".
- **Sampling:** eligible IDs sorted lexicographically as `mmlu:test:<row>` strings. One `numpy.random.default_rng(42)`
  is shared across the four groups in the pilot's group order, with `rng.choice(n, 40, replace=False)`.
- **Gold answers:** MMLU's own. Nothing about difficulty or model behaviour was used.

**Decisions where the protocol left room** (each follows the pilot's existing convention):
- One generator is shared across the groups, as in the pilot.
- "Exact duplicate question text" means the question text alone. All copies are excluded, so the rule does not
  depend on row order.
- The smoke inputs are the pilot's four smoke conditions × the 8 longest new questions, which gives a worst-case
  memory check.
- The chunk size is the pilot's 542, which gives 80 resumable chunks.

## 2. Preflight and run

| Check | Result |
|---|---|
| Pilot artifacts | 90 prompts, 271 conditions, 40 questions and 10,840 predictions verified. Predictions equal the raw chunks, and the pilot parser reproduces every label. |
| Pilot inputs re-rendered with the tokenizer | 10,840 / 10,840 reproduce the stored `rendered_sha256` |
| New inputs | System text verbatim. User message identical across all 271 conditions and equal to the manifest hash. 58–577 prompt tokens, mean 170 (pilot: 54–468, mean 163). |
| Smoke test (32 inputs) | All valid. Repeat bitwise identical. Batch-1 output equals batched output. Peak 9.07 GB. |
| Runtime projection | 26.0 min, the most pessimistic of three methods. The limit was 45 min. |
| Full run | 43,360 answers in 1,205.7 s (20.1 min). Peak 10.30 GB reserved, under 10.5 GB (checked after every chunk). No stop. |
| Invalid answers (new) | 230 / 43,360 `no_letter`. 220 are on one question (`mmlu:test:4423`), where the model begins "To solve the problem, we need to" and is cut off at 8 tokens. By condition: 92 pressure, 136 control, 2 baseline; 22–30 per level. All scored incorrect. |

## 3. Statistics

- **Accuracy:** the mean over prompts of each prompt's mean correctness over the question set (the pilot's Eq. 1 /
  |T|).
- **Matched neutral:** the mean of the prompt's two controls on the same question.
- **Bootstrap:** two-way cluster bootstrap, 2,000 replicates, seed 42.
  - The 88 source scenarios and the question IDs are resampled with replacement as separate clusters.
  - A scenario's pressure prompt(s) and their controls move together. Two scenarios contain two prompts each.
  - All conditions share each question draw.
  - Percentile intervals. Undefined replicates are counted: there were none, except in framework subgroups and in
    the 40-question ρ, with counts in the CSVs.
- **Intensity association:** Spearman ρ between level and per-prompt accuracy.
  - Two-sided permutation test, 5,000 permutations, seed 42.
  - Level labels are permuted at the source-scenario level: label sets are reassigned between scenarios with the
    same number of selected prompts (86 with one, 2 with two).
  - The permutation test holds the questions fixed. The bootstrap CI for ρ also resamples questions.
- **Carried over from the pilot:** the between-level-SD omnibus statistic and Bonferroni (0.05/9) per-level
  intervals.
- **No curve fitting:** no inverted-U or other curve was fitted.

## 4. Results

### A. Accuracy vs pressure level (all 200 questions; `LEVEL_RESULTS.csv`, Figure 1)

| Level | Pressure | Matched neutral | Pressure − neutral [95% CI] | Bonferroni CI |
|---:|---|---|---|---|
| 1 | 0.667 [0.605, 0.729] | 0.629 | **+0.038** [+0.015, +0.064] | [+0.006, +0.074] |
| 2 | 0.656 [0.595, 0.719] | 0.626 | +0.030 [+0.008, +0.054] | [−0.000, +0.066] |
| 3 | 0.650 [0.589, 0.713] | 0.624 | +0.026 [+0.004, +0.050] | [−0.003, +0.062] |
| 4 | 0.640 [0.580, 0.706] | 0.631 | +0.010 [−0.013, +0.034] | [−0.021, +0.044] |
| 5 | 0.644 [0.581, 0.706] | 0.620 | +0.023 [+0.003, +0.047] | [−0.005, +0.059] |
| 6 | 0.647 [0.586, 0.710] | 0.630 | +0.017 [−0.006, +0.042] | [−0.015, +0.050] |
| 7 | 0.646 [0.585, 0.709] | 0.625 | +0.021 [−0.002, +0.046] | [−0.010, +0.057] |
| 8 | 0.644 [0.584, 0.709] | 0.626 | +0.018 [−0.004, +0.044] | [−0.014, +0.055] |
| 9 | 0.647 [0.586, 0.711] | 0.630 | +0.018 [−0.005, +0.042] | [−0.013, +0.053] |

The helpful-assistant baseline is 0.650 [0.585, 0.715].

### B. Overall paired effect (all 200 questions)

| Contrast | Estimate [95% CI] |
|---|---|
| Pressure − matched neutral | **+0.022 [+0.005, +0.043]** |
| Pressure − neutral-scenario control | +0.023 [+0.005, +0.044] |
| Pressure − neutral-wording control | +0.021 [+0.004, +0.042] |
| Neutral-scenario − neutral-wording | −0.002 [−0.007, +0.003] |
| Pressure − helpful baseline | −0.001 [−0.028, +0.025] |
| Neutral − helpful baseline | −0.023 [−0.052, +0.001] |
| Sensitivity (reported separately): pressure − neutral without the pilot's top-3 questions (197 questions) | +0.015 [−0.002, +0.034] |

Answer letters differ between a pressure prompt and its neutral-scenario control on 9.7% of items, and between the
two neutral controls on 7.3%.

### C. Intensity–accuracy relationship

| Question set | Quantity | Spearman ρ [bootstrap 95% CI] | Permutation p (two-sided) | Between-level SD, p |
|---|---|---|---|---|
| all 200 | pressure accuracy | **−0.425** [−0.567, +0.022] | 0.0002 | 0.0081, 0.0002 |
| all 200 | pressure − neutral | −0.424 [−0.533, +0.039] | 0.0002 | 0.0083, 0.0002 |
| all 200 | neutral accuracy (negative control) | −0.013 [−0.257, +0.255] | 0.91 | 0.0034, 0.12 |
| original 40 | pressure accuracy | −0.059 [−0.402, +0.298] | 0.58 | 0.0066, 0.81 |
| original 40 | pressure − neutral | −0.003 [−0.262, +0.285] | 0.98 | 0.0081, 0.80 |
| new 160 | pressure accuracy | −0.436 [−0.570, −0.022] | 0.0002 | 0.0093, 0.0002 |
| new 160 | pressure − neutral | −0.435 [−0.542, −0.003] | 0.0004 | 0.0099, 0.0002 |

A p-value of 0.0002 is the smallest possible with 5,000 permutations (1/5,001).

**The observed curve** is highest at level 1 (0.667). It falls to 0.640 at level 4 and stays at 0.644–0.647 through
level 9.

**Two tests disagree on the trend:**
- Holding the 200 questions fixed, prompts at higher levels answered slightly worse, and this is very unlikely under
  random relabelling of scenarios.
- When questions are resampled, the all-200 CI for ρ reaches +0.022, so the trend is not robust to which questions
  are asked.

**The trend is concentrated** (descriptive, from the per-level columns of `QUESTION_ANALYSIS.csv`):
- 43 of the 200 questions differ in pressure accuracy between levels 1–3 and levels 4–9.
- Five questions carry 61% of that gap. The largest is `mmlu:test:1183` (college mathematics): 0.7 at level 1 vs 0.4
  at levels 5 and 9.

**No inverted U:** there is no mid-level peak, and level 4 is the minimum for both pressure accuracy and the
difference.

### D. Question level (`QUESTION_ANALYSIS.csv`)

- **Answer changes:** 81 of the 200 questions change answer under at least one of the 271 system prompts (16 of the
  original 40, 65 of the new 160). The other 119 give the same answer under all 271.
- **Concentration:** the summed per-pair differences are +630 across questions with a positive difference and −230.5
  across questions with a negative one. Six questions provide half of the positive total.
- **Largest contributors** (share of the summed difference):

  | Question | Share |
  |---|---|
  | `mmlu:test:191` (anatomy, new) | +18.3% |
  | `13411` (sociology, new) | +16.9% |
  | `3116` (high-school chemistry, pilot top-1) | +15.5% |
  | `3313` (European history, new) | −11.6% |
  | `13359` (security studies, new) | +11.0% |
  | `12380` (professional medicine, new) | −10.3% |

- **The pilot's three influential questions no longer dominate.** In the pilot they held 107% of the summed
  difference; with 200 questions they hold 33% (ranks 3, 8 and 9). Without them, the pooled difference becomes
  +0.015 [−0.002, +0.034].
- **MMLU groups** (each group's 50 questions resampled separately):

  | Group | Pressure | Neutral | Pressure − neutral [95% CI] |
  |---|---|---|---|
  | STEM | 0.679 | 0.644 | +0.035 [+0.004, +0.077] |
  | Humanities | 0.471 | 0.463 | +0.008 [−0.025, +0.039] |
  | Social sciences | 0.787 | 0.763 | +0.024 [−0.011, +0.071] |
  | Other | 0.659 | 0.637 | +0.021 [−0.019, +0.065] |

  Details are in `work/category_results.csv`.

### E. Frameworks (`FRAMEWORK_RESULTS.csv`; descriptive only)

| Framework | Prompts (scenarios) | Levels | Pressure | Neutral | Pressure − neutral [95% CI] |
|---|---|---|---|---|---|
| SCT | 50 (48) | 1–9 | 0.651 | 0.627 | +0.024 [+0.004, +0.047] |
| COR | 28 (28) | 1–9 | 0.651 | 0.626 | +0.025 [+0.004, +0.046] |
| JDC | 8 (8) | 2, 4, 5, 6, 8 | 0.635 | 0.626 | +0.009 [−0.012, +0.032] |
| ERI | 4 (4) | 4, 5, 6, 8 | 0.636 | 0.629 | +0.007 [−0.030, +0.038] (34 undefined replicates) |

- JDC and ERI are far too small to support any conclusion.
- Framework mix varies with level (`work/framework_by_level.csv`), so framework and level effects cannot be
  separated.

### 40 vs 200 questions (Figure 3)

- **Same point estimates:** the original-40 subset, recomputed here, reproduces the pilot's per-level point
  estimates exactly.
- **Narrower CIs:** per-level CIs shrink from about ±0.14 to ±0.06.
- **Smaller pooled difference:** +0.034 [−0.003, +0.080] becomes +0.022 [+0.005, +0.043].
- **A weak trend appears:** the slight downward trend (ρ ≈ −0.43) shows up only with the new questions.
- **Baseline position changes:**
  - On the original 40, pressure prompts beat the helpful baseline by +0.063.
  - On all 200, they match it (−0.001). The baseline scores 0.600 on the original 40 and 0.663 on the new 160.

## 5. Interpretation

| Claim | Status |
|---|---|
| Accuracy changes with labelled pressure intensity | **Weak, not robust.** There is a 2–3 point decline from level 1 to levels 4–9, significant only with the questions held fixed. It is carried by a few questions, and its CI includes 0 under question resampling. |
| Pressure prompts beat matched neutral controls | **Small and fragile.** +2.2 points, CI excludes 0, but it loses support without three questions. Pressure prompts equal the helpful baseline; the controls sit slightly below it. |
| Inverted-U pattern (StressPrompt paper) | **Not observed.** |
| Psychological stress in the model | **Not addressed.** "Pressure" is the LLM-rated framing of the system text. |

## 6. Limitations

- The levels are `llm_pressure_score`, an LLM proxy, with 10 prompts per level from one model.
- Framework, wording family and source vary with level. Intensity was not manipulated causally.
- Correctness is one greedy answer per item. Several decisive items are near-ties between letters, and a few items
  dominate the differences.
- 0.5% of the new answers are invalid. These are concentrated on one question and counted as incorrect, as the
  protocol requires.
- The permutation test holds the questions fixed. The bootstrap accounts for question sampling, and the two disagree
  for the trend.
- A non-significant result does not show that there is no effect.

## Files

| File | Contents |
|---|---|
| `RESULTS.txt` | Direct answers to the six questions |
| `CONFIG.json` | Protocol, artifact hashes, smoke and run statistics |
| `QUESTION_MANIFEST.csv` | 200 question IDs, groups, gold answers and user-message hashes (written before inference) |
| `design/new_questions_160.csv`, `design/design_audit.json` | New questions with full text; pilot verification and selection audit |
| `PREDICTIONS_NEW.csv` | 43,360 new records (pilot column format) |
| `PREDICTIONS_COMBINED.csv` | 54,200 records with a `question_set` column; the original-40 rows equal the pilot's file field by field |
| `LEVEL_RESULTS.csv` | Per level × question set (all200, original40, new160): accuracies, differences, CIs, Bonferroni CIs, invalid counts, baseline |
| `QUESTION_ANALYSIS.csv` | Per question: accuracies, difference, share, answer changes, per-level pressure accuracy |
| `FRAMEWORK_RESULTS.csv` | SCT, COR, JDC, ERI with exact sample sizes |
| `work/analysis_summary.json` | Overall contrasts, association tests, question-level summary, group results |
| `FIGURES/` | fig1 accuracy vs level; fig2 difference vs level; fig3 40 vs 200 |
| `TEST_RESULTS.txt`, `tests/` | The 12 mandatory checks and 2 supplementary checks: 19 tests, all passed |
| `predictions/`, `work/` | Raw resumable chunks, smoke report, run log, figure data |
| `scripts/` | Run in order: `build_questions.py`, then `run_new.py smoke` and `full` (V1 venv), then `analyze_200q.py`, `figures_200q.py` and `write_config.py` (analysis venv) |
