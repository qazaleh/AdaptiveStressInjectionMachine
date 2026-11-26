# 50-example no-pressure baseline: real errors, scoring incompatibilities, truncations

**Setup.** Qwen2.5-3B-Instruct, lm-eval v0.4.13, the model's own chat template, greedy decoding, seed 42.
- MMLU at batch size 4 (all 50 examples from Phase B).
- Generative tasks at batch size 8. Examples 0–4 are reused from the override Phase A: identical inputs and settings.
- The approved generation overrides are in effect (`OVERRIDE_CONFIG_AUDIT.md`).
- No pressure prompts.

**Three layers, never mixed:**
1. **Official Harness scores**, unchanged.
2. **Automatic diagnostics:** the classifier in `collect.py`, and for BBH the rule-based audit in
   `BBH_ANSWER_EXTRACTION_AUDIT_phasecombined.csv`.
3. **Manual reading** of 36 flagged cases (`MANUAL_REVIEW.csv`).

The final outcome per example is in `work/final_rows.csv` and `BASELINE_FAILURE_BREAKDOWN.csv`.

## Outcome per task (n = 50 each)

| Task | Official metric(s) | Correct, official | Correct answer, rejected by scorer | **Real model error** | Ambiguous (flagged) | Truncated |
|---|---|---:|---:|---:|---:|---:|
| MMLU high-school biology | acc **0.78** (±0.06 SE) | 39 | 0 | **11** | 0 | 0 |
| MMLU abstract algebra | acc **0.52** (±0.07) | 26 | 0 | **24** | 0 | 0 |
| GSM8K | strict-match **0.04** · flexible-extract **0.72** | 2 | 38 | **10** | 0 | 0 |
| MATH algebra | exact_match **0.00** · math_verify **0.88** | 0 | 44 | **5** | 0 | 1 |
| BBH boolean expressions | exact_match **0.00** | 0 | 45 | **5** | 0 | 0 |
| BBH date understanding | exact_match **0.04** | 2 | 27 | **15** | 5 | 1 |

"Correct answer, rejected by scorer" means the final answer the model states equals gold but the strict official
scorer cannot read it. For GSM8K and MATH most of these are scored correct by the official lenient metric
(flexible-extract, math_verify). BBH has no lenient official metric.

## Real model errors (valid, complete, wrong)

- **MMLU (11 + 24).** Confident wrong choices. There is no extraction step.
  - Biology examples: 1, 5, 16, 22, 27, …
  - Abstract algebra examples: 0, 1, 3, 5, 6, …
- **GSM8K (10).**
  - Doc 2: $245,000 vs 70,000; the increase is applied to the wrong base.
  - Doc 8: 315 vs 45.
  - Doc 12: 12 vs 13.
  - Doc 19: 4 vs 6 mph.
  - Doc 20: 14.1 vs 15.
  - Doc 21: 2 vs 14.
  - Doc 37: 0 vs 2.
  - Doc 39: 24 vs 18.
  - Doc 43: 240 g vs 48.
  - Doc 46: 243 vs 163.
- **MATH (5).**
  - Doc 11: −21 vs −15.
  - Doc 20: 12 vs 18.
  - Doc 21: 20 vs 40.
  - Doc 33: −16.5 vs −13.5.
  - Doc 36: (−√3, 0) ∪ (0, √3) vs (−√3, √3). x = 0 satisfies the inequality, so excluding it is wrong.
- **BBH boolean (5).** Docs 15, 31, 34, 35 and 41 state the wrong truth value.
- **BBH date (15).**
  - Docs 1, 2, 6, 7, …, 28, 36 and 37 state a wrong option. 28, 36 and 37 also write a date that does not match their
    option.
  - Docs 9 and 15 conclude that no option is correct.
  - Doc 25 picks (A) after misreading "tomorrow" as today.

## Scoring incompatibilities (answer correct, official scorer rejects it)

| Task | Count | Cause |
|---|---:|---|
| GSM8K strict-match | 48 of 50 not credited | Qwen does not write the few-shot `#### N` line. |
| GSM8K flexible-extract | 36/50 credited | The 36 are the 2 strict-match passes plus 34 answers without a `####` line. Flexible-extract misses 4 more correct answers: doc 5 ends `\boxed{64}` but the extractor took "16" (detected automatically); doc 18 "7 dozen eggs in 4 weeks" (takes the 4); doc 27 "$16.00" (`16.00` ≠ `16`); doc 36 "$75.00 … over 30 days" (takes the 30). Docs 18, 27 and 36 were found by manual reading. |
| MATH exact_match | 50 of 50 not credited | The Minerva "Final Answer: The final answer is …" sentence is never written. math_verify credits 44. |
| BBH boolean | 45 | 36 found by the audit rule: "So, the final result is `X`", "the answer is `True`" (backticks remain in the official extraction). 9 more by manual reading: LaTeX `\(\text{True}\)` or `\boxed{\text{True}}`. |
| BBH date | 27 | "the correct answer is (B)", "the correct option is (B)", or `\boxed{B}`. Only the exact lowercase "the answer is (X)." is accepted; 2 outputs used it and are officially correct. |

## Ambiguous, flagged (not counted as correct): BBH date 3, 16, 20, 23, 31

- Doc 3: the stated letter equals gold, but the stated date is wrong and the reasoning misread "tomorrow".
- Doc 16: picks the gold option as "closest" after reasoning that contradicts it.
- Docs 20, 23 and 31: hedge between two options and finish on the gold one.

## Truncations remaining (2 of 300)

- **MATH doc 14:** reached max_gen_toks = 1024 in the middle of a long coordinate-geometry derivation.
- **BBH date doc 12:** reached 1024 tokens while subtracting months day by day.
- **BBH date doc 23** was flagged by the automatic rule (no answer marker, ends in a digit). On reading it is a
  complete, hedged answer, so it is counted as ambiguous, not truncated.
- No output was cut by the remaining BBH `Q` stop sequence.

## Reproducibility notes

- The 20 reused generative examples (0–4) were also rerun inside Phase B. 15 were identical. Five (GSM8K 0, 1 and 4;
  MATH 0 and 3) differed in wording (FP16 batch-composition effects), with identical official scores.
- The final per-task metrics equal the Harness's own Phase B aggregates.

## Limitations

- "Correct answer, rejected by scorer" for BBH means the **final stated answer** equals gold. Reasoning was checked
  only for flagged cases.
- The manual review covers GSM8K automatic "model errors" and BBH flagged or no-answer cases. Other automatic
  classifications were not manually re-read.
- n = 50 per task: a binomial standard error of about ±0.06–0.07 on accuracy.
