# Scoring and error analysis: Phase A with overrides (same 30 examples)

**Sources:** all metric values are the Harness's own per-sample values.
- Each aggregate equals the mean of its per-sample values.
- Per-example details are in `SMOKE_RESULTS.csv`. Full inputs and outputs are in
  `work/raw_outputs_phaseA.jsonl` and `harness_logs/`.

**Failure types** (exclusive):
- **model error:** a complete output with a wrong answer.
- **format/scoring mismatch:** a complete output with the correct answer, which the strict official extractor cannot
  read. For GSM8K and MATH the official lenient metric (`flexible-extract`, `math_verify`) scores it correct.
- **incomplete generation:** cut off at max_gen_toks, or ending unfinished.

The answer stated in BBH outputs is read from their final line. That reading is a diagnostic only and never a score.

## Completeness

All 20 generative outputs are complete:
- No output reached max_gen_toks; the longest was 752 of 1,024 tokens (MATH doc 2).
- Every output ends with a finished concluding sentence.

## Metrics (n = 5 per task; very imprecise)

| Task | Official metric(s), reported separately | Correct | Model error | Format mismatch | Incomplete |
|---|---|---|---|---|---|
| mmlu_high_school_biology | acc **0.80** | 4 | 1 | 0 | 0 |
| mmlu_abstract_algebra | acc **0.40** | 2 | 3 | 0 | 0 |
| gsm8k | strict-match **0.00** · flexible-extract **0.80** | 0 strict / 4 flexible | 1 | 4 | 0 |
| minerva_math_algebra | exact_match **0.00** · math_verify **1.00** | 0 exact / 5 math_verify | 0 | 5 | 0 |
| bbh_cot_fewshot_boolean_expressions | exact_match **0.00** | 0 | 0 | 5 | 0 |
| bbh_cot_fewshot_date_understanding | exact_match **0.00** | 0 | 2 | 3 | 0 |

MMLU results are identical to the original Phase A, with the same log-likelihoods to the last digit.

## By task

- **GSM8K.**
  - Docs 0, 1 and 3 end in `\boxed{N}`. Doc 4 ends in "…give her chickens 20 cups of feed…". None contains the
    `#### N` line the strict filter needs, so strict-match = 0 for all four. flexible-extract reads each correctly.
  - Doc 2 is a genuine error. The output is complete (277 tokens), but the model applied the 150% increase to the
    $130,000 cost instead of the $80,000 price, and answered $245,000 (gold $70,000).
  - Compared with the original Phase A, docs 2 and 4 now finish instead of stopping at 256 tokens.
- **MATH.** All five complete outputs end in a correct `\boxed{}` answer (2, 10, \frac{9}{7}, i, 4) and score
  math_verify = 1. exact_match = 0 for all five because the Minerva "Final Answer: The final answer is …" sentence is
  never written. Docs 0, 2 and 3, previously cut off at 256 tokens, now finish (359, 752 and 513 tokens).
- **BBH boolean expressions.** All five complete outputs end with "So, the final result (of the expression …) is
  `X`.", and X equals gold every time. The official filter matches only the lowercase phrase "the answer is ", so it
  returns `[invalid]` and exact_match = 0. These are format mismatches.
- **BBH date understanding.**
  - Docs 0, 3 and 4 state the correct option ("So the correct answer is (B) 12/25/1937.", "The correct option is
    (B) …"). "correct answer is" and "correct option is" do not match the lookbehind `(?<=the answer is )`, so they
    score 0: format mismatches.
  - Docs 1 and 2 state wrong options, (B) instead of (A) and (C) instead of (B): genuine model errors.
- **MMLU.** The four errors (biology doc 1; abstract algebra docs 0, 1 and 3) are confident wrong choices. MMLU has
  no format or extraction step.

## Effect of the overrides (same 30 inputs)

- **Incomplete generations:** 15 → **0**.
- **Official metrics changed by the overrides:** MATH math_verify rose from 0.40 to 1.00.
- **Official metrics not changed:** GSM8K strict (0.00) and flexible (0.80), BBH (0.00 and 0.00), and MATH
  exact_match (0.00).
- **What remains:** the format mismatch between Qwen-Instruct's answer style (`\boxed{}`, "the final result is",
  "the correct answer is") and the strict extractors.
- No parser or scoring function was changed. The official strict metrics stand as computed.
