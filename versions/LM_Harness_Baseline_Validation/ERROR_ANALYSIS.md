# Error analysis: Phase A (30 examples; Phase B not run)

**Failure types** (exclusive):
- **Model error:** a valid, scorable answer that is wrong.
- **Format/scoring error:** the answer is present and correct, but the official strict extractor cannot read it.
- **Truncation:** the output was cut off before completion, either at max_gen_toks or by an official stop sequence.

For tasks with two official metrics, a strict-metric failure whose lenient metric (`flexible-extract`,
`math_verify`) is correct counts as format/scoring. Truncation is assigned first, so a truncated output counts as
truncation even when its lenient score happens to be 1.

| Task | n | Correct (strict / primary) | Correct (lenient) | Model error | Format/scoring error | Truncation (token limit / stop sequence) |
|---|---:|---:|---:|---:|---:|---:|
| mmlu_high_school_biology | 5 | 4 | — | 1 | 0 | 0 |
| mmlu_abstract_algebra | 5 | 2 | — | 3 | 0 | 0 |
| gsm8k | 5 | 0 | 4 | 0 | 3 | 2 (2 / 0) |
| minerva_math_algebra | 5 | 0 | 2 | 0 | 2 | 3 (3 / 0) |
| bbh_cot_fewshot_boolean_expressions | 5 | 0 | — | 0 | 0 | 5 (0 / 5) |
| bbh_cot_fewshot_date_understanding | 5 | 0 | — | 0 | 0 | 5 (0 / 5) |
| **Total** | 30 | 6 | | 4 | 5 | 15 |

## Model errors (genuine)

- **Biology doc 1:** chose B (log p = −0.04) over gold A (−3.54).
- **Abstract algebra:**
  - Doc 0: D instead of B.
  - Doc 1: A instead of C.
  - Doc 3: D instead of B.

  These are confident wrong choices on a hard subject. With 4 options, chance is 0.25.
- **GSM8K doc 2** (counted as truncation): before the cut-off, the model applied the 150% increase to the $130,000
  total cost instead of the $80,000 purchase price. The reasoning error is visible, but the output was also cut off
  at 256 tokens.

## Format/scoring errors

All five are correct answers written as `\boxed{N}`:
- **GSM8K docs 0, 1 and 3:** strict-match needs `#### N`. flexible-extract scores all three correct.
- **MATH docs 1 and 4:** exact_match needs "Final Answer: The final answer is N. I hope it is correct." math_verify
  scores both correct.

## Truncation

- **BBH (10/10):** stopped by the official `\n\n` stop sequence after the first sentence, after 11–47 of the 1,024
  allowed tokens. No answer was generated, so these say nothing about the model's reasoning ability.
- **GSM8K docs 2 and 4, MATH docs 0, 2 and 3:** stopped at the 256-token HFLM default. Doc 4's flexible-extract score
  of 1 comes from the last number of an unfinished sentence.

## What Phase A shows

1. MMLU log-likelihood evaluation works as intended. Its errors are model errors.
2. Strict-metric scores of zero on GSM8K and MATH come from Qwen-Instruct's answer format, not from wrong answers.
3. Truncation affects 15 of the 20 generative examples under the official configurations, and all 10 BBH examples.
   Until that is resolved, the generative metrics cannot separate model ability from output-length and
   stop-sequence effects.
