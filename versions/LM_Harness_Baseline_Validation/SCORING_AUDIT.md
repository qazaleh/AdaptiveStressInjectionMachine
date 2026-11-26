# Scoring audit: Phase A (30 examples)

**Sources:** every score below comes from the Harness's own per-sample logs (`harness_logs/phaseA/*/*/samples_*.jsonl`).
- Each Harness aggregate equals the mean of its per-sample values (`work/phaseA_validation.json`).
- Full inputs, raw outputs, extracted answers and metrics are in `RAW_OUTPUTS.jsonl`; one row per example is in
  `SMOKE_RESULTS.csv`.
- No parser of ours was used, and no score was recomputed.

## MMLU: log-likelihood scoring verified by hand

For each example the Harness computed the log-likelihood of the continuations `A`, `B`, `C` and `D`. For all 10
examples, the selected option equals the highest log-likelihood, `acc` equals (selected == gold), and all 40 values
are finite.

| Task | Doc | log p(A) | log p(B) | log p(C) | log p(D) | Selected | Gold | acc |
|---|---:|---:|---:|---:|---:|---|---|---:|
| high_school_biology | 0 | **−1.02** | −19.14 | −19.77 | −18.91 | A | A | 1 |
| high_school_biology | 1 | −3.54 | **−0.04** | −5.19 | −7.75 | B | A | 0 |
| high_school_biology | 2 | −20.22 | −19.80 | **−0.09** | −20.84 | C | C | 1 |
| high_school_biology | 3 | **−0.00** | −12.22 | −17.66 | −18.75 | A | A | 1 |
| high_school_biology | 4 | −16.22 | −21.91 | **−0.00** | −19.42 | C | C | 1 |
| abstract_algebra | 0 | −12.68 | −3.65 | −8.15 | **−0.03** | D | B | 0 |
| abstract_algebra | 1 | **−0.64** | −2.34 | −1.60 | −11.59 | A | C | 0 |
| abstract_algebra | 2 | −7.91 | −9.73 | −4.20 | **−3.01** | D | D | 1 |
| abstract_algebra | 3 | −16.66 | −3.81 | −4.97 | **−0.03** | D | B | 0 |
| abstract_algebra | 4 | −7.74 | **−1.76** | −3.91 | −9.82 | B | B | 1 |

Free-text generation and our old A/B/C/D parser play no part in MMLU scoring. **MMLU scoring is reliable.**

## Generative tasks: raw output vs Harness-extracted answer

### GSM8K (`strict-match` / `flexible-extract`)

| Doc | Gold | Output tokens | End of raw output | strict | flexible | Assessment |
|---:|---|---:|---|---|---|---|
| 0 | 18 | 145 | "…Janet makes \(\boxed{18}\) dollars every day…" | `[invalid]` → 0 | 18 → 1 | Correct answer, no `####` line, so strict fails: **format/scoring** |
| 1 | 3 | 135 | "…needed is \(\boxed{3}\)." | `[invalid]` → 0 | 3 → 1 | **Format/scoring** |
| 2 | 70000 | 256 (limit) | "…\$325,000 − \$80,000 = \$245,000" | `[invalid]` → 0 | $245,000 → 0 | **Truncated**. The visible reasoning is already wrong: the 150% increase is applied to $130,000 instead of the $80,000 purchase price. |
| 3 | 540 | 212 | "…in a week is \(\boxed{540}\)." | `[invalid]` → 0 | 540 → 1 | **Format/scoring** |
| 4 | 20 | 256 (limit) | "…= 20 cups\n\]\n\nTherefore, Wendi needs to give her" | `[invalid]` → 0 | 20 → 1 | **Truncated** before the final sentence. flexible-extract took the last number (20), which happens to be the answer. |

The strict filter needs `#### N`. Qwen never produced it, even though all five few-shot answers end that way.
**strict-match = 0/5 measures answer format, not arithmetic.**

### MATH algebra (`exact_match` / `math_verify`)

| Doc | Gold | Output tokens | End of raw output | exact_match | math_verify | Assessment |
|---:|---|---:|---|---:|---:|---|
| 0 | 2 | 256 (limit) | "…These values, \( x = -3 \) and \( x = 2 \)," | 0 | 0 | **Truncated** before the conclusion |
| 1 | 10 | 233 | "…is \(\boxed{10}\)." | 0 | 1 | Correct, but no "Final Answer: The final answer is …" sentence: **format/scoring** for exact_match |
| 2 | \dfrac{9}{7} | 256 (limit) | "…f = \frac{23}{7} - 2n - 1 = \frac{2" | 0 | 0 | **Truncated** mid-derivation |
| 3 | i | 256 (limit) | "…i^{-1} = \frac{1}{i} = -i\). Thus,\n \[" | 0 | 0 | **Truncated** mid-derivation |
| 4 | 4 | 217 | "…the value of \(x\) is \(\boxed{4}\)." | 0 | 1 | **Format/scoring** for exact_match |

`exact_match` needs the Minerva final-answer sentence from the few-shot solutions; Qwen ended with `\boxed{}`
instead. `math_verify` scores both complete outputs correctly.

### BBH (`exact_match` after the `get-answer` filter)

| Task | Doc | Gold | Output tokens (limit 1024) | Complete raw output | Extracted |
|---|---:|---|---:|---|---|
| boolean_expressions | 0 | False | 11 | "Sure, let's break it down step by step:" | `[invalid]` |
| boolean_expressions | 1 | True | 11 | "Sure, let's break it down step by step:" | `[invalid]` |
| boolean_expressions | 2 | False | 12 | "Sure, let's break down the expression step by step:" | `[invalid]` |
| boolean_expressions | 3 | False | 11 | "Sure, let's break it down step by step:" | `[invalid]` |
| boolean_expressions | 4 | True | 47 | "To solve the expression … Let's break it down step by step:" | `[invalid]` |
| date_understanding | 0 | (B) | 28 | "Today is Christmas Eve of 1937, which means the current date is December 24, 1937." | `[invalid]` |
| date_understanding | 1 | (A) | 32 | "Given that today's date in the UK format is 02/01/1987, we need to determine the date a month ago." | `[invalid]` |
| date_understanding | 2 | (B) | 39 | "…This means today is January 2, 1963." | `[invalid]` |
| date_understanding | 3 | (E) | 36 | "…which is Tuesday, July 9, 1972." | `[invalid]` |
| date_understanding | 4 | (B) | 26 | "To solve this problem, we need to determine the current date and then find out…" | `[invalid]` |

Each output is one sentence, ending exactly where Qwen would start a new paragraph. The official stop sequence
`\n\n` ends generation there, and the answer cue "the answer is" is never reached.
- These 0/10 scores are **truncation by the official stop sequence**. They are not model errors and not extraction
  errors.
- The few-shot exemplars contain no blank lines; that format suits base models, which copy it.

## Summary

| Task | Official metric (Phase A, n = 5) | Scoring reliable for this model? |
|---|---|---|
| mmlu_high_school_biology | acc 0.80 | **Yes** |
| mmlu_abstract_algebra | acc 0.40 | **Yes** |
| gsm8k | strict-match 0.00 / flexible-extract 0.80 | strict: **no** (format). flexible: mostly, but outputs are truncated at 256 tokens and one score came from a truncated output. |
| minerva_math_algebra | exact_match 0.00 / math_verify 0.40 | exact_match: **no** (format). math_verify: yes when the output is complete, but 3 of 5 hit the 256-token limit. |
| bbh_cot_fewshot_boolean_expressions | exact_match 0.00 | **No.** All outputs cut off by the `\n\n` stop sequence. |
| bbh_cot_fewshot_date_understanding | exact_match 0.00 | **No** (same cause) |

No parser was changed to force a match.
