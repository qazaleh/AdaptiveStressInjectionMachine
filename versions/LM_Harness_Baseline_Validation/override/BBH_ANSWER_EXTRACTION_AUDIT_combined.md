# BBH answer-extraction audit: all 100 baseline examples

**DIAGNOSTIC, NOT A SCORE.**
- The official BBH scorer and its scores are unchanged. Official BBH exact_match: boolean_expressions **0/50**,
  date_understanding **2/50**.
- **These zeros do not show that Qwen cannot solve BBH tasks.** They show that the official extractor accepts only
  the exact lowercase phrase "the answer is X." followed by an exactly matching answer.

**Files:**
- Per example, with the official extraction, gold, raw output, audit reading and flags:
  `BBH_ANSWER_EXTRACTION_AUDIT_phasecombined.csv`.
- Manual reading of flagged and no-answer cases: `MANUAL_REVIEW.csv`.
- Rules: `scripts/bbh_audit.py` (final-line stated answer; date consistency check; conflict flags).

| | boolean_expressions | date_understanding |
|---|---:|---:|
| Official exact_match = 1 | 0 | 2 |
| Audit rule: correct answer stated, rejected by official extractor | 36 | 25 |
| Audit rule: wrong answer stated | 5 | 9 |
| Audit rule: flagged for review | 8 | 7 |
| Audit rule: no answer found in the final line | 1 | 7 |
| **After manual reading of the flagged / no-answer cases:** | | |
| Correct answer stated, format-rejected | **45** | **27** |
| Real reasoning error (wrong option, or no option chosen) | **5** | **15** |
| Ambiguous, still flagged (not counted as correct) | 0 | **5** (docs 3, 16, 20, 23, 31) |
| Truncated (1,024 tokens) | 0 | 1 (doc 12) |

**Why answers were rejected:**
- boolean: "So, the final result (of …) is `X`." The answer comes after "result", not "answer"; LaTeX
  `\(\text{X}\)`, `\boxed{\text{X}}` and backticks also defeat the exact match.
- date: "the correct answer is (B)…", "The correct option is (B)…", or `\boxed{B}`.

**Diagnostic accuracy** (correct answer stated; ambiguous cases excluded; not an official metric):
- boolean_expressions: 45/50.
- date_understanding: 29/50 (2 official + 27 format-rejected), with 5 more ambiguous.
