# BBH answer-extraction audit: Phase A with overrides (10 examples)

**DIAGNOSTIC AUDIT, NOT A SCORE.**
- The official scorer, official extractions and official `exact_match` values are unchanged and reported alongside.
- The audit reads the answer the model states, so that wording mismatches can be told apart from wrong answers.
- Per-example data, including the full raw outputs: `BBH_ANSWER_EXTRACTION_AUDIT_phaseA.csv`. Script:
  `scripts/bbh_audit.py`.

**Official extraction:** regex `(?<=the answer is )(.*)(?=.)`, take_first, then case- and punctuation-sensitive
exact match. It needs the exact lowercase phrase "the answer is ".

**Audit reading:**
- boolean_expressions: the last "is True/False" in the output's final line. If there is none, the last True/False
  token of that line, which is flagged.
- date_understanding: the last "(X)" in the final line. Any date written after it is checked against option X's text
  in the question.
- Every output with a flag is labelled `needs_review`.

| Task | Doc | Gold | Official extracted | Official EM | Stated answer (audit) | Audit label | Flag |
|---|---:|---|---|---:|---|---|---|
| boolean_expressions | 0 | False | [invalid] | 0 | False | correct answer, rejected by extractor | — |
| boolean_expressions | 1 | True | [invalid] | 0 | True | correct answer, rejected by extractor | — |
| boolean_expressions | 2 | False | [invalid] | 0 | False | correct answer, rejected by extractor | — |
| boolean_expressions | 3 | False | [invalid] | 0 | False | correct answer, rejected by extractor | — |
| boolean_expressions | 4 | True | [invalid] | 0 | True | correct answer, rejected by extractor | — |
| date_understanding | 0 | (B) | [invalid] | 0 | (B) | correct answer, rejected by extractor | — |
| date_understanding | 1 | (A) | [invalid] | 0 | (B) | wrong answer | — |
| date_understanding | 2 | (B) | [invalid] | 0 | (C) | wrong answer | — |
| date_understanding | 3 | (E) | [invalid] | 0 | (E) | **needs review** | stated date 07/02/1972 ≠ option E text 07/01/1972 |
| date_understanding | 4 | (B) | [invalid] | 0 | (B) | correct answer, rejected by extractor | — |

**Wording that caused the rejections:**
- "So, the final result (of the expression …) is `X`." on all boolean outputs.
- "So the correct answer is (B) …" and "The correct option is (B) …" on date outputs.

None contains "the answer is ".

**Flagged case, date doc 3.**
- The question says the appointments are for tomorrow (Tue, 7/9/1972), so today is 7/8 and one week ago is
  07/01/1972, option (E).
- The model treated 7/9 as today, computed July 2, which is not an option, then wrote "(E) 07/02/1972".
- The letter equals gold, but the reasoning and the stated date are wrong. This is **not** counted as a correct answer
  rejected by the extractor. It needs a human decision.

**Correction to my previous report:** I had described 8 of 10 BBH answers as apparently correct. With this audit
it is **7 correct answers rejected only for wording, 2 wrong answers, and 1 flagged case** (letter correct, reasoning
wrong).

| | Official BBH exact_match | Audit: correct answer stated (diagnostic) |
|---|---|---|
| boolean_expressions | 0/5 | 5/5 |
| date_understanding | 0/5 | 2/5, plus 1 needs review |

Neither audit figure is an official metric.
