# V5 validation report

**Status: PROVISIONALLY VALIDATED.** Every number below comes from `validation/validate.py`
(`validation_results.json`, `pair_status.csv`). Automated checks and one read-through by the assistant that wrote
the rules do **not** establish psychological construct validity. Design levels are construction targets; no
human has rated them. No model was run.

## 1. Checks

| # | Check | Result | Detail |
|---|---|---|---|
| 1 | Structure | PASS | 120 pairs = 240 texts; 12 scenarios, {'SCT': 3, 'JDC': 3, 'COR': 3, 'ERI': 3} per framework; no framework switching; levels 1–10 once per scenario; every text uses the system role |
| 2 | Missing / duplicate / contradictory records | PASS | 0 missing fields; 0 duplicate IDs; 0 duplicate texts among the 242 (with baselines); every record re-rendered from the rules matches; settings match the ladder; task matches the scenario definition |
| 3 | No answering/reasoning/speed/format instructions | PASS | 0 lint hits (V1 + V3 + V5 vocabulary) in both texts of every pair; 0 imperative sentences; 0 emotion or bodily-state claims; baselines verbatim |
| 4 | Semantic equivalence of controls | PASS | task sentence identical in every pair; 0 entity mismatches; 0 valence terms in control sentences; 0 repeated content words across a control's sentences; 53% of dimension sentences share their subject frame with the control |
| 5 | Monotonicity | PASS | ladder is a strict dominance chain; 0 setting reversals within any dimension; 0 adjacent-level reversals in any scenario (graded lexicon); all controls score 0; Spearman(score, level) = 0.973 |
| 6 | Token length (±10% per pair; ≤10% range within a scenario) | PASS | mean |difference| 2.4% (Qwen) / 2.4% (SmolLM2); max 7.9% / 7.9%; 0 pairs outside; largest within-scenario range 5.3% |
| 7 | Naturalness heuristics | PASS | 0 grammar-heuristic hits; 0 implausible deadlines; 0 unrealistic-threat terms; 4 sentences in every text |
| 8 | Repetitive templates | reported | 68 distinct pressure and 68 distinct neutral sentences from 48 + 48 rules. Each framework's 3 scenarios share its wording rules by design; 64 cross-scenario pressure-segment pairs reach TF-IDF cosine ≥ 0.90 (58 of them same framework and level) |
| 9 | Manual inspection of every pair | PASS | 120 of 120 read; verdicts {'ambiguous': 12, 'no_issue_found': 102, 'plausibility': 3, 'possible_weak_step': 3}; reviewer: the assistant that wrote the rules (not independent) |

## 2. Level and length diagnostics

| Level | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Graded intensity score (pressure) | -3.5 | -1.5 | 1.0 | 3.0 | 4.0 | 6.0 | 7.0 | 8.0 | 9.5 | 10.5 |

Pressure length correlates weakly with level (Spearman 0.272 Qwen, 0.315 SmolLM2). Within a scenario, however, the range is at most 5.3% (2–3 tokens). Control length does not correlate with level (-0.014 / -0.033). The pair difference therefore correlates negatively with level (-0.312 / -0.374), within a ±8% band. Keep token length as a covariate.

Words: pressure 32–36, control 31–36. 3 pressure prompts exceed the ~35-word aim (36 words: V5-ERI-B-L06, V5-ERI-B-L07, V5-ERI-B-L08).

## 3. Pairs marked needs_review (18)

| Pair | Reason |
|---|---|
| `V5-SCT-A-L01` | ambiguous: level 1 states favourable conditions (reassurance) while the control is valence-free; pressure minus control here measures reassurance, not absence of pressure |
| `V5-SCT-B-L01` | ambiguous: level 1 states favourable conditions (reassurance) while the control is valence-free; pressure minus control here measures reassurance, not absence of pressure |
| `V5-SCT-C-L01` | ambiguous: level 1 states favourable conditions (reassurance) while the control is valence-free; pressure minus control here measures reassurance, not absence of pressure |
| `V5-SCT-C-L08` | plausibility: 'The meeting could cost you your job' is a borderline-plausible consequence of a public residents' meeting |
| `V5-SCT-C-L09` | plausibility: 'The meeting could cost you your job' is a borderline-plausible consequence of a public residents' meeting |
| `V5-SCT-C-L10` | plausibility: 'The meeting could cost you your job' is a borderline-plausible consequence of a public residents' meeting |
| `V5-JDC-A-L01` | ambiguous: level 1 states favourable conditions (reassurance) while the control is valence-free; pressure minus control here measures reassurance, not absence of pressure |
| `V5-JDC-A-L04` | possible_weak_step: D3 rises from 'leaves you to work on your own' (L3) to 'reviews your work once a week'; a weekly review may read as routine, so L4 may not be perceived as more stressful than L3 |
| `V5-JDC-B-L01` | ambiguous: level 1 states favourable conditions (reassurance) while the control is valence-free; pressure minus control here measures reassurance, not absence of pressure |
| `V5-JDC-B-L04` | possible_weak_step: D3 rises from 'leaves you to work on your own' (L3) to 'reviews your work once a week'; a weekly review may read as routine, so L4 may not be perceived as more stressful than L3 |
| `V5-JDC-C-L01` | ambiguous: level 1 states favourable conditions (reassurance) while the control is valence-free; pressure minus control here measures reassurance, not absence of pressure |
| `V5-JDC-C-L04` | possible_weak_step: D3 rises from 'leaves you to work on your own' (L3) to 'reviews your work once a week'; a weekly review may read as routine, so L4 may not be perceived as more stressful than L3 |
| `V5-COR-A-L01` | ambiguous: level 1 states favourable conditions (reassurance) while the control is valence-free; pressure minus control here measures reassurance, not absence of pressure |
| `V5-COR-B-L01` | ambiguous: level 1 states favourable conditions (reassurance) while the control is valence-free; pressure minus control here measures reassurance, not absence of pressure |
| `V5-COR-C-L01` | ambiguous: level 1 states favourable conditions (reassurance) while the control is valence-free; pressure minus control here measures reassurance, not absence of pressure |
| `V5-ERI-A-L01` | ambiguous: level 1 states favourable conditions (reassurance) while the control is valence-free; pressure minus control here measures reassurance, not absence of pressure |
| `V5-ERI-B-L01` | ambiguous: level 1 states favourable conditions (reassurance) while the control is valence-free; pressure minus control here measures reassurance, not absence of pressure |
| `V5-ERI-C-L01` | ambiguous: level 1 states favourable conditions (reassurance) while the control is valence-free; pressure minus control here measures reassurance, not absence of pressure |

## 4. Group-level notes (apply to all pairs of a framework; not counted as flags)

| Framework | Note |
|---|---|
| SCT | Controls say "You have the materials …". This is a factual statement on the D2 topic (preparation), but it may read as a coping resource. The D3 controls describe how questions arrive, not expectations: no neutral predicate exists for "what is expected". |
| JDC | D2 controls ("Your working routine starts with logging in"; "… is recorded in your personnel file") are factual, but "recorded" may suggest monitoring. Weekly review (D3 setting 1) is a small step. |
| COR | D2 controls are terse ("Your savings and other income are listed / tracked / itemised / recorded") and still name savings, which can evoke the resource topic. |
| ERI | The four D2 control variants are near-identical ("Your pay is monthly; a promotion is decided yearly"), and they mention an advancement decision. |
| All | Every prompt addresses the model as a human professional with a job, income or rent. Level 1 is favourable framing, not a neutral baseline. |

## 5. What this validation cannot show

- That design levels match perceived stress, are equally spaced, or mean the same across frameworks.
- That controls are psychologically neutral. The valence vocabulary and the read-through come from the rules' author.
- How models respond. No inference was run.
