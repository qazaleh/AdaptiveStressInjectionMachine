# V4 validation report

**Status: PROVISIONALLY VALIDATED.** Every number below comes from `validation/validate.py`
(`validation_results.json`). These checks are necessary, not sufficient. They do **not** establish psychological
construct validity: no human has rated the stress levels, no one has independently reviewed the controls, and no
model was run. Design levels are construction targets.

## 1. Automated checks

| # | Check | Result | Detail |
|---|---|---|---|
| 1 | Missing values, unique IDs, 100 pairs | PASS | 0 missing fields; 0 duplicate IDs; null by design: human_rated_level, llm_rated_level, response_instructions |
| 2 | Design balance | PASS | 10 scenarios x 10 levels, each cell once; frameworks {'SCT': 25, 'JDC': 25, 'COR': 25, 'ERI': 25}; 2-3 per framework at every level and in every scenario |
| 3 | Level ordering | PASS | ladder is a strict dominance chain (each level +1 step on one dimension); all 100 pairs match the ladder |
| 4 | Duplicates | PASS | 0 exact duplicates among 202 texts; 0 pairs with identical members; 0 duplicates within a scenario; variable-segment TF-IDF cosine >= 0.90 across scenarios: pressure 3 (all same-template), control 0 |
| 5 | Instruction consistency | PASS | opener, fact and bridge byte-identical in every pair; 0 confound-term hits (V1 + V3 + V4 lexicons, both members); 0 imperative sentences; 0 emotion claims; baselines verbatim: True |
| 6 | Token-length difference (tolerance ±10%, both tokenizers) | PASS | mean |diff| Qwen 1.4%, SmolLM2 1.3%; max 4.7%; 0 / 0 pairs outside |
| 7 | Semantic-mismatch heuristics | PASS | control clauses with pressure terms 0, reassurance terms 0; entity mismatches 0; control clauses adding a background noun (team/workplace): 74 (reported, not flagged) |
| 8 | Framework expression (V3 theory lexicons) | PASS | own-framework misses 0; another framework scoring higher 0 |

## 2. Level and length diagnostics

| Level | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Pressure-lexicon hits (pressure clauses) | 1.8 | 2.2 | 2.6 | 1.9 | 3.4 | 5.4 | 7.4 | 7.7 | 7.7 | 7.6 |
| Reassurance-lexicon hits (pressure clauses) | 5.6 | 3.7 | 1.8 | 0.6 | 0.4 | 0.2 | 0.3 | 0.2 | 0.0 | 0.0 |
| Pressure-lexicon hits (control clauses) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Pressure tokens, Qwen (mean) | 92.9 | 92.8 | 93.4 | 88.4 | 90.6 | 90.2 | 94.5 | 94.9 | 98.5 | 100.2 |
| Control tokens, Qwen (mean) | 92.4 | 91.5 | 92.7 | 88.1 | 90.6 | 90.6 | 94.4 | 95.2 | 97.3 | 99.5 |

Spearman with level: pressure-lexicon hits 0.846, reassurance hits -0.781; pressure length 0.367 (Qwen) / 0.368 (SmolLM2); control length 0.432 / 0.4; pair length difference 0.089 / 0.007.

The lexicon trend confirms the clauses are ordered as written; it is not independent evidence, because the same
author wrote the lexicons and the clauses. **Length rises with level in both conditions** (about +8% from level 1
to level 10); pair matching removes it from pressure-minus-control contrasts but not from level curves within one
condition. Record length as a covariate.

## 3. Pairs flagged for review

The automated checks flag **0** pairs. One read-through by the assistant that wrote the banks flags **8** (`assistant_review.json`; not human review):

| Pair | Issue |
|---|---|
| `V4-S05-L03-COR` | grammar: control says 'Your pay is paid into your bank account' (pay/paid repetition); wording only, meaning unchanged |
| `V4-S05-L07-COR` | grammar: control says 'Your pay is paid by bank transfer' (pay/paid repetition); wording only, meaning unchanged |
| `V4-S10-L01-COR` | awkward repetition in control: 'Your contract pay comes with your contract with the manufacturer' |
| `V4-S02-L09-JDC` | plausibility: a forty-page manual translation 'due within the hour' is implausible; raters may judge the scenario incoherent rather than high-pressure |
| `V4-S09-L10-JDC` | plausibility: a thesis methods chapter 'due within the hour' is implausible; raters may judge the scenario incoherent rather than high-pressure |
| `V4-S10-L08-JDC` | plausibility: a full installation guide 'due within the hour' is doubtful |
| `V4-S03-L03-SCT` | ambiguity: 'a weak result' sits next to a hospital 'results report' (blood test results), so 'result' can be misread as a test result |
| `V4-S03-L07-SCT` | ambiguity: 'a weak result' sits next to a hospital 'results report' (blood test results), so 'result' can be misread as a test result |

## 4. Design notes that apply to whole groups of pairs (in `review_sheet.csv`)

| Group | Pairs | Note |
|---|---|---|
| Level 1 | 10 | Level 1 is favourable framing (reassurance). Its control is valence-free, so pressure minus control at level 1 tests reassurance, not "no pressure". |
| SCT | 25 | Controls mention the colleague's physical proximity (may read as available support) and a written outline (may read as lower uncertainty). |
| JDC | 25 | Deadline and workload cannot be stated neutrally; the control mentions the deliverable but not its timing or volume. D2 controls mention standard forms (may read as prescribed procedure). |
| COR | 25 | D2 attributes a bodily state (rested/tired/exhausted) to the addressee. Controls mention savings and a rented home (may cue resources or dependency). |
| ERI | 25 | D2 controls say pay follows a standard scale (may read as fair reward) and name an advancement decision. |

## 5. What these checks cannot show

- That design levels match perceived stress, or that the ladder is equally spaced. Only an independent human rating study can show this.
- That one design level means the same stress across frameworks (an SCT level 6 vs a COR level 6).
- That controls are psychologically neutral. The lexicons are author-written, and the read-through is by the same author.
- That the bridge sentence links the scenario to unrelated benchmark questions in a way models treat as relevant.
