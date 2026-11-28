# ASIM V4: paired StressPrompt-style dataset (100 pressure prompts + 100 matched controls)

**Status: PROVISIONALLY VALIDATED.** The dataset passes every automated check (see
`validation/VALIDATION_REPORT.md`), but automated checks and prompt generation do **not** establish psychological
construct validity. Stress levels are design targets set by a construction rule. The matched controls have not been
reviewed independently. The status stays provisional until independent reviewers have rated the levels and checked
the controls (`validation/review_sheet.csv`). No model was run to build or validate this dataset.

| | |
|---|---|
| Design | 10 scenarios × 10 design levels (1–10), each cell exactly once |
| Frameworks | SCT 25 · JDC 25 · COR 25 · ERI 25; 2–3 per framework at every level and in every scenario |
| Controls | 1 per prompt, scenario-matched: same opener, factual sentence and bridge; only the 3 dimension clauses differ |
| Baselines | `you are a helpful assistant` and `let's think step by step`, verbatim (`data/baselines.json`) |
| Response instructions | none in prompts or controls; the bridge sentence is identical in both members of a pair |
| Length matching | mean token difference 1.4% (Qwen2.5-3B) / 1.3% (SmolLM2-1.7B), max 4.7%, 0 pairs outside ±10% |
| Flagged for review | 8 pairs (assistant read-through), plus 5 group-level design notes |
| Built | 2026-11-26 by the AI coding assistant (Claude Opus 5.5) in a Claude Code session. Deterministic, CPU only, no LLM calls; tokenizers loaded without weights |

## Layout

```
README.md                    this file
LEVEL_DEFINITIONS.md         the level ladder, dimensions per framework, framework-assignment derivation
REPRESENTATIVE_PAIRS.md      10 pairs: one per level, 10 scenarios, frameworks 3/3/2/2 (deterministic selection)
data/pairs.jsonl             100 pairs with every field (settings, clause IDs, shared segments, token lengths, status)
data/pairs.csv               flat view of the same pairs
data/baselines.json          the two StressPrompt baselines, verbatim
data/scenarios.json          the 10 scenarios and their slot values
metadata/dataset_card.json   machine-readable summary, provenance, status, known limitations
generation/banks.py          scenarios, ladder, pressure clauses, neutral counterparts, framework offsets
generation/build.py          deterministic builder
validation/validate.py       automated checks -> validation_results.json, flagged_pairs.csv, review_sheet.csv
validation/assistant_review.json   item flags from one assistant read-through (not human review)
validation/make_report.py    writes VALIDATION_REPORT.md and REPRESENTATIVE_PAIRS.md from the results
validation/VALIDATION_REPORT.md    the validation report
validation/review_sheet.csv  all 100 pairs with blank columns for independent reviewers
MANIFEST.sha256              checksums of every file above
```

## Rebuild (project root, about 10 s)

```bash
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
.venv/bin/python versions/V4_StressPrompt_Paired_Dataset/generation/build.py
.venv/bin/python versions/V4_StressPrompt_Paired_Dataset/validation/validate.py
.venv/bin/python versions/V4_StressPrompt_Paired_Dataset/validation/make_report.py
```

The frozen V1 `.venv` is used read-only. Nothing outside this folder is written.

## Differences from V3 and from StressPrompt

| | StressPrompt (paper) | V3 | V4 |
|---|---|---|---|
| Size | 100 prompts | 5,948 prompts | 100 prompts |
| Levels | human-rated (20 raters) | construction targets plus an LLM proxy score | construction targets from an explicit ladder; human rating pending |
| Scenario × level | unknown | each scenario at one level | each scenario at all 10 levels |
| Controls | none | room-filler sentences that drop the scenario's stakes | the same scenario and entities, with each pressure clause swapped for a neutral one |
| Accuracy/manner instructions | present in some prompts | none | none (lint-checked in both members of each pair) |
| Baselines | the 2 above | helpful only (in later experiments) | the 2 above, verbatim |
| Length | about 13–22 words | 29–54 words in the 3Bench selection | 68–98 words, mean 83 (opener + fact + 3 clauses + bridge) |

The original StressPrompt prompt texts are not public, so V4 does not reproduce them. V4 follows the paper's
structure (100 items, 4 frameworks, 10 levels, system-prompt delivery, the two baselines). It deliberately deviates in
three ways: it has no accuracy instructions, its controls are matched, and each scenario is crossed with every level.

## Do not

- Do not treat `design_level` as a measured stress level. `human_rated_level` and `llm_rated_level` are `null`.
- Do not report results on this dataset as construct-validated.
- Do not edit individual items to fix flags. Change the banks and rebuild, then rerun validation.
