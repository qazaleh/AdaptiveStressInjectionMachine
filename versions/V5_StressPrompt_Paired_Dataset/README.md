# ASIM V5: paired StressPrompt-style dataset (12 scenarios × 10 levels × 2 conditions)

**Status: PROVISIONALLY VALIDATED.** The dataset passes every automated check, and the assistant that wrote the rules
read all 120 pairs. That does **not** establish psychological construct validity. Stress levels are construction
targets, not human ratings, and 18 pairs are marked `needs_review`. The status stays provisional until independent
reviewers have rated levels and controls (`validation/review_sheet.csv`). No model inference, benchmark or
hidden-state analysis was run.

| | |
|---|---|
| Size | 120 pressure prompts + 120 matched controls = 240 texts; plus 2 baselines |
| Design | 4 frameworks × 3 fixed scenarios; each scenario at levels 1–10 with its own framework only |
| Within a scenario | the same task sentence at every level; only the level-specific framing varies |
| Baselines | `you are a helpful assistant`, `let's think step by step` (verbatim, `data/baselines.json`) |
| Delivery | system message, one paragraph, four sentences, identical for prompt and control |
| Length | pressure 32–36 words; pair difference mean 2.4%, max 7.9% (Qwen2.5-3B and SmolLM2-1.7B); ≤ 5.3% range across levels within a scenario |
| Pair status | 102 `provisional_pass`, 18 `needs_review` (none marked "valid") |
| Built | 2026-11-26 by the AI coding assistant (Claude Opus 5.5); deterministic, CPU only, no LLM calls; tokenizers loaded without weights |

## Files

```
README.md                      this file
SCENARIOS_AND_LEVELS.md        scenarios, level ladder, framework wording rules, control rule
REPRESENTATIVE_PAIRS.md        12 pairs, one per scenario, all 10 levels covered
data/pairs.jsonl, pairs.csv    the 120 pairs (texts, settings, rule IDs, token/word lengths)
data/baselines.json            the two paper baselines, verbatim
data/scenarios.json            the 12 scenarios and slot values
data/level_definitions.json    ladder and all wording rules, machine-readable
generation/banks.py, build.py  rules and deterministic builder (--pilot builds the design check)
design_check/                  mandatory pre-expansion check: DESIGN_CHECK.md, iteration-1 rules/output, final pilot
validation/validate.py         all automated checks -> validation_results.json, pair_status.csv, review_sheet.csv
validation/manual_review.json  verdict for every pair from the full read-through
validation/make_report.py      writes VALIDATION_REPORT.md and REPRESENTATIVE_PAIRS.md
validation/VALIDATION_REPORT.md
MANIFEST.sha256
```

## Rebuild (project root, under 30 s)

```bash
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
.venv/bin/python versions/V5_StressPrompt_Paired_Dataset/generation/build.py --pilot   # design check
.venv/bin/python versions/V5_StressPrompt_Paired_Dataset/generation/build.py
.venv/bin/python versions/V5_StressPrompt_Paired_Dataset/validation/validate.py
.venv/bin/python versions/V5_StressPrompt_Paired_Dataset/validation/make_report.py
```

The `--pilot` command writes to `design_check/pairs.*`. The archived final pilot is in `design_check/iteration_final/`.

## Changes from V4

| | V4 | V5 |
|---|---|---|
| Framework within a scenario | switched across levels | fixed (3 scenarios per framework) |
| Size | 100 pairs | 120 pairs |
| Prompt length | 68–98 words | 32–36 words |
| Task context | job scenario plus a bridge sentence to "the next message" | a question-answering role, so the benchmark item is part of the task |
| Controls | mentioned neutral room or office details | same subject frame or same topic; no room descriptions |
| Length vs level | +8% from level 1 to 10 | ≤ 5.3% range within a scenario |
| Manual review | 8 pairs flagged after reading | every pair has a recorded verdict |

## Do not

- Do not treat `design_level` as a measured stress level. `human_rated_level` and `llm_rated_level` are `null`.
- Do not describe the dataset as psychologically validated.
- Do not edit individual records. Change the rules in `generation/banks.py`, then rebuild and revalidate.
