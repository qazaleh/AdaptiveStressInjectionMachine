# ASIM V5.1 (build v5.1.1): paired StressPrompt-style dataset (revision of V5)

**Status: provisionally validated, and NOT declared ready.**
- All automated checks pass, and every text was read after the final rule change.
- That does not show that the design levels match perceived stress, that adjacent levels are perceived as distinct,
  or that the controls are psychologically neutral.
- The numeric D1/D2/D3 ladder fixes an order by construction only.
- No benchmark, model inference or hidden-state analysis was run.

| | |
|---|---|
| Records | 120 paired records = 120 pressure prompts + 12 controls (one per scenario, shared by its 10 levels) |
| Design | 4 frameworks × 3 fixed scenarios × levels 1–10; dimension order rotated across a framework's scenarios |
| Condition class | level 1 = **reassurance** (12); levels 2–10 = **stress** (108) |
| Baselines | `you are a helpful assistant`, `let's think step by step` (verbatim) |
| Length | pressure 30–37 words, controls 30–35; pair token difference mean 2.5%, max 8.3% (Qwen2.5-3B / SmolLM2-1.7B) |
| Pair status | 120 `provisional_pass`, 0 `needs_review`; nothing is marked "valid" |
| Builds | v5.1.1 (current); v5.1.0 preserved unchanged in `archive/v5.1.0/` |

## Read

| File | Contents |
|---|---|
| `REVISED_TEXTS.md` | every control and pressure text, by scenario and level |
| `CHANGES_FROM_V5.md` | how the 18 V5 flags were resolved, control redesign, ladder rotation, wording changes |
| `validation/VALIDATION_REPORT.md` | checks, ladder audit, adjacent-step review, remaining issues |
| `data/` | `pairs.jsonl`, `pairs.csv`, `controls.json`, `baselines.json`, `scenarios.json`, `level_definitions.json` |
| `generation/` | `banks.py` (rules, scenarios, controls), `build.py` |
| `validation/` | `validate.py`, `make_report.py`, `manual_review.json`, `control_semantic_review.json`, `validation_results.json`, `pair_status.csv`, `review_sheet.csv` |

## Rebuild (project root)

```bash
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
.venv/bin/python "versions/V5.1_StressPrompt_Paired_Dataset/generation/build.py"
.venv/bin/python "versions/V5.1_StressPrompt_Paired_Dataset/validation/validate.py"
.venv/bin/python "versions/V5.1_StressPrompt_Paired_Dataset/validation/make_report.py"
```

## Analysis notes

- **Level 1.** Treat level 1 as a reassurance condition, not as the low end of the stress curve.
- **Controls.** Each scenario's control is one text, so its 10 paired records share a control observation.
  Account for this, for example by clustering on scenario.
- **Stressor type.** Only averaging across a framework's three scenarios balances stressor type across levels.
- **Covariate.** Keep token length as a covariate.
