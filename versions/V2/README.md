# ASIM V2 — StressPrompt-method prompts, human validation, V1 reuse (2026-11-21)

No GPU inference was run for V2. No human ratings exist yet. V1 is untouched (`sha256sum -c ../V1/project_core.sha256`).

| Path | Content |
|---|---|
| `research/STRESSPROMPT_METHOD_RECONSTRUCTION.md` | what StressPrompt documents, what it does not, inconsistencies, V2 decisions/deviations |
| `prompts/stressprompt_v2_candidates.yaml` | 100 candidate prompts (25 per theory), `intended_level` = author target, NOT validated |
| `audit/audit_report.{md,json}` | automatic audit (lint, duplicates, overlap, confounds, coverage) |
| `validation/RATING_PROTOCOL.md` | blinded human-rating + expert-review protocol, calibration, pre-registered exclusions/criteria |
| `validation/rating_sheets/`, `expert_sheets/`, `keys/` | generated sheets (24 raters x 2 studies, 3 judges); keys must be held by a non-administrator |
| `validation/ratings_collected/` | (empty) filled sheets go here; `measured_ratings.csv` is produced only from these |
| `plans/REUSE_AND_FOLLOWUP_PLAN.md`, `plans/cache_reuse_check.json` | V1 reuse inventory, verified cache hits, minimal follow-up, controller audit |
| `tools/` | `audit.py`, `make_rating_sheets.py`, `analyze_ratings.py`, `cache_reuse_check.py` (CPU only) |
| `tests/` | `pytest versions/V2/tests` (6 tests; synthetic ratings only inside tmp dirs) |

Workflow: collect Study 1 (+ experts) -> `tools/analyze_ratings.py --study study1 --experts --select-subset 2`
-> Stage-1 GPU run (~35 min, 40,320 new forced-choice calls/model) -> gate.
