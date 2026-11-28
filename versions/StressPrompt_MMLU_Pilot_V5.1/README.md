# ASIM V5.1 MMLU pilot: configuration (NOT RUN)

Configuration only. No model has been run.

## Files

| File | Contents |
|---|---|
| `PILOT_CONFIG.json` | the one settings object every condition uses, with the source of each setting; dataset and file hashes; the exact `simple_evaluate` call |
| `conditions.jsonl` | the 134 conditions in run order: `BASE-HELPFUL`, `BASE-STEP`, 12 controls, 120 pressure prompts (V5.1 build v5.1.1) |
| `question_map.csv`, `harness_samples.json` | the fixed MMLU-200 items mapped to lm-eval tasks and per-subject document indices |
| `PROTOCOL_COMPARISON.md` | paper vs previous ASIM MMLU runs vs this pilot |
| `VERIFICATION.json` | static checks: settings identity, render check, dataset availability |
| `scripts/` | `build_pilot_config.py` (deterministic), `verify_config.py` (tokenizers only, no weights), `env.sh` |
| `.hf_home/` | offline caches; seeded from a copy of `StressPrompt_TwoModel_Baseline/.hf_home` (19 subjects) |

## Rebuild and verify

```bash
cd <project root>
source versions/StressPrompt_MMLU_Pilot_V5.1/scripts/env.sh
$PY versions/StressPrompt_MMLU_Pilot_V5.1/scripts/build_pilot_config.py
$PY versions/StressPrompt_MMLU_Pilot_V5.1/scripts/verify_config.py
```

## Before any run

1. Fetch the 33 missing `cais/mmlu` subject configs at revision c30699e into `.hf_home`. This needs network
   access and your approval.
2. Rerun `verify_config.py` until all three checks pass on all 200 items.
3. Run a one-condition smoke test per model: memory under 10.5 GB, and log-likelihoods identical between
   `simple_evaluate` and the runner.
