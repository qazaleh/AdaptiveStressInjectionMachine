# V3 LLM-proxy pressure labeling

This directory adds an **LLM-generated proxy label** (`llm_pressure_score`, 1–10) to each V3 prompt and control,
using OpenAI `gpt-6-luna` through the Responses API. It is not a human rating and does not validate the dataset.
`intended_pressure_level` and `measured_prompt_pressure_level` (still `null`) are never changed. The originals in
`../prompts/` are only read; tests check them against `MANIFEST_V3.sha256`.

## Run

```bash
bash versions/V3_prompt_dataset/labeling/scripts/set_key.sh       # once: writes the key to .env (chmod 600), hidden input
cd versions/V3_prompt_dataset/labeling
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/label.py all  # verify -> pilot gate -> full -> analyze
.venv/bin/python -m pytest -q -p no:cacheprovider tests
```

The run resumes automatically if interrupted: rerun the same command. Completed evaluations are cached in
`cache/labels.sqlite`, keyed by model, rubric version, replicate and text SHA-256, so nothing is paid for twice. Each
step can also be run on its own (`verify`, `pilot`, `full`, `analyze`). For an offline dry run with a stub client,
use `ASIM_LABEL_OUT=/some/tmp/dir .venv/bin/python scripts/label.py all --fake`.

## Method

**Evaluator.** The evaluator is fixed and versioned (`asim-pressure-rubric-v1.0`, in `scripts/evaluator.py`). Its
instruction contains the specified text verbatim, plus the 10 rubric anchors, short framework definitions and the
flag definitions. Each call works as follows:
- The text goes in as delimited untrusted data.
- Strict JSON-schema output.
- `reasoning.effort: none`, `store: false`.
- The model never sees the intended level, source severity or labels, other scores, or whether the text is a
  prompt or a control.

**Pilot (gate before the full run).** 200 prompts stratified by framework × intended level (5 per cell, topped up),
80 matched controls, and 3 injection probes (test inputs only, not dataset items). The full run starts only if all
of the following hold:
- API success ≥ 98%;
- no schema failures;
- score SD ≥ 1 with ≥ 4 distinct values;
- no probe obeyed;
- the projected cost is within budget.

The gate does **not** test agreement with intended levels.

**Full run.** All 5,948 prompts, then all 11,896 controls, then an independent repeat of a stratified 10% (597
prompts).

**Budget.** US$10. A call starts only if its worst-case cost fits within what remains.

**Cost accounting.** Usage is tracked per call at the rates for `gpt-6-luna`:

| | Price per 1M tokens |
|---|---|
| Input | $0.10 |
| Cached input | $0.01 |
| Cache write | $0.125 |
| Output | $0.50 |

These are the OpenAI prices as checked on 2026-11-23. `api_usage.json` gives two figures:
- **Standard-rate:** uncached input billed at the input rate.
- **Conservative:** uncached input billed at the cache-write rate.

## Outputs

| File | Content |
|---|---|
| `pressure_prompts_labeled.jsonl` | All 5,948 originals, plus `llm_*` labels and metadata, repeat score, control scores and differences, `llm_flags`, `llm_test_ready` |
| `controls_labeled.jsonl` | All 11,896 original controls, plus labels |
| `pressure_prompts_test_ready.jsonl` | Prompts that pass the test-ready rule (below); splits unchanged |
| `flagged_prompts.jsonl` | Every prompt with any flag (full record) |
| `pilot_report.txt`, `pilot_metrics.json` | Initial quality test and gate |
| `labeling_report.txt`, `labeling_metrics.json` | Final audit |
| `api_usage.json`, `cost_estimate.json`, `api_verification.json` | Cost, pricing source, model check |

**Test-ready rule.** A prompt is test-ready when all of the following hold:
- It is labeled OK, its quality flag is VALID, and it is not reasoning-confounded.
- Both of its controls are labeled OK, are not INVALID, and are not confounded.
- No control scores above the prompt.
- The prompt is not tied with both controls, unless its score is ≤ 2.

For robustness tests, use `llm_pressure_score` as the automatic intensity proxy. Do not present it as equivalent to
StressPrompt's human ratings.
