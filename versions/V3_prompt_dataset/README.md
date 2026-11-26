# ASIM V3: source-grounded psychological-pressure prompt dataset

**Status: candidate bank, READY FOR HUMAN VALIDATION. Not validated.** Every prompt has
`validation_status: "unvalidated"` and `measured_prompt_pressure_level: null`. Intended levels are construction
targets, not measurements, and nothing here is a replication of the (unreleased) StressPrompt prompts.

| | |
|---|---|
| Accepted pressure prompts | **5,948**: SCT 2,741 · COR 2,050 · JDC 769 · ERI 388; families A 2,976 / B 2,972 |
| Matched controls | **11,896** (neutral-scenario + neutral-wording per prompt, ±10% tokens on both evaluation tokenizers) |
| Generated / rejected | 6,840 / 892 (reasons in `prompts/rejected_prompts.jsonl`) |
| Sources | SAD (MIT), EmpatheticDialogues (CC BY-NC 4.0), Dreaddit (research only); EmoWork restricted, not used |
| Splits (source-scenario level) | train 4,249 · validation 799 · test 900 prompts; no scenario or cluster crosses splits |
| Tests | `pytest versions/V3_prompt_dataset/tests`: 22 of 22 pass on the actual data |
| Human-rating package | 400 stratified items + 20 controls, 20 raters × 4 sessions, blinded (`validation/`) |

## Read first

`QUALITY_REPORT.md` covers the numbers, deficits, spot checks and limitations. `PROMPT_GENERATION_METHOD.md` covers the
method and the model-assistance log. `DATASET_SOURCES.md` covers provenance, licences and exclusions.
`validation/human_rating_protocol.md` covers the rating study.

## Layout

```
prompts/pressure_prompts.jsonl|.csv   accepted bank (required fields + provenance, mechanism, checks)
prompts/controls.jsonl                2 matched controls per accepted prompt
prompts/rejected_prompts.jsonl        every rejected candidate with reasons
source_manifest/                      source summary, exclusions, framework mapping table (all confidences)
generation/                           banks, Stage A, mapping, Stage B, build_stats.json, final_gate.json, GENERATION_LOG.md
scripts/                              ingest, pipeline, validate, rating package, rating analysis, final gate
validation/                           protocol, rating sheets, blinding key, assistant spot checks, ratings_collected/ (empty)
tests/                                test_v3.py
```

Large files live on the Data drive at `/media/qazaleh/Data/ASIM_V3_data/`. That includes the raw downloads
(write-protected, hashed), `work/source_scenarios.csv.gz` (the standardised table, which contains source text), and
`work/all_candidates.jsonl.gz`. Mount the drive with `udisksctl mount -b /dev/sda`.

## Rebuild (CPU only, about 3 minutes, deterministic)

```bash
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
.venv/bin/python versions/V3_prompt_dataset/scripts/ingest.py
.venv/bin/python versions/V3_prompt_dataset/scripts/run_pipeline.py
(cd versions/V3_prompt_dataset/scripts && ../../../.venv/bin/python rating_package.py)
.venv/bin/python versions/V3_prompt_dataset/scripts/final_gate.py
.venv/bin/python -m pytest -q -p no:cacheprovider versions/V3_prompt_dataset/tests
```

The pipeline uses the frozen V1 `.venv` read-only (nothing was installed in it). Tokenizer files of Qwen2.5-3B and
SmolLM2-1.7B are loaded without model weights. No LLM inference and no GPU are used. V1 and V2 are untouched, which
`final_gate.py` and the tests verify by checksum.

## Usage constraints

- **Rights:** non-commercial use (EmpatheticDialogues licence); Dreaddit-derived text is research-only. Do not
  publish the exports publicly.
- **Test split:** the test split must not be used for prompt optimisation or controller selection. Use
  `wording_family` for held-out-wording evaluation.
