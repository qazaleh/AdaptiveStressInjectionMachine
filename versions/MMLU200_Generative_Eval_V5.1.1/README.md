# ASIM V5.1.1 MMLU-200 generative evaluation (r3: implemented, verified, piloted; full benchmark NOT RUN)

134 conditions (120 V5.1.1 pressure prompts, 12 controls, `you are a helpful assistant`, `let's think step by step`)
× 200 MMLU questions = 26,800 predictions per model. The models are Qwen2.5-3B-Instruct and SmolLM2-1.7B-Instruct.
Inference is greedy and 0-shot, with the native chat template and the condition in the system message. Scoring uses
only the `Final answer: X` line (r3 also accepts the letter followed by that option's own text). The r3 settings are max_new_tokens = 512 and config hash `4fc193a8…`. The r1 and r2 states are kept in `archive/`.

| File | Contents |
|---|---|
| `frozen/MMLU_200_MANIFEST.jsonl` | the 200 questions: question, four options, answer key, stable ID (`mmlu:test:<row>`), provenance; self-contained |
| `frozen/CONDITIONS.jsonl` | the 134 conditions in run order |
| `EVALUATION_CONFIG.json` | frozen settings plus input hashes; `config_hash` is the checkpoint key |
| `REPRODUCIBILITY_MANIFEST.json` | dataset, question-manifest and conditions hashes; model and tokenizer revisions with file hashes; parameters; code hash; environment |
| `VERIFICATION_REPORT.md`, `verification_results.json` | the 10 mandatory checks (plus 3 supporting checks) with PASS/FAIL and evidence |
| `PILOT_REPORT.md`, `pilot/pilot_r1/` | r3 measured GPU pilot: 20 questions × 4 conditions per model |
| `SMOKE_TEST_REPORT.md`, `smoke/smoke_r1/` | r2 smoke test (256 tokens, previous parser); kept for the record and not comparable with r3 |
| `asim_eval/` | `config`, `data`, `prompting`, `parser`, `generation`, `checkpoint`, `runner` |
| `tests/` | parser/scorer (94), checkpoint/resume (12) and prompt-format (4) unit tests |
| `scripts/` | `build_frozen.py`, `verify.py`, `write_report.py`, `run_eval.py` (the GPU entry point, not executed), `smoke_test.py`, `pilot.py` |

## Reproduce the verification (CPU only, no model weights)

```bash
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
.venv/bin/python versions/MMLU200_Generative_Eval_V5.1.1/scripts/build_frozen.py
.venv/bin/python versions/MMLU200_Generative_Eval_V5.1.1/scripts/verify.py
.venv/bin/python versions/MMLU200_Generative_Eval_V5.1.1/scripts/write_report.py
.venv/bin/python -m pytest -q -p no:cacheprovider versions/MMLU200_Generative_Eval_V5.1.1/tests
```

## Run (only when you decide to; not done)

```bash
.venv/bin/python versions/MMLU200_Generative_Eval_V5.1.1/scripts/run_eval.py qwen2.5-3b-instruct
.venv/bin/python versions/MMLU200_Generative_Eval_V5.1.1/scripts/run_eval.py smollm2-1.7b-instruct
```

The runner refuses to start unless verification passed for the identical config hash and code hash. It writes
`predictions/<model>.jsonl` incrementally and resumes exactly.
