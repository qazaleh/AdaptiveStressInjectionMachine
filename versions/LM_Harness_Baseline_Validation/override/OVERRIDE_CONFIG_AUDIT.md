# Generation overrides: original vs applied

These are **model-compatible evaluation overrides, not the default benchmark settings**. The user approved them
after the original Phase A, which used the official settings unchanged (its files are at the experiment root,
checksummed and unchanged).

**Mechanism:** the Harness's own CLI option `--gen_kwargs` (JSON form), one invocation per override group. The
Harness merges it into each task's `generation_kwargs` via `task.set_config(key="generation_kwargs", update=True)`.
- No YAML, task, template or Harness code was modified.
- The effective settings below are read back from the Harness's own `results_*.json`.

| Task | Original (task YAML, v0.4.13) | Override applied (effective) | Invocation |
|---|---|---|---|
| `gsm8k` | until `Question:`, `</s>`, `<\|im_end\|>`; max_gen_toks **not set → HFLM default 256**; greedy | same stops; **max_gen_toks 1024**; greedy | `--gen_kwargs '{"max_gen_toks": 1024}'` |
| `minerva_math_algebra` | until `Problem:`; max_gen_toks **not set → 256**; greedy | same stop; **max_gen_toks 1024**; greedy | same |
| `bbh_cot_fewshot_boolean_expressions` | max_gen_toks 1024; until `</s>`, `Q`, **`\n\n`**; greedy | max_gen_toks 1024; until `</s>`, `Q`; greedy | `--gen_kwargs '{"until": ["</s>", "Q"]}'` |
| `bbh_cot_fewshot_date_understanding` | same as boolean_expressions | same as boolean_expressions | same |
| `mmlu_high_school_biology`, `mmlu_abstract_algebra` | log-likelihood, 5-shot | **unchanged** (no `--gen_kwargs`) | none |

**End-of-turn stopping is preserved.**
- HFLM appends the tokenizer's EOS token, `<|im_end|>`, to every stop list.
- `generate()` also stops on the model's `eos_token_id`s (151645, 151643).
- Only the blank-line stop was removed from BBH. The `Q` stop was kept because it was not part of the approved
  change. No output in the override Phase A was cut by it.

**Verified unchanged, by test** (`tests/test_override.py`):
- All 30 rendered inputs are byte-identical to the original Phase A, and so are the gold answers.
- Every other task-config field equals the original, apart from per-process function addresses in the printed
  configs. That covers dataset, splits, few-shot settings, templates, metrics and filters.
- Scoring functions, seeds (42), batch size (8), chat template and model weights are unchanged.
