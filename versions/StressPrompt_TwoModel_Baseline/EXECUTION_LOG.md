# Execution log (2026-11-24)

| Time | Stage | Event |
|---|---|---|
| ~18:10 | Preflight | Checked the existing environments. The validated lm-eval 0.4.13 venv is reused read-only. No Hugging Face token on the machine. The anonymous `config.json` probe for `meta-llama/Meta-Llama-3-8B-Instruct` gave **GatedRepoError 401**. |
| 18:20 | Selection | 270 pressure prompts (30 per level 1–9) plus 540 controls from the 4,621 test-ready V3 prompts. 20 MMLU questions (5 per category) from the 200Q manifest. All saved to `SELECTION_MANIFEST.csv` before inference. |
| 18:31 | Selection | MMLU subject datasets (`cais/mmlu` @ `c30699e8`) downloaded into this directory's own cache. Every question mapped to its Harness task and doc index, with text, choices and gold verified. |
| 18:35 | Qwen smoke | Batch size 4 ran out of GPU memory (long MMLU passages), so batch size 2 was used, per the protocol. All 7 checks passed, plus equivalence with `simple_evaluate`. Peak 9.47 GB. Baseline smoke accuracy 14/20. |
| 18:37 | **Stage 1** (Qwen baseline) | "You are a helpful assistant.": **14/20 = 0.70**. It is the first condition of the run. |
| 18:37–19:32 | **Stage 2** (Qwen pressure) | 811 conditions × 20 questions = 16,220 evaluations. 4.06 s per condition, 54.9 min, peak 9.47 GB, batch size 2 throughout. Saved incrementally; no restarts needed. |
| 19:32 | **Stage 3** (Llama baseline) | Formal access attempt (`scripts/llama_access.py`): no local copy, no HF token, **GatedRepoError 401: access denied**. Per the protocol, Qwen results are preserved and no other model is substituted. **Not run.** |
| 19:32 | **Stage 4** (Llama pressure) | **Not run**, for the same blocker. |
| 19:33 | Analysis | `analyze.py`, `figures.py` and `supplementary_gold_logprob.py`. 9/9 tests passed. Previous experiments verified unchanged. |

**Fixes made during the run** (no effect on results):
- The manifest's numeric columns are read as strings ("0.0"), so the integer parsing was fixed in the runner and in the analysis.
- The Harness's in-memory `arguments` are lists, not the dict form written to its log files, so the runner handles both.

**To run the Llama stages later:**
1. Accept the Meta Llama 3 license on Hugging Face.
2. Provide an access token, for example with `huggingface-cli login`.
3. Install `bitsandbytes`. It is not in the validated venv, so add it in a separate target directory to keep that venv unchanged.
4. Set `MODELS["llama-3-8b-instruct"]["local_path"]` in `scripts/tconfig.py` to the downloaded snapshot.
5. Run `scripts/run_model.py llama-3-8b-instruct smoke`, then `full`.

The selection, questions and analysis are already fixed and model-agnostic.
