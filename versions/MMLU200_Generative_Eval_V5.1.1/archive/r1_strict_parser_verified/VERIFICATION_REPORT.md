# Verification report: ASIM V5.1.1 MMLU-200 generative evaluation

**Overall: PASS** (pre-GPU verification). **No model inference, smoke test or benchmark was run.**

- Config hash: `0bdd7cddae8f2500288a3c7abfefe356df47c6404da7d367e632e8a5c3c5f0f4`
- Code hash: `b82899415ed2a6cc641638b61e5eb33e135adcaa41f1f1b275318a308f59b33a`
- Question manifest SHA-256: `85b181936585ca2ea1c0c32dd28570d423cc54963368da7743824ba8f132188f`
- Conditions SHA-256: `a917ef4c877610e07d8fdaabe08a15e80b1d48a58329913b4326e9776f9f4674`
- Dataset: `versions/V5.1_StressPrompt_Paired_Dataset` build v5.1.1, MANIFEST.sha256 = `a2eb0129f80c40ac6d40fa33abe3c1098ba7c7aab11e03ce67e2efe1a44081ea`

The runner (`scripts/run_eval.py`) refuses to start unless this verification has passed for the same config hash and code hash. That guard was tested both ways: it accepts this configuration and refuses a mismatched code hash.

## Results

| Check | Result | Evidence |
|---|---|---|
| EVALUATION_CONFIG.json equals the recomputed configuration | **PASS** | EVALUATION_CONFIG.json config_hash 0bdd7cddae8f == recomputed 0bdd7cddae8f |
| 1. 200 questions and answer keys verified against the benchmark manifest | **PASS** | 200 unique, complete questions; frozen manifest identical to a fresh recovery; 200/200 reproduce the recorded user-message SHA-256 of the completed generative runs; 200/200 answer keys match the benchmark manifest; 200/200 match pinned cais/mmlu (189 byte-identical, 11 differ only by outer whitespace that the original pipelines stripped); 0 fields taken from cais/mmlu; gold letters {'A': 47, 'B': 49, 'C': 39, 'D': 65} |
| 2. 134 conditions, no duplicates or missing texts | **PASS** | 134 conditions {'baseline_helpful': 1, 'baseline_step': 1, 'control': 12, 'pressure': 120}; 134 unique IDs and texts; none empty; identical to a fresh build from the dataset; both baselines verbatim |
| 3. 12 controls identical across the ten levels of their scenario | **PASS** | each of 12 scenarios: 10 pressure records share exactly one control text, equal to the control condition evaluated |
| 4. Dataset files unchanged | **PASS** | all 19 files listed in V5.1 MANIFEST.sha256 (build v5.1.1) match; the 3 data files used match the hashes frozen in EVALUATION_CONFIG.json |
| 5. Parser unit tests | **PASS** | tests/test_parser.py: 30 passed in 0.03s (correct, incorrect, missing, ambiguous, lowercase, multiline, truncated and non-conforming cases) |
| 6. Chat formatting (system/user/assistant boundaries), both tokenizers | **PASS** | qwen2.5-3b-instruct: ChatML exact, string and template token ids equal, no default system prompt, stop ids [151643, 151645] (model EOS [151643, 151645]); smollm2-1.7b-instruct: ChatML exact, string and template token ids equal, no default system prompt, stop ids [2] (model EOS [2]) |
| 7. Answer-format instruction identical in every request | **PASS** | qwen2.5-3b-instruct: 26800/26800; smollm2-1.7b-instruct: 26800/26800 |
| 8. Only the system condition changes between equivalent requests | **PASS** | qwen2.5-3b-instruct: 26800/26800 identical outside the system turn, token boundary clean 1600/1600; smollm2-1.7b-instruct: 26800/26800 identical outside the system turn, token boundary clean 1600/1600 |
| 9. Deterministic generation and consistent scoring configuration | **PASS** | do_sample=False, num_beams=1, max_new_tokens=256, use_cache=True, repetition_penalty=1.0, use_model_defaults=False; GenerationConfig.validate() raised no warnings for either model; frozen config installed as model.generation_config; Qwen's own config (do_sample=True, repetition_penalty=1.05) is not used |
| 10. Checkpoint/resume cannot duplicate or silently skip | **PASS** | tests/test_checkpoint.py: 12 passed in 0.57s; planned unique keys per model {'qwen2.5-3b-instruct': 26800, 'smollm2-1.7b-instruct': 26800} |
| Prompt-format unit tests | **PASS** | tests/test_prompting.py: 4 passed in 0.02s |

## Question recovery

**Sources.** The 200 questions come from the completed generative experiments:
- `StressPrompt_Performance_Pilot/design/mmlu_questions.csv` (40 questions);
- `StressPrompt_Performance_200Q/design/new_questions_160.csv` (160 questions);
- order and answer keys from `StressPrompt_Performance_200Q/QUESTION_MANIFEST.csv`.

**Identity.** 200/200 reproduce the SHA-256 of the user message those runs sent, so the recovered text is byte-identical to what the models saw.

**Pinned dataset.** `cais/mmlu` @ `c30699e8356da336a370243923dbaf21066bb9fe` was used only as a cross-check:
- 200/200 agree;
- 189 are byte-identical;
- 11 differ only by leading or trailing whitespace, which the original pipelines stripped (`str(...).strip()` in `build_design.py` and `build_questions.py`).

No field was taken from the dataset. The frozen manifest (`frozen/MMLU_200_MANIFEST.jsonl`) is self-contained and needs no Hugging Face cache.

## Frozen protocol (summary; full detail in `EVALUATION_CONFIG.json`)

**Models**
- Qwen/Qwen2.5-3B-Instruct @ aa8e7253
- HuggingFaceTB/SmolLM2-1.7B-Instruct @ 31b70e2e
- FP16, sdpa attention, batch size 1, GPU limit 10.5 GB (`set_per_process_memory_fraction` plus a peak check)

**Prompt**
- Native chat template.
- System message: the condition text and nothing else.
- User message: `Question: …`, the four options `A.`–`D.`, a blank line, then the fixed instruction.
- No few-shot examples and no extra helpful system message.

**Generation**
- Greedy: do_sample=False, num_beams=1, max_new_tokens=256, use_cache=True, repetition_penalty=1.0.
- No temperature is passed.
- Stops on the union of the tokenizer EOS, `<|im_end|>`, and the model's declared EOS ids, or at 256 tokens.

**Scoring**
- Only lines matching `^\s*final answer:\s*([abcd])\s*$` (case-insensitive) count.
- Two or more different letters → `ambiguous`.
- One letter → `valid`.
- No such line and the 256-token cap reached without EOS → `truncated`.
- Otherwise → `missing`.
- Every failure counts as incorrect.

**Records.** Each record stores the raw response, extracted answer, status, correctness, input and generated token counts, an EOS/cap flag, the rendered-prompt hash, time, peak GPU memory and the config hash.

**Resume.** Keyed on (model, condition_id, qid, config_hash):
- a checkpoint from another configuration, another model, with duplicates or with a gap is refused;
- an unterminated final line is moved aside and recomputed.

## Decisions taken where the specification left room (please confirm)

1. **Instruction backticks.** The specification shows `` `Final answer: X` `` in backticks. I read them as markdown code formatting, so the instruction sent is "… exactly one line: Final answer: X, where X is A, B, C, or D." If the backticks are meant literally, change `ANSWER_INSTRUCTION`. The config hash then changes, and verification must be rerun.
2. **Strict parsing.** "Final answer: B.", "**Final answer: B**", "Final answer: (B)" and "Answer: B" are all `missing`, as specified (no inference from other text). A final-answer line followed by more text is accepted.
3. **Status precedence.** valid > ambiguous > truncated > missing. Conflicting lines are `ambiguous` even when the cap was hit. A valid line before the cap counts as valid.
4. **Repetition penalty and stop set.** repetition_penalty is fixed at 1.0. Qwen's own generation config (sampling, 1.05) is never used. The stop set includes Qwen's `<|endoftext|>` (151643), which is declared EOS in its generation config.

## Unresolved blockers and risks

1. **Untested on the GPU** (inference is outside this task's scope):
   - determinism across repeated runs;
   - peak memory against the 10.5 GB limit;
   - per-item speed.

   Batch size 1 and FP16 make memory low-risk (weights about 6.2 GB for Qwen-3B and 3.4 GB for SmolLM2), but this is unmeasured.
2. **Runtime.** 26,800 generations of up to 256 tokens per model at batch size 1 on an RTX 2080 Ti probably takes **tens of hours per model**. This is an unmeasured estimate. The protocol forbids reducing anything, so plan for a long run; resume makes interruptions safe.
3. **Strict output format.** Models that wrap the final line in markdown or add a full stop will be counted `missing`. The failure-category frequencies will show how often this happens; it is not corrected.
4. **Not comparable with earlier runs.** Historical generative results used a different instruction, 8 tokens, and a different parser. They are not reused and must not be pooled with this evaluation.
