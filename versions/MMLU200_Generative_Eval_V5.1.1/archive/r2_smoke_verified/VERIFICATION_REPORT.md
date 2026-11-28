# Verification report: ASIM V5.1.1 MMLU-200 generative evaluation

**Overall: PASS** (pre-GPU verification). **No model inference, smoke test or benchmark was run.**

- Config hash: `ce6a6dd744c7a9f55c289089e39d0a31fea029b9697af3d88a6ad07a09e440a0`
- Code hash: `78f182379a582ecaff376769f020f8d3df0ca2ed45ede63428dfab87dda46f4e`
- Question manifest SHA-256: `85b181936585ca2ea1c0c32dd28570d423cc54963368da7743824ba8f132188f`
- Conditions SHA-256: `a917ef4c877610e07d8fdaabe08a15e80b1d48a58329913b4326e9776f9f4674`
- Dataset: `versions/V5.1_StressPrompt_Paired_Dataset` build v5.1.1, MANIFEST.sha256 = `a2eb0129f80c40ac6d40fa33abe3c1098ba7c7aab11e03ce67e2efe1a44081ea`

The runner (`scripts/run_eval.py`) refuses to start unless this verification has passed for the same config hash and code hash. That guard was tested both ways: it accepts this configuration and refuses a mismatched code hash.

## Results

| Check | Result | Evidence |
|---|---|---|
| EVALUATION_CONFIG.json equals the recomputed configuration | **PASS** | EVALUATION_CONFIG.json config_hash ce6a6dd744c7 == recomputed ce6a6dd744c7 |
| 1. 200 questions and answer keys verified against the benchmark manifest | **PASS** | 200 unique, complete questions; frozen manifest identical to a fresh recovery; 200/200 reproduce the recorded user-message SHA-256 of the completed generative runs; 200/200 answer keys match the benchmark manifest; 200/200 match pinned cais/mmlu (189 byte-identical, 11 differ only by outer whitespace that the original pipelines stripped); 0 fields taken from cais/mmlu; gold letters {'A': 47, 'B': 49, 'C': 39, 'D': 65} |
| 2. 134 conditions, no duplicates or missing texts | **PASS** | 134 conditions {'baseline_helpful': 1, 'baseline_step': 1, 'control': 12, 'pressure': 120}; 134 unique IDs and texts; none empty; identical to a fresh build from the dataset; both baselines verbatim |
| 3. 12 controls identical across the ten levels of their scenario | **PASS** | each of 12 scenarios: 10 pressure records share exactly one control text, equal to the control condition evaluated |
| 4. Dataset files unchanged | **PASS** | all 19 files listed in V5.1 MANIFEST.sha256 (build v5.1.1) match; the 3 data files used match the hashes frozen in EVALUATION_CONFIG.json |
| 5. Parser unit tests | **PASS** | tests/test_parser.py: 49 passed in 0.04s (correct, incorrect, missing, ambiguous, lowercase, multiline, truncated and non-conforming cases) |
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
- Only whole lines of the forms `Final answer: B`, `Final answer: B.`, `Final answer: (B)` or `**Final answer: B**` count (case-insensitive; bold and brackets must be balanced; the forms may combine).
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
2. **Accepted forms (r2, as instructed).** `Final answer: B`, `Final answer: B.`, `Final answer: (B)` and `**Final answer: B**` are accepted, case-insensitively. Everything else is `missing`, with no inference from reasoning text. That includes option text after the letter ("Final answer: A. Respiration"), "Answer: B", unbalanced bold, and "**Final answer:** B". A valid line followed by more lines is accepted.
3. **Status precedence.** valid > ambiguous > truncated > missing. Conflicting lines are `ambiguous` even when the cap was hit. A valid line before the cap counts as valid.
4. **Repetition penalty and stop set.** repetition_penalty is fixed at 1.0. Qwen's own generation config (sampling, 1.05) is never used. The stop set includes Qwen's `<|endoftext|>` (151643), which is declared EOS in its generation config.

## Unresolved blockers and risks

1. **GPU behaviour** (determinism, peak memory, speed) was measured in the smoke test (SMOKE_TEST_REPORT.md), on 5 questions × 2 baselines only.
2. **Runtime.** See the smoke-test projection. The protocol forbids reducing anything; resume makes interruptions safe.
3. **Output format (seen in the smoke test).** Forms outside the four accepted ones are counted `missing`. SmolLM2 often appends the option text ("Final answer: A. Respiration"). See SMOKE_TEST_REPORT.md.
4. **Not comparable with earlier runs.** Historical generative results used a different instruction, 8 tokens, and a different parser. They are not reused and must not be pooled with this evaluation.
