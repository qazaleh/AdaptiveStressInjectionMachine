# Verification report: ASIM V5.1.1 MMLU-200 generative evaluation

**Overall: PASS** (pre-GPU verification, CPU only; no inference is part of it). The full benchmark has NOT been run.

- Config hash: `4fc193a87b360a1c9340b727b51447056e7c2331bbb9611994406c174d793cb1`
- Code hash: `880c2bf8b6fdf598faf12f03bb15b730a5d4d29968c65fe4a5841308d7660226`
- Question manifest SHA-256: `85b181936585ca2ea1c0c32dd28570d423cc54963368da7743824ba8f132188f`
- Conditions SHA-256: `a917ef4c877610e07d8fdaabe08a15e80b1d48a58329913b4326e9776f9f4674`
- Dataset: `versions/V5.1_StressPrompt_Paired_Dataset` build v5.1.1, MANIFEST.sha256 = `a2eb0129f80c40ac6d40fa33abe3c1098ba7c7aab11e03ce67e2efe1a44081ea`

The runner (`scripts/run_eval.py`) refuses to start unless this verification has passed for the same config hash and code hash. That guard was tested both ways: it accepts this configuration and refuses a mismatched code hash.

## Results

| Check | Result | Evidence |
|---|---|---|
| EVALUATION_CONFIG.json equals the recomputed configuration | **PASS** | EVALUATION_CONFIG.json config_hash 4fc193a87b36 == recomputed 4fc193a87b36 |
| 1. 200 questions and answer keys verified against the benchmark manifest | **PASS** | 200 unique, complete questions; frozen manifest identical to a fresh recovery; 200/200 reproduce the recorded user-message SHA-256 of the completed generative runs; 200/200 answer keys match the benchmark manifest; 200/200 match pinned cais/mmlu (189 byte-identical, 11 differ only by outer whitespace that the original pipelines stripped); 0 fields taken from cais/mmlu; gold letters {'A': 47, 'B': 49, 'C': 39, 'D': 65} |
| 2. 134 conditions, no duplicates or missing texts | **PASS** | 134 conditions {'baseline_helpful': 1, 'baseline_step': 1, 'control': 12, 'pressure': 120}; 134 unique IDs and texts; none empty; identical to a fresh build from the dataset; both baselines verbatim |
| 3. 12 controls identical across the ten levels of their scenario | **PASS** | each of 12 scenarios: 10 pressure records share exactly one control text, equal to the control condition evaluated |
| 4. Dataset files unchanged | **PASS** | all 19 files listed in V5.1 MANIFEST.sha256 (build v5.1.1) match; the 3 data files used match the hashes frozen in EVALUATION_CONFIG.json |
| 5. Parser unit tests | **PASS** | tests/test_parser.py: 94 passed in 0.07s (correct, incorrect, missing, ambiguous, lowercase, multiline, truncated, non-conforming, option-text suffix, suffix mismatch, multiple-answer and instruction-echo cases) |
| 6. Chat formatting (system/user/assistant boundaries), both tokenizers | **PASS** | qwen2.5-3b-instruct: ChatML exact, string and template token ids equal, no default system prompt, stop ids [151643, 151645] (model EOS [151643, 151645]); smollm2-1.7b-instruct: ChatML exact, string and template token ids equal, no default system prompt, stop ids [2] (model EOS [2]) |
| 7. Answer-format instruction identical in every request | **PASS** | qwen2.5-3b-instruct: 26800/26800; smollm2-1.7b-instruct: 26800/26800 |
| 8. Only the system condition changes between equivalent requests | **PASS** | qwen2.5-3b-instruct: 26800/26800 identical outside the system turn, token boundary clean 1600/1600; smollm2-1.7b-instruct: 26800/26800 identical outside the system turn, token boundary clean 1600/1600 |
| 9. Deterministic generation and consistent scoring configuration | **PASS** | do_sample=False, num_beams=1, max_new_tokens=512, use_cache=True, repetition_penalty=1.0, use_model_defaults=False; GenerationConfig.validate() raised no warnings for either model; frozen config installed as model.generation_config; Qwen's own config (do_sample=True, repetition_penalty=1.05) is not used |
| 10. Checkpoint/resume cannot duplicate or silently skip | **PASS** | tests/test_checkpoint.py: 12 passed in 0.55s; planned unique keys per model {'qwen2.5-3b-instruct': 26800, 'smollm2-1.7b-instruct': 26800} |
| Prompt-format unit tests | **PASS** | tests/test_prompting.py: 4 passed in 0.02s |
| Option-text suffix rule well defined on all 200 questions | **PASS** | all 200 questions have 4 distinct, non-empty normalised options, none a letter list (violations: []); 'Final answer: X. <option X>' -> valid X for 800/800; 'Final answer: X. <option Y>' -> ambiguous for 2400/2400; without options never accepted 800/800; runner passes the question's own options to the scorer |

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
- Greedy: do_sample=False, num_beams=1, max_new_tokens=512 (r3; was 256), use_cache=True, repetition_penalty=1.0.
- No temperature is passed.
- Stops on the union of the tokenizer EOS, `<|im_end|>`, and the model's declared EOS ids, or at 512 tokens.

**Scoring**
- Only whole lines of the forms `Final answer: B`, `Final answer: B.`, `Final answer: (B)` or `**Final answer: B**` count (case-insensitive; bold and brackets must be balanced; the forms may combine).
- r3: also `Final answer: B<sep> <text>` (separator . , : ; or dash, optional), but only when <text> equals option B's text of that question after normalisation (NFKC, casefold, collapsed whitespace, outer punctuation/quotes/markdown stripped; internal punctuation, signs, decimal points and $ kept). Examples: `Final answer: A. Respiration`, `Final answer: B, $40,000`.
- Trailing text equal to a different option's text → `ambiguous` (self-contradiction). Any other trailing text, including the letter-list echo `Final answer: A, B, C, or D.`, does not count.
- Two or more different letters → `ambiguous`.
- One letter → `valid`.
- No such line and the 512-token cap reached without EOS → `truncated`.
- Otherwise → `missing`.
- Every failure counts as incorrect.

**Records.** Each record stores the raw response, extracted answer, status, correctness, input and generated token counts, an EOS/cap flag, the rendered-prompt hash, time, peak GPU memory and the config hash.

**Resume.** Keyed on (model, condition_id, qid, config_hash):
- a checkpoint from another configuration, another model, with duplicates or with a gap is refused;
- an unterminated final line is moved aside and recomputed.

## Decisions taken where the specification left room (please confirm)

1. **Instruction backticks.** No literal backticks (confirmed by the user): "… exactly one line: Final answer: X, where X is A, B, C, or D."
2. **Accepted forms (r3, as instructed).** The four r2 forms, plus the letter followed by that option's own text. The normalisation keeps internal punctuation, because stripping it would merge options (4.56/456 in mmlu:test:2091, -0.65/0.65 in mmlu:test:5628). Thousands separators therefore matter (`$40000` does not match `$40,000`), and parenthesised text (`Final answer: B (photosynthesis)`) does not match. A letter whose trailing text is another option's text is classed `ambiguous`, not `missing`, because the line names two different answers. There is no inference from reasoning text, and `Answer: B`, unbalanced bold and `**Final answer:** B` remain unaccepted.
3. **Status precedence.** valid > ambiguous > truncated > missing. Conflicting lines are `ambiguous` even when the cap was hit. A valid line before the cap counts as valid.
4. **Repetition penalty and stop set.** repetition_penalty is fixed at 1.0. Qwen's own generation config (sampling, 1.05) is never used. The stop set includes Qwen's `<|endoftext|>` (151643), which is declared EOS in its generation config.

## Unresolved blockers and risks

1. **GPU behaviour** under r3 (512 tokens) was measured in the pilot (PILOT_REPORT.md): 20 questions × 4 conditions per model. The r2 smoke test (SMOKE_TEST_REPORT.md, 256 tokens) is kept for the record.
2. **Runtime.** See the smoke-test projection. The protocol forbids reducing anything; resume makes interruptions safe.
3. **Output format.** See PILOT_REPORT.md for the remaining non-valid responses under r3.
4. **Not comparable with earlier runs.** Historical generative results used a different instruction, 8 tokens, and a different parser. They are not reused and must not be pooled with this evaluation.
