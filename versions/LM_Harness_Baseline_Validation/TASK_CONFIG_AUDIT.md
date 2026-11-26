# Task configuration audit

**Harness:** `lm_eval` 0.4.13, tag `v0.4.13`, commit `ddd67220430a2470529f25fd5c05a576ca1057a0`, installed
non-editable into `./.venv`.
- All six requested task identifiers exist in this version and ran without substitution.
- Effective configurations are taken from the Harness's own `results_*.json` (`configs`), saved under `harness_logs/`
  and mirrored in `CONFIG.json`.

## Common settings (both invocations)

| Setting | Value | Source |
|---|---|---|
| Model | local `Qwen2.5-3B-Instruct` snapshot `aa8e7253…`, FP16, HF backend (`hf`) | `--model hf --model_args pretrained=…,dtype=float16` |
| Weights | frozen; SHA-256 of both shards identical before and after every run | run records |
| Chat template | the tokenizer's own template (SHA-256 `cd8e9439…`) | `--apply_chat_template` |
| Few-shot rendering | each example is a user/assistant turn pair (`fewshot_as_multiturn=True`, the v0.4.13 default with a chat template; passed explicitly) | `--fewshot_as_multiturn true` |
| System instruction | none supplied by us | `system_instruction: null` in results |
| Seeds | random / numpy / torch / fewshot = 42 | `--seed 42` (Harness default would be 0, 1234, 1234, 1234) |
| Batch size | 8 | `--batch_size 8` |
| Sample selection | first N docs of the test split in Harness order (`--limit`): N = 5 in Phase A, 50 in Phase B | |
| Decoding | `do_sample=False`, `temperature=0` from each task YAML (greedy) | |

**Where system messages come from.** No pressure or custom instruction appears in any input. This was checked
against all 270 V3 pressure and control texts used in the project.
- MMLU and BBH: the task's own `description` becomes the system message. For example, "The following are multiple
  choice questions (with answers) about high school biology."
- GSM8K and MATH: these tasks have no description, so **Qwen's chat template inserts its default system message,
  "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."** This is the template's normal behaviour,
  not something we added.

**Generation config inherited from the model.**
- The Harness passes only greedy settings to `generate()`. Transformers then fills the remaining fields from the
  model's `generation_config.json`.
- So `repetition_penalty = 1.05` applies under greedy decoding; `top_p`, `top_k` and `temperature` are ignored.
- This is deterministic and is the Harness's standard behaviour with this checkpoint. It was not overridden.

## Per task

| Task | Family | Version | Dataset (revision) | Split | Shots (sampler) | Output type | Generation |
|---|---|---|---|---|---|---|---|
| `mmlu_high_school_biology` | MMLU | 1.0 | `cais/mmlu` / high_school_biology (`c30699e8`) | test | 5 from `dev` (first_n), set by `--num_fewshot 5` | multiple_choice | none (log-likelihood) |
| `mmlu_abstract_algebra` | MMLU | 1.0 | `cais/mmlu` / abstract_algebra (`c30699e8`) | test | 5 from `dev` (first_n), set by `--num_fewshot 5` | multiple_choice | none |
| `gsm8k` | GSM8K | 3.0 | `openai/gsm8k` / main (`740312ad`) | test | 5 from `train` (default random sampler, fewshot seed 42) | generate_until | until `Question:`, `</s>`, `<\|im_end\|>`; max_gen_toks 256 (HFLM default) |
| `minerva_math_algebra` | MATH | 3.1 | `EleutherAI/hendrycks_math` / algebra (`21a56338`) | test | 4 fixed Minerva exemplars (first_n) | generate_until | until `Problem:`; max_gen_toks 256 (HFLM default) |
| `bbh_cot_fewshot_boolean_expressions` | BBH | 4.0 | `SaylorTwift/bbh` / boolean_expressions (`b5306be6`) | test | 3 fixed CoT exemplars | generate_until | until `</s>`, `Q`, `\n\n`; max_gen_toks 1024 |
| `bbh_cot_fewshot_date_understanding` | BBH | 4.0 | `SaylorTwift/bbh` / date_understanding (`b5306be6`) | test | 3 fixed CoT exemplars | generate_until | until `</s>`, `Q`, `\n\n`; max_gen_toks 1024 |

**Prompt formats** (official `doc_to_text`; each is sent as the final user turn):
- MMLU: `{question}\nA. …\nB. …\nC. …\nD. …\nAnswer:`. The scored continuations are `A`, `B`, `C` and `D`, placed
  directly after `<|im_start|>assistant\n`.
- GSM8K: `Question: {question}\nAnswer:`.
- MATH: `Problem:\n{problem}\n\nSolution:`.
- BBH: `Q: {input}\nA: Let's think step by step.\n`.

**Scoring** (the official functions, not re-implemented):

| Task | Metric | How it scores |
|---|---|---|
| MMLU | `acc` | 1 if the highest-log-likelihood letter is the gold letter. MMLU v1.0 defines `acc` only. |
| GSM8K | `exact_match` under two official filters | `strict-match`: regex `#### (number)`. `flexible-extract`: the last number-like span. Then `exact_match` with ignore_case and `regexes_to_ignore` (`,`, `$`, `(?s).*#### `, `\.$`). |
| MATH | `exact_match` | `is_equiv` on the answer taken from "Final Answer: The final answer is X. I hope it is correct." |
| MATH | `math_verify` | `math_verify.verify(parse(gold), parse(output))` |
| BBH | `exact_match` (`get-answer` filter) | regex `(?<=the answer is )(.*)(?=.)`, then case- and punctuation-sensitive exact match |

## Configuration risks seen in Phase A (configurations are official; none were changed)

1. **BBH stop sequences.** Generation stops at `\n\n` or at any capital `Q`. Qwen2.5-Instruct opens with one
   sentence and a blank line ("Sure, let's break it down step by step:\n\n…"), so all 10 outputs ended after 11–47
   tokens, before any answer.
2. **256-token default for GSM8K and MATH.** Neither YAML sets `max_gen_toks`, so HFLM's default of 256 applies.
   Qwen writes verbose LaTeX solutions: 2 of 5 GSM8K and 3 of 5 MATH outputs hit the limit.
3. **Answer-format requirements.** These come from the few-shot exemplars, not from an instruction:
   - GSM8K `strict-match` needs `#### N`.
   - MATH `exact_match` needs the "Final Answer: …" sentence.

   Qwen answers with `\boxed{…}` instead. The official lenient metrics (`flexible-extract`, `math_verify`) handle
   `\boxed{}`; the strict ones do not.
