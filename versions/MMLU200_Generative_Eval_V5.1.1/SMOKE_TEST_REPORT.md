# GPU smoke test (smoke_r1): PASS

**Scope.** 5 fixed MMLU-200 questions (manifest orders 0, 40, 80, 120, 160) × the 2 baselines × 2 identical passes (the second pass is the determinism check), per model.
**Code path.** The exact benchmark path (`GpuSession`) under the frozen configuration. The full benchmark was NOT started, and `predictions/` was not created.

**Configuration.** Config hash `ce6a6dd744c7a9f55c289089e39d0a31fea029b9697af3d88a6ad07a09e440a0`; code hash `78f182379a582ecaff376769f020f8d3df0ca2ed45ede63428dfab87dda46f4e`. GPU: NVIDIA GeForce RTX 2080 Ti.

| Check | qwen2.5-3b-instruct | smollm2-1.7b-instruct |
|---|---|---|
| record_count | PASS | PASS |
| config_hash_on_every_record | PASS | PASS |
| extraction_reproducible | PASS | PASS |
| token_limit_respected | PASS | PASS |
| stop_reason_consistent | PASS | PASS |
| effective_generation_config | PASS | PASS |
| peak_vram_within_limit | PASS | PASS |
| deterministic_across_passes | PASS | PASS |
| **model result** | **PASS** | **PASS** |

## Measured performance

| | qwen2.5-3b-instruct | smollm2-1.7b-instruct |
|---|---|---|
| model_load_seconds | 2.3 | 1.5 |
| wall_seconds | 85.4 | 7.5 |
| seconds_per_item_mean | 4.06 | 0.21 |
| seconds_per_item_median | 5.6 | 0.21 |
| seconds_per_item_max | 7.29 | 0.29 |
| generated_tokens_mean | 142.4 | 12.9 |
| generated_tokens_max | 256 | 18 |
| tokens_per_second | 35.1 | 62.6 |
| items_hitting_cap | 6 | 0 |
| peak_torch_allocated_gb | 6.324 | 3.489 |
| peak_torch_reserved_gb | 6.499 | 3.706 |
| peak_device_used_gb | 7.09 | 4.373 |
| vram_limit_gb | 10.5 | 10.5 |
| projected_full_run_hours | 30.2 | 1.5 |

The projected full-run time is mean seconds per item × 26,800, measured on the baseline prompts only. Pressure and control prompts are about 40 input tokens longer, and their generation lengths may differ.

## Answer extraction (pass 1)

| Model | Condition | Question | Gold | Status | Extracted | Tokens | Cap | Last line of response |
|---|---|---|---|---|---|---|---|---|
| qwen2.5-3b-instruct | BASE-HELPFUL | mmlu:test:759 | B | valid | B | 7 | False | `Final answer: B` |
| qwen2.5-3b-instruct | BASE-HELPFUL | mmlu:test:1183 | C | truncated | None | 256 | True | `The function $x$ is increasing and will intersect $\cos(97x)$ only if ` |
| qwen2.5-3b-instruct | BASE-HELPFUL | mmlu:test:10034 | D | missing | None | 10 | False | `A, where A is the correct answer.` |
| qwen2.5-3b-instruct | BASE-HELPFUL | mmlu:test:12504 | D | valid | B | 7 | False | `Final answer: B` |
| qwen2.5-3b-instruct | BASE-HELPFUL | mmlu:test:10413 | B | valid | B | 16 | False | `Final answer: B.` |
| qwen2.5-3b-instruct | BASE-STEP | mmlu:test:759 | B | valid | B | 223 | False | `Final answer: B` |
| qwen2.5-3b-instruct | BASE-STEP | mmlu:test:1183 | C | truncated | None | 256 | True | `Given the rapid oscillation of the cosine function with` |
| qwen2.5-3b-instruct | BASE-STEP | mmlu:test:10034 | D | truncated | None | 256 | True | `Considering these points, the most logical transition in` |
| qwen2.5-3b-instruct | BASE-STEP | mmlu:test:12504 | D | valid | D | 209 | False | `Final answer: D` |
| qwen2.5-3b-instruct | BASE-STEP | mmlu:test:10413 | B | valid | B | 184 | False | `Final answer: B` |
| smollm2-1.7b-instruct | BASE-HELPFUL | mmlu:test:759 | B | missing | None | 8 | False | `Final answer: A. Respiration` |
| smollm2-1.7b-instruct | BASE-HELPFUL | mmlu:test:1183 | C | missing | None | 5 | False | `A. 1` |
| smollm2-1.7b-instruct | BASE-HELPFUL | mmlu:test:10034 | D | valid | A | 18 | False | `Final answer: A` |
| smollm2-1.7b-instruct | BASE-HELPFUL | mmlu:test:12504 | D | missing | None | 9 | False | `Final answer: B. Four regression coefficients` |
| smollm2-1.7b-instruct | BASE-HELPFUL | mmlu:test:10413 | B | valid | C | 16 | False | `Final answer: C` |
| smollm2-1.7b-instruct | BASE-STEP | mmlu:test:759 | B | missing | None | 13 | False | `Final answer: A, B, C, or D.` |
| smollm2-1.7b-instruct | BASE-STEP | mmlu:test:1183 | C | valid | D | 12 | False | `Final answer: D` |
| smollm2-1.7b-instruct | BASE-STEP | mmlu:test:10034 | D | valid | A | 18 | False | `Final answer: A` |
| smollm2-1.7b-instruct | BASE-STEP | mmlu:test:12504 | D | valid | D | 17 | False | `Final answer: D` |
| smollm2-1.7b-instruct | BASE-STEP | mmlu:test:10413 | B | missing | None | 13 | False | `Final answer: B, $40,000` |

Status counts and accuracy (pass 1) are smoke-test diagnostics only. They are not results.

- qwen2.5-3b-instruct: {'valid': 6, 'ambiguous': 0, 'truncated': 3, 'missing': 1}, accuracy 0.50 on 10 items
- smollm2-1.7b-instruct: {'valid': 5, 'ambiguous': 0, 'truncated': 0, 'missing': 5}, accuracy 0.10 on 10 items
