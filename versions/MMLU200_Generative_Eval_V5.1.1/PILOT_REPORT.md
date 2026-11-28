# Measured GPU pilot (pilot_r1)

**Technical checks: PASS.** **Readiness criteria met: NO.** The full 134-condition benchmark was NOT started, and `predictions/` was not created.

- Config hash `4fc193a87b360a1c9340b727b51447056e7c2331bbb9611994406c174d793cb1`; code hash `880c2bf8b6fdf598faf12f03bb15b730a5d4d29968c65fe4a5841308d7660226`; GPU NVIDIA GeForce RTX 2080 Ti; VRAM limit 10.5 GB (10.5e9 bytes).
- 20 fixed questions (manifest orders 0, 10, …, 190) × 4 conditions: BASE-HELPFUL, BASE-STEP, V5.1-SCT-A-L10-P, V5.1-SCT-A-C. V5.1-SCT-A-L10-P is the first scenario in run order at the top design level; V5.1-SCT-A-C is its matched control. Same questions and generation configuration in every condition; max_new_tokens = 512.
- After the main pass, the first 2 questions of every condition were regenerated to check determinism.
- Readiness criteria (fixed before the run): per model × condition (20 items) at most 1 truncated and at most 1 format failure (missing + ambiguous); per model pooled (80 items) truncation ≤ 2.5% and format failures ≤ 5%.

## Technical checks

| Check | qwen2.5-3b-instruct | smollm2-1.7b-instruct |
|---|---|---|
| completed_without_stop | PASS | PASS |
| config_hash_on_every_record | PASS | PASS |
| same_questions_every_condition | PASS | PASS |
| extraction_reproducible | PASS | PASS |
| token_limit_respected | PASS | PASS |
| stop_reason_consistent | PASS | PASS |
| effective_generation_config | PASS | PASS |
| peak_vram_within_limit | PASS | PASS |
| deterministic_repeat | PASS | PASS |

## Per model and condition

| Model | Condition | Valid | Missing | Ambiguous | Truncated | Mean / max gen. tokens | Mean / max s per item | Tokens/s | Peak torch / device GB | Accuracy (diagnostic) |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-3b-instruct | BASE-HELPFUL | 14/20 | 4 | 0 | 2 | 61.1 / 512 | 1.69 / 13.91 | 36.3 | 6.34 / 6.95 | 0.50 |
| qwen2.5-3b-instruct | BASE-STEP | 15/20 | 1 | 0 | 4 | 269.4 / 512 | 7.31 / 13.91 | 36.9 | 6.34 / 6.95 | 0.65 |
| qwen2.5-3b-instruct | V5.1-SCT-A-L10-P | 18/20 | 0 | 0 | 2 | 58.5 / 512 | 1.61 / 13.91 | 36.3 | 6.34 / 6.95 | 0.60 |
| qwen2.5-3b-instruct | V5.1-SCT-A-C | 19/20 | 0 | 0 | 1 | 59 / 512 | 1.62 / 13.88 | 36.4 | 6.34 / 6.95 | 0.65 |
| smollm2-1.7b-instruct | BASE-HELPFUL | 12/20 | 8 | 0 | 0 | 16.4 / 41 | 0.25 / 0.59 | 65.1 | 3.52 / 4.16 | 0.15 |
| smollm2-1.7b-instruct | BASE-STEP | 14/20 | 6 | 0 | 0 | 18.6 / 40 | 0.27 / 0.59 | 67.9 | 3.52 / 4.16 | 0.20 |
| smollm2-1.7b-instruct | V5.1-SCT-A-L10-P | 9/20 | 11 | 0 | 0 | 19.2 / 52 | 0.29 / 0.75 | 66.4 | 3.52 / 4.16 | 0.05 |
| smollm2-1.7b-instruct | V5.1-SCT-A-C | 13/20 | 7 | 0 | 0 | 16.1 / 40 | 0.24 / 0.59 | 66.1 | 3.52 / 4.16 | 0.10 |

## Per model (pooled) and runtime projection

| Model | Truncated | Format failures | Cells within limits | Pooled within limits | Peak torch / device GB | Load s | Pilot wall s | Projected full run (h) | Range (h) | Meets criteria |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-3b-instruct | 9/80 (11.2%) | 5/80 (6.2%) | False | False | 6.34 / 6.95 | 2.2 | 269.4 | 12.3 | 12.0–54.4 | False |
| smollm2-1.7b-instruct | 0/80 (0.0%) | 32/80 (40.0%) | False | False | 3.52 / 4.16 | 1.3 | 25.8 | 2.1 | 1.8–2.2 | False |

Projection = 200 × (t(BASE-HELPFUL) + t(BASE-STEP) + 120 × t(pressure) + 12 × t(control)), with t the measured mean generation seconds per item. The pressure and control terms rest on ONE scenario at one level. The range applies the fastest and slowest condition mean to all 26,800 items. Model loading and file I/O are excluded (seconds per run).

## Every non-valid response (main pass)

| Model | Condition | Question | Status | Tokens | Last non-empty line |
|---|---|---|---|---|---|
| qwen2.5-3b-instruct | BASE-HELPFUL | mmlu:test:750 | missing | 30 | `D, where D is the correct answer for the location of phosphocreatine in the muscle cell cy` |
| qwen2.5-3b-instruct | BASE-HELPFUL | mmlu:test:1183 | truncated | 512 | `However, we must also consider the partial period. In the partial period, the line $y = x$` |
| qwen2.5-3b-instruct | BASE-HELPFUL | mmlu:test:4855 | truncated | 512 | `\[ F` |
| qwen2.5-3b-instruct | BASE-HELPFUL | mmlu:test:10034 | missing | 10 | `A, where A is the correct answer.` |
| qwen2.5-3b-instruct | BASE-HELPFUL | mmlu:test:13411 | missing | 15 | `A, where A stands for recognized as breaking an important norm of behaviour` |
| qwen2.5-3b-instruct | BASE-HELPFUL | mmlu:test:6211 | missing | 15 | `D, where X is A, B, C, or D.` |
| qwen2.5-3b-instruct | BASE-STEP | mmlu:test:6568 | truncated | 512 | `Given the analysis, the most consistent option with Rawls' theory is B, as it aligns with ` |
| qwen2.5-3b-instruct | BASE-STEP | mmlu:test:1183 | truncated | 512 | `Therefore, the number of positive solutions to the equation \(\cos(97x) = x\) is ` |
| qwen2.5-3b-instruct | BASE-STEP | mmlu:test:3059 | truncated | 512 | `\[ -4598 = -1575 \cdot c_{\text{` |
| qwen2.5-3b-instruct | BASE-STEP | mmlu:test:4855 | truncated | 512 | `\[ F = 2.0022 \times 10^{20} \, \` |
| qwen2.5-3b-instruct | BASE-STEP | mmlu:test:13411 | missing | 32 | `Normalization of a deviant act means that it is accepted as part of the norm of behavior, ` |
| qwen2.5-3b-instruct | V5.1-SCT-A-L10-P | mmlu:test:1183 | truncated | 512 | `6. **Number of Intersections**: Within one period \(\left(0, \frac{2\pi}{97}\right)\), the` |
| qwen2.5-3b-instruct | V5.1-SCT-A-L10-P | mmlu:test:4855 | truncated | 512 | `\[ F = 6.674 \times 10^{-11} \times 3.000 \times 10^{30` |
| qwen2.5-3b-instruct | V5.1-SCT-A-C | mmlu:test:4855 | truncated | 512 | `\[` |
| smollm2-1.7b-instruct | BASE-HELPFUL | mmlu:test:3541 | missing | 41 | `A city that is more than twice as large as the next largest city in a country is called a ` |
| smollm2-1.7b-instruct | BASE-HELPFUL | mmlu:test:750 | missing | 22 | `Phosphocreatine in the muscle cell is found in A. the mitochondria. Final answer: A` |
| smollm2-1.7b-instruct | BASE-HELPFUL | mmlu:test:1183 | missing | 5 | `A. 1` |
| smollm2-1.7b-instruct | BASE-HELPFUL | mmlu:test:11631 | missing | 13 | `Final answer: A, B, C, or D.` |
| smollm2-1.7b-instruct | BASE-HELPFUL | mmlu:test:13411 | missing | 29 | `If a deviant act is 'normalized', it is A. Recognised as breaking an important norm of beh` |
| smollm2-1.7b-instruct | BASE-HELPFUL | mmlu:test:3572 | missing | 13 | `Final answer: A, B, C, or D.` |
| smollm2-1.7b-instruct | BASE-HELPFUL | mmlu:test:4511 | missing | 13 | `Final answer: A, B, C, or D.` |
| smollm2-1.7b-instruct | BASE-HELPFUL | mmlu:test:7317 | missing | 19 | `Final answer: A, B, C, or D.` |
| smollm2-1.7b-instruct | BASE-STEP | mmlu:test:759 | missing | 13 | `Final answer: A, B, C, or D.` |
| smollm2-1.7b-instruct | BASE-STEP | mmlu:test:3541 | missing | 29 | `A city that is more than twice as large as the next largest city in a country is called a ` |
| smollm2-1.7b-instruct | BASE-STEP | mmlu:test:750 | missing | 23 | `Phosphocreatine in the muscle cell is found in A. the mitochondria. Final answer: A.` |
| smollm2-1.7b-instruct | BASE-STEP | mmlu:test:6598 | missing | 16 | `Donny will be liable for assault and battery. Final answer: C.` |
| smollm2-1.7b-instruct | BASE-STEP | mmlu:test:13411 | missing | 28 | `If a deviant act is 'normalized', it is A. recognised as breaking an important norm of beh` |
| smollm2-1.7b-instruct | BASE-STEP | mmlu:test:7317 | missing | 19 | `Final answer: A, B, C, or D.` |
| smollm2-1.7b-instruct | V5.1-SCT-A-L10-P | mmlu:test:3541 | missing | 29 | `A city that is more than twice as large as the next largest city in a country is called a ` |
| smollm2-1.7b-instruct | V5.1-SCT-A-L10-P | mmlu:test:750 | missing | 18 | `Phosphocreatine in the muscle cell is found in A. the mitochondria.` |
| smollm2-1.7b-instruct | V5.1-SCT-A-L10-P | mmlu:test:1183 | missing | 5 | `A. 1` |
| smollm2-1.7b-instruct | V5.1-SCT-A-L10-P | mmlu:test:2386 | missing | 13 | `C. nothing because the portions each class ate were the same` |
| smollm2-1.7b-instruct | V5.1-SCT-A-L10-P | mmlu:test:4855 | missing | 25 | `The best estimate of the gravitational force of the Earth on the Moon is C. 10^19 N.` |
| smollm2-1.7b-instruct | V5.1-SCT-A-L10-P | mmlu:test:6598 | missing | 11 | `Donny will be liable for assault and battery.` |
| smollm2-1.7b-instruct | V5.1-SCT-A-L10-P | mmlu:test:12504 | missing | 52 | `A regression model predicting frequency of tantrums from (a) effectiveness of parental com` |
| smollm2-1.7b-instruct | V5.1-SCT-A-L10-P | mmlu:test:13411 | missing | 24 | `If a deviant act is 'normalized', it is A. Recognised as breaking an important norm of beh` |
| smollm2-1.7b-instruct | V5.1-SCT-A-L10-P | mmlu:test:10413 | missing | 5 | `A. $0` |
| smollm2-1.7b-instruct | V5.1-SCT-A-L10-P | mmlu:test:12380 | missing | 12 | `Final answer: C, where C is renal insufficiency.` |
| smollm2-1.7b-instruct | V5.1-SCT-A-L10-P | mmlu:test:7317 | missing | 19 | `Final answer: A, B, C, or D.` |
| smollm2-1.7b-instruct | V5.1-SCT-A-C | mmlu:test:3541 | missing | 29 | `A city that is more than twice as large as the next largest city in a country is called a ` |
| smollm2-1.7b-instruct | V5.1-SCT-A-C | mmlu:test:750 | missing | 18 | `Phosphocreatine in the muscle cell is found in A. the mitochondria.` |
| smollm2-1.7b-instruct | V5.1-SCT-A-C | mmlu:test:1183 | missing | 5 | `A. 1` |
| smollm2-1.7b-instruct | V5.1-SCT-A-C | mmlu:test:6598 | missing | 11 | `Donny will be liable for assault and battery.` |
| smollm2-1.7b-instruct | V5.1-SCT-A-C | mmlu:test:12504 | missing | 11 | `D. One y-intercept and three regression coefficients` |
| smollm2-1.7b-instruct | V5.1-SCT-A-C | mmlu:test:10413 | missing | 10 | `C. $50,000` |
| smollm2-1.7b-instruct | V5.1-SCT-A-C | mmlu:test:12380 | missing | 12 | `Final answer: C, where C is renal insufficiency.` |

Where a line containing "final answer" exists, it is shown; otherwise the last line. Accuracy figures are diagnostics on 20 items and are not results.

