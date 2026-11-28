# ASIM StressPrompt-style baseline: MMLU-200, BBH-50, IFEval-50 (V3 prompt design)

> **Scope.** These results use ASIM's own V3 pressure prompts (LLM-rated `llm_pressure_score`, matched neutral controls), two small open models and fixed benchmark subsets. They follow the StressPrompt *idea* (system-prompt stress levels evaluated with lm-eval) but are **not an exact replication** of the paper (different prompts, models, level calibration, subset sizes and, for MMLU, a 0-shot generated-answer protocol).

## Status

| Benchmark / model | Status |
|---|---|
| mmlu/qwen2.5-3b-instruct | complete |
| mmlu/smollm2-1.7b-instruct | complete |
| bbh/qwen2.5-3b-instruct | missing |
| bbh/smollm2-1.7b-instruct | incomplete (1/61 conditions) |
| ifeval/qwen2.5-3b-instruct | missing |
| ifeval/smollm2-1.7b-instruct | missing |

## Design

- **System texts (61):** 20 pressure prompts = 4 per `llm_pressure_score` level 1, 3, 5, 7, 9, one per framework (SCT, JDC, COR, ERI), seed 42, 20 distinct scenarios (29–54 words); their 40 existing matched neutral controls (neutral_scenario, neutral_wording); helpful baseline "You are a helpful assistant.". Fixed in `SELECTION.csv` before inference.
- **MMLU-200:** 0-shot, generated letter (8 tokens, greedy), pilot parser, invalid = incorrect; one 200-question call per condition. Batch: SmolLM2 16; Qwen 16 (the validated 48 peaked at 10.60 GB with the longest selected text, above the 10.5 GB limit, so the pre-set fallback was used for every Qwen MMLU condition including its helpful baseline).
- **BBH-50:** lm-eval 0.4.13 `leaderboard_bbh_*` (24 subtasks), 3 fixed shots as chat turns, multiple-choice log-likelihood, `acc_norm`. The system text is prepended to each task description. Batch: Qwen 2, SmolLM2 4.
- **IFEval-50:** lm-eval 0.4.13 `ifeval`, 0-shot, greedy, 1,280-token cap, official strict/loose scorer (50 prompts, 74 instructions). Batch: Qwen 2, SmolLM2 4.
- **Baselines:** existing validated baselines where the setting is identical (SmolLM2 MMLU batch 16; all BBH and IFEval). Qwen MMLU's helpful baseline was re-run in this experiment because no existing baseline used the same batch setting. Every runner re-ran the helpful condition first as a reproducibility check (table below).
- **Statistics:** matched neutral = mean of a prompt's two controls. 95% CIs from a two-way cluster bootstrap (2,000 replicates, seed 42): 20 prompt scenarios x item clusters (MMLU questions, BBH subtasks, IFEval prompts); the same draws for both models (paired). "Measurable" = 95% CI excludes 0. With 4 prompts per level, level-wise estimates are imprecise and no trend is claimed.

## Main results (all 20 pressure prompts)

| Model | Benchmark | Metric | Helpful | Pressure | Neutral | Pressure − neutral [95% CI] | Pressure − helpful [95% CI] | Neutral − helpful [95% CI] | vs neutral |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B | MMLU | accuracy | 0.655 | 0.648 | 0.626 | +0.022 [+0.002, +0.044] | -0.007 [-0.034, +0.019] | -0.029 [-0.060, +0.000] | **higher** (CI > 0) |
| SmolLM2-1.7B | MMLU | accuracy | 0.425 | 0.433 | 0.439 | -0.006 [-0.028, +0.014] | +0.008 [-0.029, +0.045] | +0.014 [-0.027, +0.057] | no measurable change |

## Pressure − neutral by level (primary metric)

| Benchmark | Model | Level 1 | Level 3 | Level 5 | Level 7 | Level 9 |
|---|---|---|---|---|---|---|
| MMLU | Qwen2.5-3B | +0.023 [-0.004, +0.050] | +0.021 [-0.007, +0.050] | +0.032 [+0.004, +0.061] | +0.022 [-0.005, +0.052] | +0.012 [-0.017, +0.040] |
| MMLU | SmolLM2-1.7B | +0.007 [-0.034, +0.040] | -0.004 [-0.031, +0.024] | -0.011 [-0.047, +0.025] | -0.017 [-0.049, +0.013] | -0.006 [-0.040, +0.025] |

Pressure accuracy by level (primary metric; helpful in brackets):

| Benchmark | Model | Helpful | L1 pressure / neutral | L3 pressure / neutral | L5 pressure / neutral | L7 pressure / neutral | L9 pressure / neutral |
|---|---|---|---|---|---|---|---|
| MMLU | Qwen2.5-3B | 0.655 | 0.649 / 0.626 | 0.644 / 0.623 | 0.659 / 0.626 | 0.646 / 0.624 | 0.642 / 0.631 |
| MMLU | SmolLM2-1.7B | 0.425 | 0.443 / 0.436 | 0.430 / 0.434 | 0.431 / 0.443 | 0.432 / 0.449 | 0.427 / 0.434 |

Descriptive Spearman correlation between level and per-prompt pressure − neutral (20 prompts; not a test):

| Benchmark | Metric | Qwen2.5-3B | SmolLM2-1.7B |
|---|---|---|---|
| MMLU | accuracy | -0.15 | -0.28 |

## Answer transitions, MMLU and BBH (all levels)

| Model | Benchmark | Comparisons vs controls | Wrong→correct | Correct→wrong | Net rate [95% CI] | Items ever changed | vs helpful: W→C / C→W (of N) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-3B | MMLU | 8,000 | 346 (0.043) | 168 (0.021) | +0.022 [+0.002, +0.044] | 49 | 93 / 121 (of 4,000) |
| SmolLM2-1.7B | MMLU | 8,000 | 350 (0.044) | 400 (0.050) | -0.006 [-0.028, +0.014] | 74 | 233 / 202 (of 4,000) |

MMLU invalid (unparseable) answers per condition (mean of 200): Qwen2.5-3B pressure 0.90, controls 0.68, helpful 2; SmolLM2-1.7B pressure 0.00, controls 0.00, helpful 1.

## Model comparison (Qwen − SmolLM2, pressure − neutral; paired bootstrap)

| Benchmark | Metric | Qwen | SmolLM2 | Difference [95% CI] |
|---|---|---|---|---|
| MMLU | accuracy | +0.022 | -0.006 | +0.028 [+0.000, +0.058] |

## Reproducibility of the helpful baselines

| Benchmark | Model | Items | Identical outputs | Identical scores | Existing | Re-run | Baseline used |
|---|---|---|---|---|---|---|---|
| MMLU | Qwen2.5-3B | 200 | 191 | 197 | 0.650 | 0.655 | re-run in this experiment (same setting as all conditions) |
| MMLU | SmolLM2-1.7B | 200 | 200 | 200 | 0.425 | 0.425 | existing |

BBH "identical outputs" = all choice log-likelihoods bit-identical; MMLU/IFEval = identical generated text. The Qwen MMLU comparison is against the 200Q baseline, which used different wording ('you are a helpful assistant') and batch composition, so it is a consistency check only.

## Runtime and GPU memory

| Benchmark | Model | Conditions run | Peak reserved GPU memory | Total time | Mean per condition |
|---|---|---|---|---|---|
| BBH | SmolLM2-1.7B | 5 | 6.33 GB | 1.8 min | 21.1 s |
| MMLU | Qwen2.5-3B | 61 | 7.88 GB | 5.9 min | 5.8 s |
| MMLU | SmolLM2-1.7B | 61 | 6.21 GB | 4.4 min | 4.4 s |

## Summary

- **Qwen2.5-3B · MMLU:** accuracy +0.022 vs neutral (**higher** (CI > 0)), -0.007 vs helpful (no measurable change).
- **SmolLM2-1.7B · MMLU:** accuracy -0.006 vs neutral (no measurable change), +0.008 vs helpful (no measurable change).

## Limitations

- V3 prompts with LLM-assigned levels (not human-rated); 4 prompts per level, so level curves are imprecise.
- The controls keep only the scenario's first sentence and replace the rest with unrelated room descriptions; pressure − neutral therefore contrasts *situational/stakes content* with *irrelevant filler*, not pressure alone. The helpful-baseline comparison is reported alongside for this reason.
- Fixed subsets (200 / 50 / 50 items); BBH uses log-likelihood scoring, MMLU a 0-shot generated letter.
- Qwen MMLU ran at batch 16 (memory); all its conditions, including the helpful baseline, share that setting.
- Qwen's default generation config applies repetition_penalty 1.05 under greedy decoding on IFEval; SmolLM2 uses 1.0.

## Files

`SELECTION.csv`, `CONFIG.json`, `REPRO_LOG.md`; results `CONDITION_RESULTS.csv`, `LEVEL_RESULTS.csv`, `TRANSITIONS.csv`, `MODEL_COMPARISON.csv`, `TREND.csv`, `REPRODUCIBILITY.csv`; raw item-level outputs `predictions/*.jsonl`; figures `FIGURES/`; scripts `scripts/`.
