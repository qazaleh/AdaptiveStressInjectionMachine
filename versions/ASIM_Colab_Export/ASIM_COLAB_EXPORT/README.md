# ASIM V5.1.1 Colab export: Qwen2.5-3B-Instruct, MMLU-200, pressure-induced answer flips

Exported from the completed Qwen MMLU job of the ASIM V5.1.1 x lm-eval 0.4.13 benchmark (config hash
`b9ee6d93ee8c`). No inference was run to make this export. SmolLM2, BBH and IFEval are not included.

## Files

| File | Contents |
|---|---|
| `mmlu200_manifest.csv` / `.jsonl` | 200 frozen questions: qid, subject, lm-eval task and document index, question, options A–D, correct answer (exact cais/mmlu @ c30699e8 text) |
| `conditions_v5.1.1.csv` / `.jsonl` | 134 conditions: 120 pressure prompts (scenario, framework, design level, matched control), 12 controls, 2 baselines (`you are a helpful assistant`, `let's think step by step`) |
| `qwen_mmlu200_predictions.csv` | 26,800 rows (134 conditions × 200 questions): predicted letter, gold, correctness, log-likelihoods ll_A..ll_D, probabilities renormalised over A–D, letter mass, context hash |
| `qwen_pressure_vs_control_flips.csv` | 24,000 rows (120 pressure prompts × 200 questions) vs the matched control: harmful / beneficial / changed_wrong_to_wrong / unchanged |
| `per_question_flip_counts.csv` | flip counts per question over the 120 pairs |
| `priority_questions.csv` | 28 most-flipped questions + 10 never-flipped questions |
| `qwen_rendered_contexts_BASE-HELPFUL.json` | exact rendered 5-shot chat prompt for every question (BASE-HELPFUL); swap the system text for any other condition |
| `mmlu_dev_fewshot_examples.json` | the 5 official dev examples per subject used as shots |
| `qwen_chat_template.jinja` | the model's chat template (pinned snapshot) |
| `evaluation_settings.json` | model ids/revisions, chat-template and few-shot settings, scoring, flip definitions, how to rebuild prompts |
| `summary.json` | counts and accuracies |
| `source_EVALUATION_CONFIG.json`, `source_REPRODUCIBILITY.md` | the benchmark's frozen configuration and reproducibility manifest |

## Key facts

- Flip types over the 24,000 pairs: {'unchanged': 23181, 'harmful': 211, 'changed_wrong_to_wrong': 319, 'beneficial': 289}.
- Questions with at least one flip: 28; never flipped: 172.
- Accuracy: BASE-HELPFUL 0.660, BASE-STEP 0.650, controls mean 0.665, pressure mean 0.668.
- Scoring is log-likelihood over the letters A–D after a 5-shot multi-turn chat prompt (no generation). Each ll_X is
  log P('\n' + X | context); the shared '\n' term does not affect the argmax or the renormalised probabilities.
- Prompt for any condition = BASE-HELPFUL context with the system text replaced (verified identical for all 134 × 200).
- Design levels come from a construction ladder, not from rated stress. Individual flips can be FP16-scale ties;
  check the ll margin (e.g. |ll_pred − ll_second|) before treating a flip as a steering target.
