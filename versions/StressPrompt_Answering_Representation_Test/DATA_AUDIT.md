# Data audit: frozen PCA scanner on question-conditioned states

Every input to this experiment is an existing artifact. Nothing was re-fitted, re-sampled, re-generated or re-labelled.
SHA-256 hashes of the reused files are in `CONFIG.json` and `baseline_checksums/`.

## Reused artifacts (all verified, all read-only)

| # | Required artifact | Source | Verification |
|---|---|---|---|
| 1 | PCA vectors fitted on the 3,290 training pressure prompts | `StressPrompt_PCA_Full_Benchmark/PCA_DIRECTIONS/trackB_train3290.npz` | See note 1 |
| 2 | Layer 28 | `StressPrompt_PCA_Full_Benchmark/work/layer_selection.json` | `selected_layer = 28`, chosen on validation data in Experiment A. Fixed in `scripts/aconfig.py` before the smoke test (checked by test). |
| 3 | Pressure-only states and scores (Condition A) | `SCORES.csv` (model `trackB_train3290`) and `ACTIVATION_MANIFEST.csv` → `activations/shard_*.npy` | See note 3 |
| 4 | The 90 pressure-prompt IDs | `StressPrompt_Performance_Pilot/design/selected_pressure_prompts.csv` | 90 unique IDs, 10 per level 1–9, all in the V3 test split. None were in the PCA fit set (that set is train only). |
| 5 | The 180 matched control IDs | `.../design/conditions.csv` | Exactly two controls per prompt, one neutral-scenario and one neutral-wording |
| 6 | 40 MMLU questions: IDs, text, choices and gold answers | `.../design/mmlu_questions.csv` | 40 unique IDs |
| 7 | Saved predictions and correctness | `.../PREDICTIONS.csv` | See note 7 |
| 8 | Inference code and chat-template construction | Pilot `scripts/run_inference.py` and `build_design.user_message`; frozen V1 `HFEngine.render` | See note 8 |
| 9 | Source scenarios and framework labels | `selected_pressure_prompts.csv`, `conditions.csv` | 88 distinct `scenario_id`s. Two scenarios contain two selected prompts each, at different levels. The bootstrap keeps them together. |

**Notes**

1. **PCA vectors (item 1).**
   - The array has shape (37, 2048), indexed by hidden-state index; index 0 is undefined.
   - The npz file is byte-identical to its hash recorded before the performance pilot and to its hash recorded before
     this work.
   - Its JSON metadata lists the 3,290 training fit IDs.
3. **Pressure-only states and scores (item 3).**
   - All 270 pilot condition IDs are present in the saved trackB scores.
   - Recomputing h·v from the saved Experiment A activations reproduces the saved scores. The maximum relative
     difference is far below 1e-6; see `work/analysis_summary.json`.
7. **Predictions and correctness (item 7).**
   - 10,840 records in total. 10,800 are pressure or control records, which are used here. The 40 helpful-assistant
     records are excluded.
   - The correctness labels and predicted letters were carried over unchanged (checked by test). The file is
     byte-identical to before.
8. **Inference code and chat template (item 8).**
   - Imported read-only.
   - Every one of the 10,800 rebuilt inputs reproduces the `rendered_sha256` that the pilot stored for the input that
     produced its saved prediction. The extraction would have stopped on any mismatch.

## Counts and relationships

| Check | Result |
|---|---|
| Pressure prompts | 90 |
| Matched neutral controls | 180 (90 neutral-scenario + 90 neutral-wording) |
| Questions | 40, the same 40 for every condition |
| New input combinations | 10,800 (270 conditions × 40), one activation each |
| Same job IDs and order as the pilot's non-baseline predictions | Yes |
| Same question text for a pressure prompt and its two controls | Yes. The user-message SHA-256 is identical across the three conditions and matches the pilot design. |
| Input ends at the assistant-generation prefix | Yes, for all 10,800. The final token is id 198 (`\n` after `<|im_start|>assistant`). Neither the predicted nor the gold answer is in any input. |

## Extraction

The model is Qwen2.5-3B-Instruct, revision `aa8e7253…`, FP16. Each safetensors file's SHA-256 equals its
content-addressed blob name, checked before and after the run.

**Smoke test (32 longest inputs, 82–468 tokens):**

| Check | Result |
|---|---|
| Shape | (32, 36, 2048) |
| Values | All finite |
| Repeated extraction | Bitwise identical |
| Peak GPU memory (reserved) | 7.43 GB, under the 10.5 GB limit |
| Speed | 6,297 tokens/s |
| Layer-numbering hooks | Index 0 = embedding output; index 1 = block 1; index 35 = block 35; index 36 = final RMSNorm applied to block 36's output |

The gate passed.

**Full run:**
- 10,800 inputs in 274.1 s, peak 8.07 GB.
- 10 shards, each checked for SHA-256, shape and finite values.
- 1.5 GB of float16 states in total.

**Answer-position diagnostic** (not part of the design; `work/first_token_check.csv`):
- At the extracted position, the greedy next token equals the pilot's saved first answer letter in **10,785 of
  10,800** inputs.
- All 15 mismatches are near-ties: the gap between the top two logits is at most 0.125, which is FP16 precision.
- The pilot generated at batch size 48, and this run used batch size 8. That difference explains these flips.
- Several mismatches are on the three questions that drove the pilot's accuracy difference. The saved correctness
  labels were used unchanged.

## Not done (by design)

- No PCA fitting.
- No new layer selection.
- No new prompts or questions.
- No generation.
- No relabelling.
- No change to any existing file. All protected checksum lists were re-verified after the run.
