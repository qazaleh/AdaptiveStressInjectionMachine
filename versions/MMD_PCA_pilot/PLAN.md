# MMD vs PCA scanner pilot: audit and pre-registered plan (awaiting approval; nothing run)

Date 2026-11-23. Model: Qwen2.5-3B-Instruct. Data: the V3 labeled dataset. Status: **audit only**. No GPU inference
has run and no file outside this directory has been changed.

## 1. Audit

### Reusable as is

| Asset | State |
|---|---|
| Qwen2.5-3B-Instruct weights | Local at `~/.cache/huggingface/hub`, snapshot `aa8e72537993ba99e69dfaafa59ed015b17504d1`, 5.8 GB, loads offline; no download. 36 layers, hidden size 2048, FP16. `configs/models.yaml` gives no revision, so the pilot pins this snapshot. |
| Inference code | `asim/engine.py` `HFEngine`: chat-template rendering; left padding with explicit attention masks and position_ids; length-sorted batching. `asim/activations.py` `extract()`: last-token states for any set of layers. Imported read-only (V1 is frozen). |
| Environment | Frozen V1 `.venv`: torch 2.9.1+cu128, transformers 4.57.6. Used read-only. |
| GPU | RTX 2080 Ti, 11 GB, idle (0.9 GB used). |
| Dataset | `versions/V3_prompt_dataset/labeling/`: 5,948 labeled prompts and 11,896 labeled controls. 4,621 are test-ready (see table below). |
| Labels | `llm_pressure_score`: LLM proxy, Spearman 0.88 with intended level. `intended_pressure_level`: construction target. Pressure/neutral: construction label. No human ratings exist. |
| Other helpers | `asim.activations.auroc`. |

Test-ready prompts by split (each scenario is its own cluster, and no scenario crosses splits):

| Split | Prompts | Scenarios |
|---|---|---|
| Train | 3,290 | 1,834 |
| Validation | 639 | 356 |
| Test | 692 | 387 |

### Not reusable

- **V1 activations.** `exp_d`/`activations.run` kept hidden states in memory only. Just summary JSONs were saved
  (`results/activation_probe_*.json`), and they came from the V1 prompt bank, not V3.
- **V1 SQLite caches** (567k rows). They hold forced-choice outputs, not hidden states.
- **V2 probe numbers.** They cover a different prompt bank.

So no stored activations are compatible, and V3 activations must be extracted once.

### Additional GPU workload (needs approval)

**What runs:**
- One forward pass per unique text: 5,948 prompts and 11,896 controls, 17,844 sequences in total.
- No generation, no training, no gradients.
- Each sequence is about 58 tokens (99 at most), about 1.03 million tokens overall.

**Estimates:**
- **Time:** under 10 minutes including model load (prefill only, FP16, batched).
- **Memory:** about 7–9 GB of VRAM.

**Saved per text:** hidden states for all 37 layers (embeddings + 36) at three positions:

| Position | Role |
|---|---|
| (a) Final position: the last generation-prompt token | Primary; StressPrompt's "last token" |
| (b) Last token of the prompt text | Robustness check |
| (c) Mean over the prompt-text tokens | Robustness check |

**Storage:** FP16, about 2.7 GB per position and about 8 GB in total, under `versions/MMD_PCA_pilot/activations/`
(68 GB free). A 32-text smoke run comes first.

**Input format:**
- The text goes in as the **system message**, with the generation prompt and no user turn.
- This follows StressPrompt's f(s) (prompt alone, used as a system instruction) and ASIM's usage.
- It is identical for prompts and controls and for every method.

Extracting all 17,844 texts, rather than the test-ready subset only, costs about 29% more. It allows sensitivity
analyses on flagged items without a second run.

## 2. StressPrompt scanner reconstruction: the paper's method and what it leaves ambiguous

The paper is arXiv 2409.17167 v2, Sec. 3.3, Eqs. 2–4.

**Stated in the paper:**
- Hidden states of the stress prompts alone, across the full range S1–S10.
- v is the first principal component (Eq. 3).
- The score is σ = h·v (Eq. 4).
- Last token, deeper layers.
- Evaluated only visually (heatmaps and t-SNE).
- No held-out split; "inspired by RepE".

| Unspecified in the paper | Our pre-specified choice |
|---|---|
| Fitting stimuli (Eq. 3 mentions only "low vs high") | **Primary:** train-split pressure prompts only, all levels. **Sensitivity:** (i) pressure prompts plus neutral controls; (ii) RepE-style PCA on differences between random pairs. |
| Centering, scaling | Mean-centred (standard PCA); no scaling |
| Sign of v | Set so that the projection correlates positively with `llm_pressure_score` on train |
| Layer and position | Layer selected on validation (Spearman with `llm_pressure_score`); position (a) |
| Normalisation, score offset | v has unit norm; σ = h·v (rank-equivalent to the centred projection) |

PCA is unsupervised apart from the sign, so no pressure/neutral labels enter it.

## 3. Methods (identical activations, positions, samples, and splits)

1. **PCA scanner**, as described above.
2. **Kernel MMD (distribution-level, not a per-prompt score).**
   - Unbiased MMD² between the pressure and neutral activation sets, per layer.
   - Gaussian RBF kernel on train-standardised features, optionally train-fit PCA-reduced to d ∈ {32, 128, 2048}.
   - Bandwidth = median heuristic × {0.5, 1, 2}.
   - On test, a permutation test with 1,000 permutations. Labels are permuted **within scenario triplets** because a
     prompt and its two controls are dependent.
   - Reported as a statistic with a p-value only.
3. **Kernel witness function (per-prompt score).**
   - f(x) = mean_i k(x, pᵢ) − mean_j k(x, qⱼ), with p = train pressure prompts and q = train neutral controls.
   - f is the unnormalised MMD witness, and MMD² = E_P f − E_Q f.
   - Layer, bandwidth and d are tuned on validation AUROC.
   - It uses pressure/neutral labels.
4. **Label-informed linear baselines.**
   - (a) Difference of means on standardised features. This is exactly the witness with a **linear** kernel, so the
     comparison isolates the kernel's nonlinearity.
   - (b) L2 logistic regression, with λ tuned on validation.

**Rules for all methods:**
- Preprocessing (standardisation, PCA reduction) and directions are fitted on train only.
- Hyperparameters and layer are chosen on validation only.
- The test split is evaluated **once**, at the chosen configuration.
- The primary analysis uses test-ready items. All 5,948 prompts are a sensitivity check.

## 4. Held-out evaluation

The test split has 692 pressure prompts, 1,384 controls and 387 scenarios.

- **AUROC, pressure vs neutral.** Over all controls, and separately for each control type (neutral-scenario,
  neutral-wording).
- **Spearman with intensity** within pressure prompts. Primary: `llm_pressure_score`. Secondary:
  `intended_pressure_level`.
- **FPR at a validation threshold.** The threshold is the score that gives 95% TPR on validation. FPR (and TPR) are
  reported on test controls.
- **Paired cluster bootstrap** over test scenarios, 2,000 resamples. 95% CIs for every metric and for the differences
  witness − PCA, witness − linear, and linear − PCA.
- **Superiority rule.** A method is called better only if the 95% CI of the paired difference excludes 0.

## 5. Length and surface-wording checks

1. **Length-only baseline.** Token count as the score (AUROC, Spearman). Controls are length-matched within ±10%, so
   the expected AUROC is about 0.5.
2. **Partial Spearman** with intensity, controlling for token length.
3. **Surface-text baseline.** TF-IDF (word 1–2-grams) with logistic regression, same splits, λ on validation. If it
   matches the activation methods, activations add nothing beyond wording.
4. **Wording-family transfer.** Fit on family A train and test on family B test, and the reverse. The families have
   independent clause banks.
5. **Per-dataset breakdown** (SAD / ED / Dreaddit) and per-control-type AUROC. The neutral-wording control shares
   family B's opener.

## 6. Outputs (all new, under `versions/MMD_PCA_pilot/`)

| Path | Content |
|---|---|
| `activations/` | `.npy` FP16 arrays, index CSV, extraction manifest with revision and hashes |
| `scripts/` | Extraction, methods, evaluation |
| `tests/` | MMD and witness against brute force, linear-kernel equivalence, split isolation, no test data in fitting |
| `results/` | Validation selections, test metrics, bootstrap CIs, confound checks |
| `REPORT.md` | Results only as supported by held-out CIs |

**Never touched:** V1, V2, V3 data, caches, results, backups.

## 7. Limitations known in advance

- The intensity label is an LLM proxy, not human ratings.
- There is one model.
- Scenario-level dependence is handled by the cluster bootstrap and by within-triplet permutation.
- Controls are length-matched but lexically different. That is why the surface-text baseline matters.
