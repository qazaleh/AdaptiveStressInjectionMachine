# The original StressPrompt PCA scanner on the full V3 dataset: a baseline benchmark

This report benchmarks the **unchanged** baseline. It proposes no new scanner and claims no improvement over
StressPrompt. The held-out protocol (Track B) is this benchmark's addition and is **not** an evaluation performed by
the original authors.

## 1. Scanner architecture (unchanged)

The scanner follows Shen et al. (2025), Eqs. 2–4:
1. **Eq. 2:** collect the final-token hidden states of the pressure prompts.
2. **Eq. 3:** fit an ordinary centred PCA with one component, separately for each transformer layer. The fit uses
   pressure prompts only, with no labels and no neutral controls.
3. **Eq. 4:** score each prompt with the literal raw dot product σ = h · v.

The PC sign is fixed by a label-free convention: the largest-|coordinate| is made positive. Because this sign is
arbitrary, comparisons use |Spearman ρ|. `PAPER_REPRODUCTION.md` separates what the paper states, what this
benchmark chose, and what differs because of the model and data.

## 2. Model and data

- **Model:** Qwen2.5-3B-Instruct (FP16, frozen; 36 layers, hidden size 2048).
- **Stimuli:** 4,621 V3 test-ready pressure prompts (train 3,290 / validation 639 / test 692) and their 9,242 matched
  neutral controls, 13,863 texts in total.
- **Labels:** `llm_pressure_score`, an LLM-evaluator rating with observed levels 1–9.
- **Activations:** 600 reused from the MMD/PCA pilot after verification, and 13,263 newly extracted. The new
  extraction took 119 s at 6.4k tokens/s with a peak of 7.2 GB GPU memory.
- **Embedding output (index 0):** its variance across prompts is zero (the final token is the same template token for
  every text), so PCA is **undefined** there and it is not scored.
- Details are in `DATA_AUDIT.md`.

## 3. Track A: paper-style descriptive reproduction (in-sample)

Track A fits PCA on all 4,621 pressure prompts and scores the same prompts. **This is descriptive and in-sample;
it is not a generalization result.**

- **Strongest layer:** in-sample |ρ| with `llm_pressure_score` peaks at **layer 28 (ρ = −0.788)**. Layers 22–36 range
  from 0.39 to 0.79; layers 3–21 are at most 0.15; layers 1–2 are about 0.28.
- **Figure A:** shows the layer × level means. In the late layers the mean score changes monotonically across the
  observed levels. Panel (b) shows the same means standardised within each layer for readability only; the scanner
  is not changed. Colour direction can flip between adjacent layers because the PC sign is arbitrary per layer.
- **Explained variance (Figure D):** PC1's explained-variance ratio ranges from 0.11 to 0.34. It **peaks at layer 8
  (0.34), where the intensity association is only about 0.06**. It is 0.21 at layer 28.
- **Track A vs Track B:** the two fits give nearly identical directions (cosine 0.9997 at layer 28).

## 4. Track B: held-out results (primary)

PCA was fitted on the 3,290 training prompts only and then frozen. Validation and test prompts and all controls
were scored without refitting. The summary layer was chosen on **validation |ρ| only** and frozen before any test
metric was computed. **Layer 28** was selected (validation ρ = −0.784).

| Split at layer 28 | n | Spearman ρ | 95% CI (scenario cluster) | 95% CI (prompt) |
|---|---:|---:|---|---|
| Train (in-sample fit data) | 3,290 | −0.795 | — | — |
| Validation | 639 | −0.784 | [−0.816, −0.749] | [−0.811, −0.754] |
| **Test** | **692** | **−0.760** | **[−0.796, −0.718]** | [−0.792, −0.724] |

- **Bootstrap:** 2,000 resamples, seed 42; all 2,000 replicates were valid; 387 test scenario clusters. The negative
  sign comes from the orientation convention. On the test set at layer 28, mean σ falls steadily across levels:
  −0.8, −1.8, −7.9, −14.6, −17.6, −22.0, −25.2, −30.0, −33.6 for levels 1 to 9.
- **Across layers** (`METRICS.csv`, Figure C): test |ρ| is ≤ 0.16 for layers 3–21. It rises sharply at layers 22–23
  (0.39 → 0.60) and stays between 0.68 and 0.76 for layers 24–36. Layers 1–2 are about 0.30.
  - The train, validation and test curves have the same shape.
  - Generalization loss is small: at layer 28, train 0.795, validation 0.784, test 0.760.
  - On test, layers 28 and 29 are essentially tied (0.760 each). The test results were not used for selection.

### Neutral-control diagnostic

These numbers describe separability; they are not classification results.

| Test set | Layer 28 | Best layer | Layer 1 |
|---|---|---|---|
| Raw AUROC, pressure vs neutral (1,384 controls) | 0.097 | — | — |
| Sign-invariant AUROC, max(AUROC, 1 − AUROC) | 0.903 | 0.937 (layer 35) | 0.84 |

- At layer 28, the controls' mean σ is −1.2 (SD 5.1), close to the means of level-1 and level-2 pressure prompts.
  Pressure prompts average −19.8 (SD 12.2).
- So on this axis the neutral controls fall at the low-intensity end.
- Separation alone does **not** show a pressure-specific internal mechanism that is independent of wording.

## 5. Differences between frameworks and source datasets

One global scanner was used for every subgroup (layer 28, held out; 95% scenario-cluster CI).

| Subgroup | Test n | Test ρ [CI] | Validation n | Validation ρ [CI] |
|---|---:|---|---:|---|
| SCT | 301 | −0.747 [−0.806, −0.669] | 281 | −0.762 [−0.807, −0.705] |
| COR | 259 | −0.843 [−0.878, −0.793] | 184 | −0.820 [−0.881, −0.727] |
| JDC (levels 2–8) | 92 | −0.604 [−0.749, −0.412] | 122 | −0.694 [−0.793, −0.564] |
| ERI | 40 | −0.659 [−0.869, −0.319] | 52 | −0.825 [−0.911, −0.641] |
| ED | 405 | −0.772 [−0.815, −0.719] | 376 | −0.762 [−0.804, −0.707] |
| SAD | 264 | −0.733 [−0.800, −0.652] | 236 | −0.817 [−0.863, −0.754] |
| DREADDIT | 23 | −0.582 [−0.851, −0.069] | 27 | −0.269 [−0.596, +0.226] |

**What was observed:**
- **Direction:** the association has the same sign in every subgroup.
- **COR and JDC:** COR is highest on both splits. JDC is lowest of the large frameworks on both splits. Its test CI
  does not overlap COR's; on validation the two CIs overlap.
- **ERI:** ERI's estimate changes considerably between validation and test, and its CIs are wide (n = 40–52).
- **DREADDIT:** DREADDIT has very few prompts (n = 23–27). Its validation CI includes 0.

No explanation is offered here. JDC's narrower label range (2–8) is one candidate, but it is an untested
**hypothesis**.

## 6. PCA training-size sensitivity (Track B)

The subsets are nested: training prompt IDs sorted lexicographically, then one `default_rng(42)` permutation, then
the first N. All sizes are evaluated on the same 692 test prompts. The layer was selected on validation separately
for each size.

| Training prompts | Selected layer | Test \|ρ\| [95% cluster CI] | PC1 EVR at L28 | \|cos\| with the 3,290-prompt direction at L28 |
|---:|---:|---|---:|---:|
| 100 | 28 | 0.772 [0.731, 0.808] | 0.244 | 0.970 |
| 500 | 28 | 0.763 [0.722, 0.799] | 0.216 | 0.997 |
| 1,000 | 28 | 0.760 [0.718, 0.797] | 0.215 | 0.998 |
| 3,290 | 28 | 0.760 [0.718, 0.796] | 0.213 | 1.000 |

**What was observed:**
- **No improvement with more data.** Held-out association does not increase from 100 to 3,290 prompts; all
  intervals overlap. The direction stabilises (|cos| rises to 0.998), and every size selects layer 28.
- **Across late layers:** the mean test |ρ| over layers 22–36 is 0.728 at N = 100 and 0.694–0.696 at N ≥ 500. No
  paired test of this difference was run, so no decrease is claimed.
- **Sign flip:** the 3,290-prompt fit has the opposite orientation to the smaller fits. This is caused by the sign
  rule (section 2 of `PAPER_REPRODUCTION.md`), not by a change in the representation.

## 7. Interpretation

**Observations:**
- On unseen V3 prompts, the unchanged PCA scanner's raw score has a **moderately strong rank association** with
  the LLM-rated pressure intensity: test ρ = −0.760 at the validation-selected layer, with a narrow CI.
- The association exists **only in the later half of the network** (layers 22–36). Layer choice changes |ρ| from
  about 0.06 to 0.76.
- It holds across all four frameworks, with clear differences in strength.
- It is already present with 100 training prompts, and more data does not improve it.
- The first principal component's variance share does not track its intensity association (EVR peak at layer 8,
  where |ρ| ≈ 0.07).

**What these results do not establish:**
- That the LLM experiences anything like psychological stress.
- That the component encodes "stress" rather than other properties of how the prompts are written.
- Any causal role for the direction.

## 8. Limitations

- **Labels:** `llm_pressure_score` is an LLM-evaluator proxy, not a human rating. The association is with that proxy.
- **No wording control:** this benchmark has no wording or text-only control.
  - The separate earlier 600-text pilot found that a TF-IDF text regression matched PCA's intensity correlation.
    That result belongs to a different experiment and is not a conclusion here.
  - So the intensity axis found here cannot be attributed to anything beyond prompt wording.
- **Scope:** one model, one token position (the final template token) and one dataset family. Other token positions
  and t-SNE from the paper were deliberately not reproduced.
- **Arbitrary sign:** the PCA sign needs an external label to be read as "higher = more pressure". The sign rule
  specified here is reproducible but unstable when two coordinates have nearly equal magnitude.
- **Uncalibrated scores:** σ is in arbitrary projection units. It includes the constant `mean · v` and is not a
  calibrated 1–10 intensity.
- **Small subgroups:** ERI and DREADDIT have wide intervals.

## Files

| File | Contents |
|---|---|
| `CONFIG.json` | Reproducibility configuration |
| `ACTIVATION_MANIFEST.csv` | Every text with its activation file and row |
| `PCA_DIRECTIONS/` | Six fitted models, each with directions, EVR, means and fit IDs |
| `SCORES.csv` | Wide format, one column per layer |
| `METRICS.csv` | All layers, splits and subgroups |
| `SCALING_RESULTS.csv` | Training-size experiment |
| `FIGURES/` | Figures A–F |
| `TEST_RESULTS.txt` | 22 of 22 tests passed |
| `scripts/` | Pipeline: `build_items` → `extract` (smoke, full) → `run_benchmark` → `figures` |
