# Pilot (200 scenarios / 600 texts): interpretation

The numbers are in `REPORT_pilot600.md` and `results/pilot600_results.json`. This note interprets them for this
pilot only.

**Test set.** 40 pressure prompts, 80 matched controls and 40 scenarios. Confidence intervals are wide, and the
framework mix is uneven (ERI has 2 test prompts and JDC 5).

## Findings

1. **Pressure-vs-neutral detection is at ceiling and does not separate the methods.**
   - The kernel witness, both linear baselines and the PCA variant that includes neutral controls all reach test
     AUROC 1.000 and FPR 0.
   - So does the **text-only bag-of-words classifier**, which uses no activations.
   - The test therefore measures surface wording. It cannot show that any activation method reads more than the
     text does.

2. **Kernel MMD.** The pressure and neutral activation distributions differ (test MMD² = 0.289, triplet-permutation
   p = 0.001). The difference is already present at **layer 1** (MMD² 0.25) and is roughly flat across depth. This
   fits a lexical difference better than a deep internal state.

3. **Kernel witness vs the label-informed linear baselines.**
   - No detectable difference on any metric: ΔAUROC 0 (ceiling), and ΔSpearman −0.06 vs difference-of-means and
     −0.03 vs logistic regression, with both CIs including 0.
   - The witness is the difference-of-means score with an RBF kernel in place of the linear one, so the kernel's
     nonlinearity adds nothing measurable here.

4. **The kernel witness is not superior to PCA.**
   - It has higher AUROC than the unsupervised PCA scanner (+0.127, CI 0.058 to 0.205). The linear baselines show
     the same gain, so this reflects use of pressure/neutral labels, not the kernel.
   - On intensity, PCA has the higher point estimate (ρ 0.833 vs 0.747; Δ −0.085, CI −0.194 to 0.017, not
     significant).

5. **Intensity correlation is fully matched by surface wording.**
   - A TF-IDF ridge regression on the text reaches ρ 0.805 with `llm_pressure_score`.
   - PCA − text: Δρ = +0.027 (CI −0.117 to 0.204). Witness − text: −0.058 (CI −0.208 to 0.105).
   - Token length explains none of it: the length-only baseline gives AUROC 0.51 and ρ 0.18, and partial ρ is almost
     unchanged.

6. **The faithful PCA scanner is the strongest intensity reader** on validation (ρ 0.78 at layer 27) and on test
   (ρ 0.833), consistent with StressPrompt's use of PCA. It is not better than the text baseline.

## Caveats

- Only final-token states were used (positions b and c are not extracted yet), and only one model.
- Intensity is an LLM proxy label. Its own wording-sensitivity may favour text baselines.
- The test split is small. The full run (all test-ready scenarios: 387 test scenarios, 692 prompts) is needed for
  conclusions.

## Implications for the full run

- Pressure-vs-neutral AUROC will stay at ceiling. The informative comparisons are intensity correlation, wording-family
  transfer (A→B), and comparison against text-only baselines.
- Text baselines should be treated as the primary control.
