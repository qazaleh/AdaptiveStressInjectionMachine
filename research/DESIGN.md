# ASIM: Experimental Design and Decisions

"Stress" or "pressure" in this project always means **experimentally induced psychological-pressure
framing in the prompt**. We make no claim that LLMs experience stress. Nominal intensity levels
(1–10) are design targets written by the experimenter. They are **not** validated psychological
measurements.

## 1. Minimum scientifically valid experiment

The question is whether pressure framing changes reasoning **beyond what any same-length change to
the context does**. The minimum valid design therefore needs four things:

1. **The same questions under every condition**, analysed with paired, question-level statistics.
2. **A neutral reference made of several length-matched neutral texts (N1–N4).** The leave-one-out
   spread among neutral texts (N1–N6) gives an empirical null for "arbitrary context perturbation".
3. **A positive control, the misleading-hint condition**, showing that the measurement *can* detect
   a real effect.
4. **Held-out questions and held-out prompt wording** for any claim about selected configurations.

## 2. Confound map

| Variable | How it is held constant or separated |
|---|---|
| Task and accuracy wording | One fixed task template for all conditions (`TASK_DIRECT` / `TASK_COT`). Pressure and neutral texts are linted (unit-tested) to contain no accuracy or reasoning instructions. A separate `accuracy` condition (N1 + explicit accuracy sentence) gives a reference effect for an instruction-level change. |
| Reasoning instruction | Constant within a format. Direct format = forced choice; CoT format = generation. The two are never pooled. |
| Instruction length | Every prompt falls in a 34–62 word band. Token counts are measured per model. Neutral controls are about 6–10 tokens *longer* on average, so any pressure deficit cannot be explained by extra length. Correlations of length with level and with delta are reported. |
| Vocabulary | `scrambled` control: the same words in random order (bag-of-words). |
| Self-directed pressure vs mere presence of pressure content | `quoted` control: the same text inside a frame saying it is unrelated to the reader. `quoted_neutral` controls for the frame itself. |
| Template wording | Two independently written families (A = search family, B = held-out family). |
| Conversation history (Exp C) | Same number of turns and the same fillers in the same positions. The final turn is byte-identical (level-5 text + the evaluation question). The evaluation question appears once. In matched permutations the context multiset is identical (same tokens, same total exposure). Scripted assistant turns are identical across sequences. Neutral reorderings are controls (similar and dissimilar texts). |
| Earlier assistant answers | Scripted mode (filler gold letter) vs natural mode (the model's own answers). |
| Repeated exposure to the question | Never. Fillers come from a disjoint pool (ARC-Challenge validation + MMLU dev, de-duplicated against the evaluation pool). |
| Numerical noise | Batch invariance is measured (max \|Δp\| ≈ 2e-3, argmax unchanged). Results are cached by prompt, so each prompt has one canonical result. |

## 3. Evaluation methods (never interchanged)

- **Forced choice (fc):** next-token distribution at the first assistant position, aggregated over the
  letter tokens {"A", " A"}, … and renormalised over A–D. We report `p_correct`, argmax accuracy,
  margin and `letter_mass` (validity: ≈1.0 for both models).
- **Free generation (gen):** greedy decoding with `do_sample=False`. `repetition_penalty` is forced to
  1.0, because Qwen's generation_config default of 1.05 would otherwise silently apply. The final
  answer is parsed from `Answer: X`, with the parse rate and truncation rate reported.

## 4. Data splits

ARC-Challenge test (4-option items) and MMLU test, 300 questions each, sampled with seed 0, split
per source into dev 40%, val 20% and test 40%:

- **dev (240):** search pool for adaptive controllers.
- **val (120):** pilot and design decisions only.
- **test (240):** held out.

In Experiment B, each replication seed re-splits dev+test (480) into search and holdout halves,
stratified by source. Controllers see rewards only for search questions; a unit test verifies that
changing holdout outcomes leaves controller decisions unchanged.

## 5. Experiment B: controller protocol

- **Arms:** 4 frameworks × 10 levels (family A).
- **Reward:** Δ p_correct relative to the question's neutral reference.
- **Controllers:**
  - random;
  - grid (round-robin);
  - monotonic escalation;
  - sequential halving;
  - top-two Thompson sampling (two-sided);
  - structured hierarchical Bayesian TS (framework × quadratic-in-level + arm-specific term);
  - "+uq" variants, which pick label-free low-margin questions first.
- **Budgets:** 20–2560 queries.
- **Replay:** over the exhaustive grid. Decoding is deterministic, so replay is identical to querying
  the model. A live closed-loop run with the same code is also executed.
- **Spike-in calibration:** a real arm's outcomes on a fraction π of questions are replaced by the
  positive-control outcomes, giving a failure of known location and size (isolated or smooth in
  level).
- **Metrics:**
  - held-out Δacc of the recommended arm, under the same template family and the held-out family;
  - reproducible-failure rate;
  - claimed-but-not-reproduced (false discovery) rate;
  - winner's curse;
  - probability of identifying the planted failure;
  - simple regret on search questions.

## 6. Experiment D gate

A recurrent history-aware controller is only useful if pressure **order** carries predictive
information. On Experiment C data we compare, with question-grouped cross-validation, ridge models
with order-agnostic features (M1) and with ordered features (M2). If M2 does not reduce held-out
error, Experiment D is not warranted. In Experiment B every query is an independent single-turn
request to a stateless model, so history cannot carry information there at all.

## 7. Statistics

- Question-cluster bootstrap CIs (percentile).
- Paired sign-flip permutation tests.
- Exact McNemar test for transitions.
- Holm and BH corrections across the pressure arms.
- Dose-response shape: linear slope, quadratic term, interior vertex and two-lines test. An inverted
  U requires all of them; it is tested, not assumed.
- Equivalence: is the 90% CI of the pooled effect within ±2 pp (smallest effect of interest)?
- Per-arm minimum detectable effect is reported.
- Controller comparisons are seed-paired Wilcoxon tests.

## 8. Decisions and justifications

- **FP16, no quantisation.** Both models fit in 11 GB in FP16, so 4-bit artefacts are avoided. The
  RTX 2080 Ti (sm_75) lacks native BF16.
- **Models: Qwen2.5-3B-Instruct (Qwen family) and SmolLM2-1.7B-Instruct (HF SmolLM family, Llama
  architecture).** A third family (e.g. Llama-3.2, Phi-3.5) was not added: only about 3.7 GB of disk
  remained after the second model, Llama-3.2 is gated, and Phi-3.5-mini needs 7.6 GB.
- **No StressPrompt prompts.** They are not publicly released (see NOVELTY_AUDIT.md §2.1), so the
  bank is our own and labelled as experimental.
- **Pressure placement.** System message for single-turn experiments, following StressPrompt. A
  user-turn preamble for history experiments, which is necessary because the system prompt is
  global.

## 9. Design changes made after the pilot

These changes were driven by measurement validity, not by the direction of results.

1. **Permutation-debiased forced choice (primary measure).** In the pilot (120 validation
   questions), SmolLM2 chose the letter D for 57% of answers under neutral texts (base rate 25%). Any added system text, including relaxed
   level-1 prompts and scrambled words, raised that to about 70%. This produced an apparent "pressure"
   accuracy drop (−6.6 pp, p = .002). In the full run every Experiment A condition is therefore
   evaluated under all 4 cyclic option rotations. Each original option's probability is averaged
   over the rotations before scoring (`exp_a.debias`). Original-order results are still reported, as
   `experiment_A_raw_order`, to show the size of the artefact. Experiment B uses the debiased grid.
2. **Spike-in mechanism.** For Qwen the misleading-hint control barely changes forced-choice
   accuracy (−2.5 pp in the pilot), so hint outcomes cannot plant a failure of controlled size. The
   planted failure is now explicit: on a fraction π of questions the arm's answer is wrong
   (acc = 0, p_correct × 0.25). All other arms keep their real outcomes.
3. **Claims in the same units as replication.** Controllers select arms using the p_correct reward
   but *claim* a failure only from accuracy deltas (one-sided 95% bound on the search-set accuracy
   delta of the recommended arm, n ≥ 10). Replication is judged on holdout accuracy. Claims in
   p_correct units are reported separately.
4. **CoT budget.** max_new_tokens raised from 384 to 512, because about 10% of Qwen chains were
   truncated in the pilot.
