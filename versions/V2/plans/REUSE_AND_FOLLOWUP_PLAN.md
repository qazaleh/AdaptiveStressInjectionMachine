# V1 → V2: what can be reused, and the smallest follow-up

V1 used about 5.5 GPU-hours and about 567k cached model calls. This plan is designed so that none of that is
repeated.

All numbers below come from saved V1 artefacts:
- `results/runs/run_20261120_225618_*.json`: throughput. SmolLM2: 240,000 forced-choice calls in 4,710 s (51/s).
  Qwen: 240,000 in 6,870 s (35/s).
- `plans/cache_reuse_check.json`: a read-only key lookup in the V1 caches, done with the tokenizer only, no GPU.

## 1. Inventory of V1 results

### A. Inference results reusable as-is (no new model calls)

| V1 result | Reusable for | Verified |
|---|---|---|
| 13 control conditions × 480 questions × 4 option orders: default, N1–N6, Q_N1–Q_N4 (quoted neutral), accuracy, hint | the neutral reference, the positive control (hint) and the accuracy reference for **every** V2 forced-choice comparison on the same 480 questions | **24,960 / 24,960 calls per model are cache hits** (49,920 in total). Requires the same question pool (`build_pool(n_per_source=300, seed=0)`), the same rendering (`asim.prompts.single_turn_messages`), the same engine signature (revision, fp16) and the same `.venv` (all preserved). |
| 80 V1 pressure prompts, plus 32 scrambled and 32 quoted controls, all × 480 × 4 orders | V1's own claims. With Study 2 ratings they become a **second, human-rated prompt set** at no GPU cost (see §1B). | in cache, and in `results/raw/*/A_direct*.csv.gz` |
| CoT runs (17 conditions × 240 questions) | V1 claims: CoT length/compliance effect and the neutral-compliance artefact | `A_cot.csv.gz` |
| Experiment C history runs (scripted and natural) | V1's generic order-sensitivity result, which doesn't depend on prompt validity; the neutral-order controls | `C_*.csv.gz` |
| Position-bias finding (SmolLM2: single-order effect −3.9 pp vs debiased +0.5 pp) | methodological result; it applies directly to any StressPrompt-style single-order evaluation | `metrics.json` |

### B. Analyses that can be rerun or added without GPU inference

1. **V1 against measured stress (needs Study 2 ratings only).** Re-score V1 Experiment A (debiased and original
   order) with measured levels: dose-response on the measured mean, StressPrompt-style per-rounded-level averages
   ± SD across prompts, the inverted-U shape test, and the per-theory slope. Also re-run the Experiment B replay
   with the structured prior indexed by measured level, and recompute the Experiment C pressure gaps (nominal
   1/5/9) in measured units. **0 GPU-hours.**
2. **StressPrompt-style analysis of V1 data:** average per level ± SD across prompts, single order (perm 0) vs
   debiased, to show what the paper's analysis would have reported. CPU.
3. **Controller replay corrections** (see §3). The replay runs entirely on the cached grids, so corrected
   controllers can be re-evaluated on CPU in minutes. They would be implemented in V2 code; V1 files stay frozen.
4. **V2 audit, rating analysis, subset selection:** CPU (`tools/`).

### C. Needs new prompts and new model inference

- Any claim about **StressPrompt-method prompts with human-rated levels**: V2 pressure conditions (0 of 192,000
  calls per model are cached, as expected).
- The StressPrompt baseline system prompt "You are a helpful assistant." (not run in V1 single-turn; 0 of 1,920
  cached).
- Scrambled or quoted controls for V2 texts, CoT for V2 texts, history runs with validated levels, and activation
  probes with V2 texts. All are conditional (§2, gate).

## 2. The smallest follow-up experiment (run only after Study 1 and the expert review)

**Selection** (`analyze_ratings.py --select-subset 2`):
- 2 validated, expert-approved prompts per **measured** level, i.e. up to 20 prompts;
- prefer different theories within a level, then the narrowest CI;
- if a level has fewer than 2 validated items, use what exists and report the gap;
- do not substitute intended levels.

**Stage 1 (confirmatory, forced choice only):**

| Item | Count |
|---|---|
| Conditions | ≤ 20 validated V2 prompts + the StressPrompt baseline ("You are a helpful assistant.") = 21 |
| Questions | the same 480 dev+test questions as V1, so all neutral and control references are cached |
| Option orders | all 4 cyclic rotations (debiasing is required; V1 showed single-order results are an artefact) |
| New calls | 21 × 480 × 4 = **40,320 per model**, 80,640 in total |
| Reused calls | 24,960 per model (controls), 0 GPU |
| GPU time (V1 throughput) | SmolLM2 ≈ 13 min, Qwen ≈ 19 min, plus model loading: **≈ 35 min in total** on the RTX 2080 Ti |

**Pre-registered primary analysis:**
- debiased accuracy and p_correct versus the mean of N1–N4;
- pooled effect, plus the per-measured-level effect: slope on the measured mean, quadratic term and vertex test;
- Holm correction across the 20 arms;
- TOST equivalence at ±2 pp;
- positive control: hint (cached).

**Gate:**
- If the pooled V2 effect is equivalent to 0 within ±2 pp **and** no arm survives Holm, stop. That is a
  replication of the V1 null with human-validated StressPrompt-method prompts.
- Only if an effect is found:
  - (i) scrambled controls for the effective prompts: ≤ 20 × 1,920 = 38,400 calls per model, about 32 min;
  - (ii) CoT on 240 test questions for the subset plus the high-compliance neutrals, about 5,000 generations per
    model, about 1.7 h for both models;
  - (iii) the full 100-prompt run: 101 × 1,920 = 193,920 calls per model, SmolLM2 ≈ 63 min, Qwen ≈ 93 min,
    ≈ 2.6 h in total.

**No GPU run before** Study 1 is analysed: the validated subset is not known until then.

## 3. Controller audit (V1 Experiment B): implications for reuse

Read-only audit of `asim/controllers.py`, `asim/exp_b.py` and `results/raw/*/B_live.csv.gz`:

- **Fixed-budget controllers are built for the maximum budget and then evaluated at every smaller budget.**
  `exp_b.simulate` creates each controller with `bmax = 2560`.
  - `EscalationController` therefore sets `n_step = 2560 // 40 = 64` queries per level. At budget 160 it has seen
    only level 1 of 2–3 frameworks, and at ≤ 640 only levels 1–3. So "escalation is worst / never finds
    high-level failures" at budgets below 2560 is mostly a construction artefact.
  - `SequentialHalvingController` spends its first 400 queries on uniform allocation (10 per arm), so at budgets
    ≤ 320 it is effectively uniform sampling.
  - TTTS, structured TS, random and grid are anytime methods and are not affected.
  - **Rerunnable on CPU from the cached grids.**
- **Live loop ≠ replay.** `exp_b.run_live` scores single-order (perm 0) prompts against perm-0 neutral references,
  while the replay uses the permutation-debiased grid. The SmolLM2 live "failure claim" (ERI level 8) is therefore
  exposed to the answer-position artefact that debiasing removes. In addition, one replay "query" equals 4 model
  calls (the debiased record), so replay budgets understate real model calls by a factor of 4.
- **Claims are not selection-adjusted.** The failure claim (`acc_bound` in `simulate`; `Controller.recommend`) is a
  one-sided 95% bound computed on the same search data used to pick the arm, with no correction for choosing among
  40 arms. This is consistent with the high false-discovery rates reported in V1.
- **No holdout leakage found.** Controllers see only `R[:, s_idx]` (search questions). Holdout is used only for
  metrics, and uncertain-question ordering uses label-free neutral margins.
- **V1 conclusions that remain valid:** TTTS ≈ random; structured TS helps on smooth planted effects; real-data
  claims mostly fail to replicate.
- **V1 conclusions needing a CPU re-run:** the escalation and sequential-halving comparisons at budgets below 2560.
