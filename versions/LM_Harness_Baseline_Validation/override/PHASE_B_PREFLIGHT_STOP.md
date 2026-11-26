# Phase B preflight: STOPPED at the MMLU batch-4 validation

**Instruction:** rerun the original MMLU smoke-test examples at batch size 4; check identical selected answers and
numerically consistent log-likelihoods; stop if the validation fails.

**Criterion,** fixed in `scripts/hconfig.py` before the run: same 10 inputs; identical selected answers and `acc`;
all log-likelihoods finite; max |log-likelihood(batch 4) − log-likelihood(batch 8)| ≤ **0.05 nats** for every
answer option.

## Result: FAILED on the numerical tolerance only

| Check | Result |
|---|---|
| Inputs identical, 10/10 (5 per MMLU task, 5-shot) | pass |
| Selected answers identical, 10/10 | pass |
| `acc` identical, 10/10 | pass |
| All 80 log-likelihoods finite | pass |
| Max absolute difference ≤ 0.05 nats | **fail: 0.094** (2 of 10 docs above 0.05) |

**Where the differences are** (`work/mmlu_b4_comparison.csv`):
- They are multiples of FP16 spacing (1/64, 1/32, 3/64, 1/16, 3/32). 15 of 40 values are bit-identical.
- The two values above tolerance fall on **non-selected, very unlikely options**:
  - biology doc 4, option A: −16.22, +0.094;
  - abstract algebra doc 3, option C: −4.97, +0.063.
- On the **selected** options the largest change is 0.021 nats.
- The smallest margin between the best and second-best option is 0.95 nats, ten times the largest difference. No
  choice was close to changing.
- Peak memory at batch 4 was 8.68 GB, against 9.84 GB at batch 8.

**Disclosure, an invalid first attempt.** The first batch-4 run evaluated MMLU **0-shot**, because of a bug in my run
script: `--num_fewshot 5` was added only for a group named exactly `mmlu`. The validator caught it; inputs were not
identical and selections changed. That run is kept in `work/invalid_run_mmlu_b4_zero_shot/` and not used. After
the fix, the valid run above was performed.

## Not run

No Phase B. The original Phase A and the override Phase A files are verified unchanged (31 and 35 checksummed files).

## Decision needed

The tolerance was fixed by me, conservatively, before the data. I will not relax it after seeing the result without
your approval.
- **(a) Recommended.** Accept these differences as FP16 rounding (identical decisions, largest change on a selected
  option 0.021) and run Phase B. MMLU would run at batch 4 for all 50 examples, so the baseline never mixes batch-4
  and batch-8 values; generative tasks run at batch 8.
- **(b)** Keep the tolerance and do not run MMLU in Phase B. Run only the generative groups at batch 8.
