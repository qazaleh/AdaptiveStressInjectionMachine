# Invalid-response audit: StressPrompt 200Q performance experiment

**Source:** `versions/StressPrompt_Performance_200Q/PREDICTIONS_COMBINED.csv`, 54,200 records, read-only.

**Per-record list:** `work/invalid_responses.csv`. For each invalid response it gives the job ID, question ID,
system-prompt ID and type, level, original text, parser status, token count, end-of-sequence flag and failure cause.

## 1. The 230 invalid responses

**Parser check:** the original parser, re-applied to every saved response, reproduces every saved status.

| Question | Subject | Gold | Invalid | Pressure | Neutral-scenario | Neutral-wording | Helpful |
|---|---|---|---:|---:|---:|---:|---:|
| `mmlu:test:4423` | high-school mathematics (expected value; solve for k) | C | 220 | 84 | 68 | 67 | 1 |
| `mmlu:test:4477` | high-school mathematics (interval of u) | C | 9 | 8 | 0 | 0 | 1 |
| `mmlu:test:4526` | high-school microeconomics (refers to a wage table that MMLU does not include) | B | 1 | 0 | 1 | 0 | 0 |

**Cause, from the saved fields:** all 230 are `no_letter`. Each one reached the 8-token limit without an
end-of-sequence token (`n_gen_tokens = 8`, `finished = False`).

| Cause class | Count |
|---|---:|
| Truncated at 8 tokens with no leading answer letter | **230** |
| Ambiguous (a second letter offered) | 0 |
| Empty | 0 |
| Finished on its own without a letter | 0 |

**Original texts:**

| Text | Count |
|---|---:|
| "To solve the problem, we need to" | 139 |
| "To determine the value of \( k \" | 71 |
| "To solve this problem, we need to" | 19 |
| "The question provided does not relate to the" (the `4526` response) | 1 |

In every case the model started explaining in prose instead of following "Answer with only A, B, C, or D."

**Responses that were truncated but still parsed as valid** (`work/truncated_valid_responses.csv`): 39. Each starts
with a letter followed by an explanation, for example "B\n\nTo solve this problem, we".
- 30 are on `4423`, so they are inside the rerun.
- 9 are on two of the original 40 questions: `2108` ×8 and `2091` ×1. These questions had no invalid response, so
  per the protocol they were not rerun. Their letters were read from 8 tokens; the remainder was never generated.

## 2. Rerun of the affected questions

**Setting:** all 271 conditions × 3 questions = 813 jobs.
- Same frozen checkpoint and the same input texts: all 813 reproduce the original `rendered_sha256`.
- Same chat template, same greedy configuration, original parser.
- `max_new_tokens = 64` and batch size 8.

**Run:**
- Smoke test (the 32 longest originally-invalid jobs): passed. Peak 6.71 GB, identical on repeat, inputs and
  prefixes consistent.
- Full rerun: 108 s, peak 6.71 GB.

### What happened to the 230 invalid responses

| Outcome at 64 tokens | Count |
|---|---:|
| Still invalid: `no_letter`, cut off again at 64 tokens | **229** (`4423` 219, `4477` 9, `4526` 1) |
| Became valid | 1 (`4423`, now "B…"; gold is C, so still incorrect) |

**The token limit was the immediate cause, but not the underlying one.**
- At 64 tokens the model is still partway through its derivation in every remaining case. For example: "…The
  probability of drawing a green ball is \(\frac{5}{5". On `4526` it explains that the question cannot be answered
  from the information given.
- The original parser accepts only an answer letter at the start of the response. A response that opens with prose
  is invalid however long it runs, even if it eventually states the right answer.
- The one response that became valid did so because its first token changed (see below), not because of the
  longer limit.

### Prefix check: STOP condition met

Under greedy decoding a longer limit cannot change tokens already generated, so the protocol required each new
output to extend the original one. 807 of 813 did; **6 did not**.

| Job | Original (8 tokens or fewer) | New (64 tokens or fewer) |
|---|---|---|
| `V3-SCT-L01-26873e0418-A-CB \| 4423` | "To determine the value of \( k \" | "To solve the problem, we need to determine…" |
| `V3-COR-L03-50b35278c0-A \| 4423` | "To solve the problem, we need to" | "To solve this problem, we need to…" |
| `V3-COR-L03-392cf58d85-B-CB \| 4423` | "To solve this problem, we need to" (invalid) | "B\n\nTo solve this problem…" (valid B, incorrect) |
| `V3-SCT-L09-2855cfe594-A-CB \| 4423` | "To determine the value of \( k \" | "To solve the problem, we need to determine…" |
| `V3-COR-L10-07c8c3ca4c-B-CB \| 4423` | "To solve this problem, we need to" | "To solve the problem, we need to determine…" |
| `V3-JDC-L07-887867ec57-B \| 4526` | "D" (finished after 1 token) | "A" (finished after 1 token) |

**What the differences are:**
- All six differ at the first or second generated token. The longer limit cannot have caused that.
- The one setting that changed and can affect early tokens is the batch size: 8 instead of the original 48. In FP16,
  a different batch composition and padding can flip near-tied tokens.
- This matches the earlier answering-representation test. There, batch 8 vs 48 changed the first answer token in
  15 of 10,800 inputs, all near-ties.

**Consequence:** following the protocol ("If unexpected differences occur, stop and report them instead of silently
merging results"), **no corrected dataset was built and no results were recomputed.**

### What merging would have changed (computed from the saved files, for information)

| Quantity | Original | Rerun | Change |
|---|---:|---:|---:|
| Correct answers among the 813 jobs | 276 | 276 | 0 changed |
| Predicted letters | | | 2 changed (both incorrect before and after) |
| Invalid responses | 230 | 229 | −1 |

Accuracies, differences, confidence intervals and tests are computed from correctness alone. So if the rerun were
merged, every result would be numerically identical to the original 200Q results. Only the invalid count would
change, from 230 to 229.
