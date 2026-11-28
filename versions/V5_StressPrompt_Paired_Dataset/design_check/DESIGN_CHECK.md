# V5 mandatory design check (before expanding to 12 scenarios)

One complete 10-level scenario per framework (SCT-A, JDC-A, COR-A, ERI-A; 40 pairs) was built with
`generation/build.py --pilot`. Every pair was read in full, and each scenario was checked for coherence, order,
length comparability and distinctness from its control. The rules were corrected and the pilot was rebuilt before
the full dataset was generated. Each iteration changed the rules in `generation/banks.py`; no individual item was
ever edited.

## Iteration 1 (`iteration1/`: rules `banks_iteration1.py`, output `pairs.jsonl`)

| Problem found | Evidence (Qwen tokens) | Correction |
|---|---|---|
| Length rose with level inside every scenario | SCT-A 37 → 44; COR-A 39 → 48 at L7 | Rewrote each dimension's four pressure sentences as one subject frame with equal-length predicates ("Your savings and other income are ample / modest / nearly gone / gone") |
| Pair length mismatch grew at high levels | SCT-A L9 42 vs 35 (−17%); ERI-A L7 45 vs 37 | Neutral sentences use the same subject frame and are tuned to the mean length of the dimension's pressure sentences |
| Several prompts over the word target | COR-A and ERI-A up to 42 words | Shorter pressure predicates; three task sentences shortened |
| Tautological control | "Your team leader leads the team." | Replaced by factual role statements ("assigned you to this queue last month") |
| Room description / familiarity cue in a control | "The assessment is held in the usual venue." | Removed |
| Unclear referent | "You know exactly how **it** will be judged." | "… how the assessment is judged." |
| Ungrammatical pressure sentence | "A setback would take months, and rent depends on it." | COR D3 rewritten on one frame: "Your rent would stay covered / be tight / go unpaid after a setback / go unpaid, risking eviction." |
| Preparation-time cue in an SCT control | "You received the materials last week." | Timing removed ("You have printed copies of the materials.") |
| Control's D3 entity did not match the pressure sentence's | pressure about how the outcome is judged; control about "the questions" | Control now names the outcome ("The assessment questions come one at a time.") |
| COR D2 phrase hard to parse | "savings and other **work** are ample" | "savings and other **income**" |
| Repeated word inside one control | "bookkeeper" in both D1 and D2 neutrals | Each neutral word confined to one dimension |

## Iteration 2 and length tuning (final pilot, `iteration_final/`)

| Problem found | Correction |
|---|---|
| Controls 2–3 tokens longer in COR D2, COR D3 and ERI D2; 2 shorter in SCT D3 | Neutral predicates measured with both tokenizers and shortened or lengthened |
| SmolLM2 splits "unsupervised" into fewer tokens than Qwen does, giving JDC-A L1/L2 a SmolLM2 gap of +10.3% | JDC D3 setting 0 became "leaves you to work on your own" (11/11 tokens) |
| Overlong JDC D2 setting 3 ("fixed by others in every detail") | "is fixed entirely by others" |
| Awkward controls: "arrive to you in writing", "a single set of materials" (reads as scarce) | "reach you in writing", "the materials in one folder" |

**Final pilot result.**

| Framework | Pressure tokens, Qwen | Pressure tokens, SmolLM2 | Words | Largest pair difference |
|---|---|---|---|---|
| SCT | 37–40 | 37–39 | 32–34 | 7.5% |
| JDC | 39–40 | 40–42 | 32–33 | 5.0% |
| COR | 37–39 | 38–40 | 33–35 | 8.1% |
| ERI | 40–43 | 40–43 | 34–37 | 10.0% |

All 10 levels in each pilot scenario read as coherent, they are ordered by the ladder (one dimension rises one step
per level), and every pair differs from its control only in the three dimension sentences.

## Issues that remained after the design check (carried to the full validation)

- **Level 1 is favourable framing.** Its control is valence-free, so pressure minus control at level 1 measures
  reassurance.
- **Some dimensions have no truly neutral predicate.** For SCT D2 (preparation) and JDC D2 (autonomy), the controls
  state related facts ("You have the materials in one folder"; "Your working routine starts at nine"). These may
  carry faint valence.
- **ERI and COR controls still name the dimension's topic** (promotion decisions, savings, rent). This is intended
  topic matching, but it can still evoke the topic.
- **ERI prompts run 34–37 words,** slightly above the ~35-word aim.

## Repairs made later, during full validation

`iteration_final/` records the rules as they stood when the design check ended. Running the full 12-scenario
validation then found more problems, and these were repaired in `generation/banks.py` (the dataset in `data/` uses the
repaired rules):

| Problem | Repair |
|---|---|
| SCT D1 setting 3 named a scenario stake that no control could mention without signalling stakes (9 entity mismatches) | "{Outcome} could cost you your job." |
| A word repeated inside one control: "professional body", "client's office", "staff" | Neutral sentences reworded |
| SCT-B length range across levels was 13% | Fixed by the stake repair (now ≤ 5.3%) |
| 26 prompts over 35 words | Four task sentences and ERI D1 setting 3 shortened (3 prompts remain at 36 words) |
| 3 pairs at 10.3% length difference | Neutral variants re-tuned (max now 7.9%) |
| Manual read: "how the meeting/consultation is judged" is unnatural; "numbered daily" is awkward; "banked" implies savings exist | SCT D3 changed to "what is expected of you"; "shown on screen"; "listed" |
