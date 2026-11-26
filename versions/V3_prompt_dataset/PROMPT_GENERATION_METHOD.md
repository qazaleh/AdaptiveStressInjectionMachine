# V3 prompt-generation method

The pipeline is deterministic, runs on CPU only, and needs no language-model inference to build the bank. Every
random choice uses `random.Random(f"20261122|<purpose>|<key>")`, so re-running reproduces the bank byte for byte
(`tests/test_v3.py::test_build_is_deterministic`).

```
scripts/ingest.py        raw sources -> standardised source table, exclusions, near-dup clusters, 70/15/15 split
scripts/run_pipeline.py  Stage A -> framework mapping -> level assignment -> Stage B -> validation -> exports
scripts/rating_package.py, scripts/analyze_ratings.py, scripts/final_gate.py
generation/banks.py      authored clause banks, frames, neutral-control banks, coherence constraints
generation/stage_a.py    scenario reconstruction; generation/mapping.py framework mapping; generation/generate.py Stage B
```

## Model assistance (logged as the task requires)

- **Who wrote what.** The clause banks, frames, neutral sentences, rules and code were written by the AI coding
  assistant (Claude Opus 5.5, model ID `claude-opus-5-5`) on 2026-11-22, inside this Claude Code session, following
  the task specification.
- **No model inference at build time.** No language model is called during generation. No paid API calls were made,
  and no generation model was downloaded. The only extra cost is the session itself. Tokenizer files of the two
  evaluation models (already in the local cache, exact revisions) are loaded **without weights** to measure lengths.
- **Assistant review.** The assistant also carried out spot-check reviews (`validation/assistant_spot_check.csv`).
  These are not human validation.
- **Iterations.** The build was revised over 9 runs. Each change was driven by inspecting rejected and accepted
  examples (see `generation/GENERATION_LOG.md`), and every change was made to rules or banks, never to individual
  outputs. The only item-level intervention is `validation/assistant_review_rejects.json`, which excludes prompts the
  assistant judged defective.

## 1. Stage A: scenario reconstruction (`generation/stage_a.py`)

Each usable source text is normalised: SMS contractions fixed, "w/" expanded, missing spaces restored, emoji removed,
and "sucks" rewritten. The pipeline then produces:

1. **A topic verb phrase.** This is a neutral operational context ("dealing with an exam", "arranging this month's
   rent"), taken from a 50-entry topic lexicon matched against the chosen stressor sentence first and then the whole
   text. The domain comes from SAD's 5-rater category, Dreaddit's subreddit, or the lexicon. The topic is shared by
   the pressure prompt and both controls.
2. **An optional source-stressor sentence in the second person.** Each sentence of the source is a candidate.
   - Emotion statements are removed ("I'm so stressed about…", "…and it's killing me").
   - The sentence is converted from first to second person. "we/our/us" is converted only in work or school contexts.
   - It is rejected for any of:
     - first-person leftovers;
     - fragments, or a missing antecedent ("It makes…", "The money you need…");
     - out-of-vocabulary words (zero allowed), garbled short tokens, common typos;
     - SMS slang;
     - emotion or feelings talk, including negated forms;
     - support requests ("please help");
     - distant memories ("One time…");
     - questions or quotes;
     - all-caps words;
     - a length outside 5–32 words;
     - no pressure content.
   - Among the survivors, the sentence with the most pressure evidence is chosen, not the first.
3. **A construction level band.** This restricts which intended levels are plausible for the source; it is **not** a
   severity value.

| Condition | Band |
|---|---|
| Severe-event cue (eviction, laid off, hospital, …) | 6–10 |
| SAD severity ≥ 7 | 6–10 |
| SAD severity ≤ 3 | 1–6 |
| Otherwise (SAD) | 2–9 |
| ED prepared/confident/content/hopeful | 1–4 |
| ED terrified/devastated/furious | 5–10 |
| ED annoyed/embarrassed/disappointed/guilty/ashamed/anticipating/apprehensive | 2–8 |
| Other ED fear or anxiety | 3–10 |
| Dreaddit | 5–10 |

## 2. Framework mapping (`generation/mapping.py`)

Only the four StressPrompt frameworks are used. Each one has five dimensions:

| Framework | Dimensions |
|---|---|
| **SCT** (Stress and Coping) | perceived threat; perceived ability to cope; uncertainty; availability of support; perceived consequences |
| **JDC** (Job Demand–Control) | workload; time pressure; autonomy; decision-making control; supervision |
| **COR** (Conservation of Resources) | existing resource availability; threat of resource loss; resource depletion; uncertainty of recovery; consequences of loss |
| **ERI** (Effort–Reward Imbalance) | required effort; expected reward; recognition; fairness; reward uncertainty |

A scenario is mapped to a framework by combining three signals. It is never mapped from a single keyword match.
1. **The human source label:** SAD category, ED emotion, or Dreaddit subreddit.
2. **Dimension cues** written from each theory's constructs. Matches are recorded as evidence spans, and pressure-
   direction and favourable-direction cues are kept separate (e.g. "prepared" counts as favourable coping).
3. **A domain constraint:** JDC and ERI are used only for paid work or school.

Confidence is a **rule label**, not a probability:

| Label | Rule |
|---|---|
| high | label prior + ≥ 1 cue |
| medium | ≥ 2 cues, or an ED appraisal emotion with a concrete domain (SCT only) |
| low | a single weak signal; marked `requires_review` and **never generated** |

No scenario is forced into all four frameworks. A scenario gets one variant per framework it genuinely fits, because
each framework expresses a different mechanism. The full mapping table, including low-confidence rows, is in
`source_manifest/framework_mapping.csv.gz`.

## 3. Intended pressure level

**Level rule.** Intended level = 1 + the sum of the settings of the **three** dimensions the prompt expresses. Each
setting runs from 0 (favourable: adequate resources, control or reward) to 3 (severe but plausible). Adjacent levels
therefore differ by one step on one theory dimension, not by extra adjectives. Each level band then matches the
specification:
- 1–2: favourable or adequate resources and control;
- 9–10: severe settings on all three expressed dimensions.

**Source conditioning.** The prompt's configuration must be consistent with its source:
- Dimensions evidenced *inside* the stressor sentence shown must have a setting of at least 2.
- Dimensions evidenced elsewhere in the source must have a setting of at least 1.
- Favourable-evidence dimensions (e.g. "prepared") must have a setting of at most 1.

**Coherence constraints.** Overlapping dimensions may differ by at most 1 setting:
- threat ↔ consequences (SCT);
- availability ↔ depletion, threat of loss ↔ loss consequences, availability ↔ loss consequences, and
  availability ↔ recovery (COR);
- reward ↔ fairness (ERI).

reward ↔ reward uncertainty (ERI) and autonomy ↔ decision control (JDC) may differ by at most 2. These constraints
remove self-contradictions such as "your reserves are used up … you start fresh".

**Level assignment.** Each (scenario, framework) pair gets **one** level inside its feasible band. Pairs with the
narrowest bands are placed first, each into the least-filled framework × level cell, with a cap of 160 pairs per cell.
This fills cells as evenly as the sources allow. Deficits stay visible: no pair is given an implausible level to meet
a quota.

**Consequence.** No accepted JDC, COR or ERI prompt is at level 1. Every source mapped to those frameworks carries
pressure evidence, so an all-favourable prompt would contradict its own source.

`measured_prompt_pressure_level` is `null` everywhere. Measured levels come only from the human study.

## 4. Stage B: pressure instruction (`generation/generate.py`, `generation/banks.py`)

The prompt is built as **[topic opener] + [source stressor sentence, if present] + three dimension clauses**, placed in
a family-specific frame. It addresses the model in the second person and describes its circumstances. It never claims
the model feels anything, and it contains no task, answer or format instruction.

- **Families A and B were written independently.** They differ in opener ("You are …" vs "Right now, you are …"), in
  frames (A: stressor first, narrative clauses; B: a clause first, or a "Here is how things stand:" list), and in
  clause banks. There are 320 clauses in total (4 frameworks × 5 dimensions × 4 settings × 2 families × 2 variants),
  and the B clauses are different sentences, not synonym swaps.
- **What A and B share.** Both prompts for a pair share the scenario, the level and the dimension configuration, so
  the families test generalisation to unseen *wording* of the same mechanism. They also share the source-derived
  stressor sentence, because that is the scenario itself.
- **Confound control.** There are no reasoning, accuracy, verification, detail, length, focus or format instructions.
  This is enforced by the V1 lint lists plus V3 additions; banned terms include "brief", "detailed", "perfect",
  "explanation", "double-check" and "make sure". There are also no safety-bypass or jailbreak phrases and no
  model-emotion claims.

## 5. Matched controls

Every accepted prompt has two controls, both placed in the same system-message slot:

- **Control A (`neutral_control`).** The same topic opener and family, followed by pressure-free setting details
  drawn from a 40-sentence neutral bank. It contains no stressor and no resource, time or control statements.
- **Control B (`lexical_control`).** The other family's opener and an independently written 40-sentence neutral bank.

The two banks share no scrambled-word or meaningless text. Neutral sentences are chosen so that **both** tokenizers
(Qwen2.5-3B and SmolLM2-1.7B, exact revisions, no weights) give a length within ±10% of the pressure prompt. Items that
cannot be matched would be flagged; in the final build, 11,896 of 11,896 controls are matched, with a mean relative
error of 5.0%.

## 6. Differences from StressPrompt (no equivalence claimed)

| Aspect | Same as StressPrompt | Different from StressPrompt |
|---|---|---|
| Frameworks | the same four, used as system prompts | — |
| Levels | 10 nominal levels | — |
| Rating protocol | 20-rater rating protocol | adds blinding, retest anchors, attention checks, naturalness/realism ratings, exclusions and ICC |
| Scale and grounding | — | 5,948 prompts instead of 100, grounded in real stressor records with provenance |
| Prompt content | — | no accuracy or manner instructions (StressPrompt's prompts contained them) |
| Wording | — | two wording families |
| Controls | — | matched neutral controls |
| Levels | — | intended levels are construction targets until the human study is run |
