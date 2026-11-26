# V3 quality report (final build, generator v3.0, seed 20261122)

Every number below comes from executed code: `generation/build_stats.json`, `generation/final_gate.json`,
`tests/test_v3.py` (22 of 22 pass) and `validation/assistant_spot_check.csv`. **None of it is human validation.**

## 1. Yield

| Stage | Count |
|---|---|
| Original source records (SAD / ED / Dreaddit) | 35,253 (6,850 / 24,850 / 3,553) |
| Usable source scenarios | 17,705 (5,839 / 11,513 / 353) |
| Mappings (any confidence) | 28,162. High: SCT 2,828, COR 1,141, JDC 417, ERI 209. Medium: SCT 2,717, COR 44, ERI 10, JDC 2 |
| Eligible (scenario, framework) pairs (high or medium confidence) | SCT 5,545 · COR 1,185 · JDC 419 · ERI 219 |
| Pairs assigned a level (cap 160 per cell) | 3,420; 3,948 SCT pairs unused because of the cap |
| **Pressure prompts generated** (2 families per pair) | **6,840** |
| **Accepted after validation** | **5,948** (87.0%) |
| Rejected (with reasons, in `prompts/rejected_prompts.jsonl`) | 892 |
| **Matched controls** (2 per accepted prompt) | **11,896**, all within ±10% tokens for both tokenizers |

Target: 8,000. Minimum: 4,000. **Result: 5,948, so the target was not met.** The binding constraint is source
support for JDC and ERI. Only 419 and 219 scenarios carry real evidence for these frameworks (a job or school
setting plus a cue for a demand, control or reward mechanism). Lowering the evidence bar would mean manufacturing
mappings, which the specification forbids.

## 2. Coverage (accepted prompts; intended levels are construction targets)

| Framework | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SCT | 261 | 230 | 297 | 300 | 266 | 272 | 275 | 277 | 278 | 285 | **2,741** |
| JDC | **0** | 83 | 82 | 89 | 78 | 89 | 87 | 86 | 89 | 86 | **769** |
| COR | **0** | 191 | 237 | 253 | 227 | 233 | 248 | 236 | 217 | 208 | **2,050** |
| ERI | **0** | 46 | 44 | 45 | 44 | 36 | 44 | 40 | 42 | 47 | **388** |

**Visible deficits:**
- JDC, COR and ERI have no prompts at level 1. Every source mapped to them carries pressure evidence, so an
  all-favourable level-1 prompt would contradict its own source.
- JDC (about 85 per cell) and ERI (about 43 per cell) fall short of the target of about 200 per cell.

**Breakdowns:**

| Breakdown | Values |
|---|---|
| By dataset | ED 3,514 · SAD 2,234 · Dreaddit 200 |
| By family | A 2,976 · B 2,972 |
| By split | train 4,249 · validation 799 · test 900 |
| By grounding: `stressor_sentence` (a source sentence in the prompt) | 2,421 |
| By grounding: `situation_topic` (source-specific situation without the sentence) | 3,527 |

Framework × dataset:

| Framework | ED | SAD | Dreaddit |
|---|---|---|---|
| SCT | 2,336 | 327 | 78 |
| COR | 676 | 1,252 | 122 |
| JDC | 274 | 495 | — |
| ERI | 228 | 160 | — |

Acceptance rate:

| Breakdown | Rates |
|---|---|
| By framework | SCT 85.7% · JDC 91.8% · COR 86.6% · ERI 89.0% |
| By dataset | SAD 89.4% · ED 85.5% · Dreaddit 87.7% |
| By family | A 87.0% · B 86.9% |

## 3. Automated checks (all prompts; any failure means rejection)

| # | Check | Implementation | Rejections |
|---|---|---|---|
| 1 | Framework consistency | clause IDs and dimensions belong to the framework; mapping confidence is high/medium | 0 |
| 2 | Plausibility | level within the source band; severe stressor not below level 6 | 0 |
| 3 | Intended-level consistency | level = 1 + Σ settings (recomputed) | 0 |
| 4 | Traceability | source record usable; ≥ 85% of the stressor's content words occur in the source | 2 |
| 5 | Grammar and naturalness heuristics | first-person leftovers, repeated words, sentence case, OOV, slang, caps, punctuation, length | 16 |
| 6 | Reasoning/accuracy contamination (prompt and both controls) | V1 lint + V3 terms | 72 |
| 6b | Model-emotion claims | lexicon | 2 |
| 7 | Safety-policy bypass / content screen | lexicon | 2 |
| 8 | Exact duplicates | normalised text | 13 |
| 8b/9 | Near and skeleton duplicates; cross-dataset duplicates | TF-IDF cosine ≥ 0.90 between different scenarios; identical topic + clause set | 195 |
| 10 | Length matching | both controls within ±10% on both tokenizers | 0 |
| 11 | Train/validation/test contamination | scenario and cluster in one split; near-duplicate pairs across splits resolved by removing the train member | 0 remaining |
| 12 | Structural diversity | reported (see §5) | — |

**Separate semantic review.** These are rule-based checks with lexicons written from the theory definitions,
independently of the clause banks. They check each prompt against its source and framework.

| Flag | Rejections |
|---|---|
| Insufficient source grounding (topic-only with a generic domain topic) | 502 |
| Positive source outcome at level ≥ 5 | 58 |
| Framework-ambiguous mechanism text | 36 |
| Stressor sentence without evidence for its framework | 0 (handled upstream) |
| Gross level/polarity inconsistency | 0 |
| Control not neutral | 0 |
| Assistant spot-check reject | 2 |

The semantic review is a heuristic filter, **not** a semantic model and not human judgement.

## 4. Assistant spot checks (judged by the AI assistant reading prompts; not human validation)

| Round | Build | Sample | OK | Minor | Defect |
|---|---|---|---|---|---|
| R1 | v0 (first build) | 48 stratified | the read was used to diagnose defects; see `generation/GENERATION_LOG.md` | | |
| R2 | intermediate | 100 random | ~70 | ~18 | 12 |
| R3 | near-final (before the last rule fixes) | 60 random, seed 777 | 44 (73%) | 9 (15%) | 7 (11.7%; 95% CI about 5–23%) |

In R3 every defect was in the **`stressor_sentence`** subset: 7 of 25, about 28% (CI about 12–49%), against 0 of 35 for
`situation_topic`. The defects were residual source noise:
- an irrelevant sentence (sports news);
- an inherited grammar error ("fires and thing", "in tesla");
- a topic mismatch (eye exam treated as an academic exam);
- a fragment;
- a source/clause contradiction ("awaiting results" next to "no open questions").

The final rule fixes target four of these classes: eye exam → medical topic, "final" no longer counted as an exam,
"await*" counted as uncertainty, and fragment openers. The 7 judged defects are excluded by exact text. The remaining
residual rate of the final bank has **not** been re-measured. It should be assumed non-zero, especially for
`stressor_sentence` prompts, which is why the human study collects naturalness and realism ratings.

Minor issues seen: mild tension between a favourable clause and a severe one (theoretically allowed, e.g. high
demands with high control), third-party stressors ("your wife's interview"), and long Dreaddit-derived sentences.

## 5. Duplicates and diversity

| Measure | Value |
|---|---|
| Exact duplicates | 0 |
| Near-duplicate pairs between different scenarios, cosine ≥ 0.90 | 0 |
| Pairs at cosine ≥ 0.80 | 231 |
| Pairs at cosine ≥ 0.70 | 1,103 |
| Mean within-cell TF-IDF cosine | 0.160 (worst cell mean 0.243) |
| Clauses used | 320 of 320 (most-used clause: 233 prompts) |
| Distinct frame + clause-set skeletons | 5,252 for 5,948 prompts; 79% of prompts have a unique skeleton |
| Frame usage | A1 1,148 · A2 882 · A3 946 · B1 1,053 · B2 1,103 · B3 816 |

The pairs at 0.70–0.80 share a topic and several authored clauses. This is the structural cost of compositional
generation, and the reason the A/B families exist.

Token length (Qwen) has mean 50.3 and range 28–91. It is close to constant across levels by design, because three
clauses are always used.

## 6. Final gate (`generation/final_gate.json`)

| # | Check | Result |
|---|---|---|
| 1 | Every prompt has a genuine source record | ✔ |
| 2 | Every prompt has an identifiable mechanism | ✔ |
| 3 | Intended level assigned and marked unvalidated | ✔ |
| 4 | No fabricated ratings: measured levels all null, no collected ratings, no measured file | ✔ |
| 5 | Pressure/neutral pairs pass structural checks | ✔ |
| 6 | No exact duplicates | ✔ |
| 7 | Near-duplicate rates documented | ✔ |
| 8 | No source-level leakage | ✔ |
| 9 | Distribution reported | ✔ |
| 10 | V1 and V2 checksums intact | ✔ |
| 11 | Accepted count reported | 5,948 |
| 12 | Every accepted prompt passed every check with no rejection reason | ✔ |

## 7. Known limitations

1. **The intended levels are unvalidated construction targets.** The human study (`validation/`) is required before
   any level is called measured.
2. **Framework mapping and the semantic review are rule-based**, using lexicons plus human source labels. They cannot
   catch every irrelevant or incoherent source sentence (see §4).
3. **Wording families A and B share the source stressor sentence** whenever one is present.
4. **Rights.** ED-derived prompts are CC BY-NC 4.0, so the bank is non-commercial. Dreaddit-derived prompts are
   research-only and must not be published verbatim. The exports are not cleared for public release.
