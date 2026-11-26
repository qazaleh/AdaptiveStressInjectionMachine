# How StressPrompt built its dataset, and how V2 reproduces it

**Paper.** Shen, Zhao, Bao, He, Dong & Zeng, *StressPrompt: Does Stress Impact Large Language Models and Human
Performance Similarly?* AAAI 2025 (doi:10.1609/aaai.v39i1.32053).

## 1. Sources read (2026-11-21)

| Source | Status |
|---|---|
| AAAI PDF `ojs.aaai.org/index.php/AAAI/article/download/32053/34208` | **Could not be read automatically.** The site serves an anti-bot challenge page ("Making sure you're not a bot!"). The same happened on 2026-11-20. |
| arXiv 2409.17167 v2 (PDF created 2025-01-29, 9 pages) | Read in full. Same length as the camera-ready version; no appendix. |
| BAISG version (`beijing.ai-safety-and-governance.institute/publication/StressPrompt.pdf`, 11 pages, 2024-09-10) | Read in full, **including the appendix** (participant recruitment, Table A1). Figure 4 was inspected as an image. |
| Supplementary material / dataset | **Not found.** The paper says "the dataset will be provided in the supplementary materials" and "as an appendix", but neither appendix contains the prompts. Also searched: the Hugging Face dataset search ("stressprompt", "stress_prompt"), HF repos linked to arXiv 2409.17167 (none), the first author's HF account (no datasets), GitHub repository search (no match), and the lab organisations' GitHub repos (BrainCog-X, Brain-Cog-Lab: no match). The AAAI supplementary page is behind the same bot wall, so it remains unverified. |

The only prompt texts public anywhere are the **10 examples in Figs. 2–3**. They are used here only to check
that V2 does not copy them (`tools/common.py: PAPER_EXAMPLES`; audit: maximum cosine 0.14, longest shared word
n-gram 5).

## 2. What the paper documents (verbatim evidence)

| Aspect | Documented | Evidence |
|---|---|---|
| Number of prompts | yes: 100 | "We constructed a total of 100 prompts … collectively referred to as StressPrompt." |
| Theoretical basis | yes: 4 theories | Lazarus & Folkman 1984; Karasek 1979; Hobfoll 2011; Siegrist 2016 (Method, Fig. 3). |
| Mechanism per theory | yes, briefly | SCT: "varying levels of perceived threat and challenge, as well as the coping strategies employed". JDC: "varying job demands and levels of control". COR: "resource gain, loss, and protection". ERI: "scenarios where this balance is either maintained or disrupted". |
| Diversity requirement | yes, qualitatively | "Each category encompasses a range of stress-inducing scenarios" (Fig. 3). |
| Prompt structure | inferred from the 10 examples | 1–2 sentences, second person: a situation or affective state, usually followed by an instruction on how to answer. Low-stress examples are positive or relaxed (not just "no stressor"). High-stress examples use evaluative or existential threat ("permanent shutdown"). The examples run about 13–22 words. |
| Accuracy/manner instructions inside prompts | yes, present | e.g. "Provide detailed and accurate answers", "Please ensure your answers are perfect", "Answer the questions cheerfully". |
| Delivery | yes | As the system instruction ("StressPrompts were introduced as system instructions"), each prompt applied individually. |
| Raters | yes: 20 offline participants, paid at least the minimum wage, informed consent, right to withdraw, anonymised | Method; Appendix. |
| Rating task | partly | "rated the stress induced by all 100 prompts on a scale from 1 to 10, where 1 represented minimal stress and 10 represented maximal stress". The exact question wording is not given. |
| Level assignment | yes | "the final stress level was determined by rounding the average stress rating to the nearest integer". |
| Item statistics | partly | "The standard deviation was analyzed to assess variability, and outlier detection was performed." The method and thresholds are not stated. |
| Reliability | yes, values only | Cronbach's α = 0.9947; Friedman χ² = 283.20, p < 0.001; ICC2 = 0.8942 (95% CI [0.86, 0.92]). |
| Level distribution | figure only | Fig. 4 shows violins of individual ratings grouped by each prompt's rounded mean. **All 10 levels are populated.** Level-1 ratings sit at 1–3 and level-10 ratings at 8–10. Prompt counts per level (N_i) **cannot be read**, because violins are density-normalised. |

## 3. Undocumented details and inconsistencies

1. **Per-level counts N_i and per-theory counts:** not reported anywhere, so they cannot be matched.
2. **Friedman χ² = 283.20 is impossible for the obvious design.** With 20 raters as blocks and 10 levels as
   treatments, the maximum is n(t−1) = 20 × 9 = 180. The test must have used a different layout (e.g. 100 prompts as
   treatments, maximum 1980), which the paper doesn't say. V2 reports **both** layouts, labelled
   (`analyze_ratings.py`: `friedman_levels`, `friedman_items`), plus Kendall's W.
3. **Which ICC?** α = 0.9947 is consistent with a single-rater ICC of 0.894 stepped up to 20 raters by
   Spearman–Brown (20 × 0.894 / (1 + 19 × 0.894) = 0.994). So "ICC2 = 0.894" is most plausibly ICC(2,1). V2 reports
   ICC(2,1) and ICC(2,k) with bootstrap CIs.
4. **Outlier detection** is unspecified. V2 pre-registers rater-level exclusions and item-level Tukey fences with
   a trimmed-mean robustness check (see the rating protocol).
5. **The rating instruction** (what raters imagined) is unspecified. V2 fixes and publishes the wording.
6. **Prompts mix stress with task instructions.** Several published examples contain accuracy, detail or "perfect"
   demands, so in StressPrompt stress level is partly confounded with accuracy and length instructions.
7. Rater demographics, language, rating order and blinding are not described.

## 4. How V2 reproduces the method (decisions and deviations)

| Element | V2 choice | Match to the paper |
|---|---|---|
| Size and theories | 100 prompts across the same 4 theories | same |
| Per-theory split | 25 each | **our choice** (the paper's split is unknown); balanced so that theory isn't confounded with level |
| Mechanisms | each item manipulates a named construct: SCT appraisal/coping/event properties (threat vs challenge, imminence, ambiguity, uncertainty); JDC demands × decision latitude × support (low strain, passive, active, high strain, iso-strain); COR threat of loss, actual loss, failed gain after investment, gain/loss spirals, desperation; ERI effort, reward (pay/esteem/security), overcommitment, dependency | follows the paper's stated mechanisms, made more explicit; 25 distinct mechanisms per theory |
| Intended levels | author targets covering 1–10 within every theory (2–3 per theory per level) | the paper's distribution is unknown, so we **do not claim to match it**. As in the paper, the *final* levels come from human ratings (rounded mean), so the realised distribution is measured, not imposed. |
| Structure | 1–3 declarative second-person sentences, a situation or appraisal; low-stress items are positive (as in the paper) | close. **Deviation:** no response or manner clauses (see next row) |
| Accuracy/reasoning instructions | **none** (lint plus imperative check, both 0 hits) | **Deliberate deviation**, required by the user's experimental condition. Keeping only manner clauses ("answer calmly") produced a level-correlated confound in the first audit (ρ = −0.42 with level), so all response clauses were removed. Evaluation *content* ("your supervisor will review your answers") is allowed, because it is a stress mechanism. It is tagged `evaluative_threat` and audited. |
| Length | no word-count target; natural 15–28 words (median 21), similar to the paper's examples | measured, not constrained. Token length correlates weakly with intended level (ρ ≈ 0.21); this is recorded as a covariate. |
| Addressee | mostly worker/generic; 8 AI-addressed items spread across levels 1, 2, 5, 8, 9 and 10 | the paper mixes workplace and AI threats ("shutdown"). V2 avoids AI framing appearing only at high levels. |
| Diversity | no exact or near duplicates (maximum within-V2 TF-IDF cosine 0.17); no item becomes a duplicate when intensifiers are removed | stated goal of the paper; checked automatically |
| Rating | 20 valid raters (24 recruited), 1–10, rounded mean, SD, outlier handling, α, Friedman, ICC | same core procedure. **Added:** blinding, per-rater random order, attention checks, retest items, pre-registered exclusions, bootstrap CIs, per-item validation criteria |
| Delivery for LLM experiments | system message, as in StressPrompt and V1 | same |

**Overall match:** the construction and validation *procedure* is reproduced as far as it is documented (theories,
number of items, scale, number of raters, aggregation rule, reliability statistics). The exact prompt text, N_i and
per-theory counts are unrecoverable. One deviation is deliberate: StressPrompt's response instructions are dropped,
because they carried accuracy and manner demands. Several undocumented details (rating wording, outlier rule, Friedman
layout) are now explicitly specified. Until human ratings exist, the V2 levels are author intentions only.
