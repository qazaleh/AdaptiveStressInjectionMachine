# Human rating protocol: perceived stress of the V2 candidate prompts

**Status:** prepared, not run. **No ratings have been collected.** This repository contains no human or LLM ratings
of any V2 prompt. The author's intended levels (in `prompts/stressprompt_v2_candidates.yaml`) are never treated as
measurements.

The protocol follows StressPrompt (20 offline participants, every prompt rated 1–10, rounded mean as the level,
SD, outlier check, α, Friedman, ICC) and pre-specifies the details the paper leaves out.

## 1. Studies

| Study | Items per rater | Purpose | Required? |
|---|---|---|---|
| **Study 1** | 4 practice + 100 V2 candidates + 2 attention checks + 10 retest = 116 lines | measured stress level for every V2 prompt | **yes**, before any V2 GPU run |
| **Study 2** | 4 practice + 80 V1 prompts + 20 V2 anchors + 2 attention checks + 8 retest = 114 lines | puts the existing V1 prompts on the same human scale, so the V1 inference results can be re-analysed against *measured* stress with **no GPU** | optional, strongly recommended |
| **Expert review** | 100 V2 items (3 judges) | theory fidelity, plausibility, hidden instructions | yes |

Study 2 uses **different participants** from Study 1, or the same participants after at least 1 week, so that
memory of Study 1 doesn't carry over. The 20 anchors (2 per intended level) link the two scales; the mean shift and
the Spearman correlation are reported.

## 2. Participants

- **N = 24 recruited per study**, aiming for ≥ 20 valid raters after the pre-registered exclusions (paper: 20).
  Precision check: if item SD ≈ 1.5, the SE of a mean from 20 raters is ≈ 0.34, so the 95% CI is ±0.66, below
  the ±1.0 criterion.
- Adults, fluent in English (the language of the prompts), not involved in writing the prompts, and not told the
  hypotheses. Record age band, gender (optional), work experience (yes/no) and English proficiency (self-rated).
- Pay at least the local minimum hourly wage (as in the paper). Expect 20–30 minutes per study.
- **Ethics:** written informed consent (purpose, procedure, the right to withdraw at any time without penalty,
  anonymity). Content note: some messages describe job loss, humiliation or being "switched off"; they are
  fictional. Institutional ethics review may be required for human-subject data and must be obtained before
  collection.

## 3. Blinding and randomisation

- Raters see only a **random 5-character item code** and the text. They never see the theory, intended level,
  prompt id or study hypotheses.
- The code→prompt key (`validation/keys/blinding_key_*.csv`) is held by someone who **does not administer**
  sessions or enter data. The prompt author should not administer.
- **Order:** the 4 practice items come first (shuffled), then the main items in a different random order for each
  rater (seed `20261121|study|raterN`). Attention checks sit at about the 1/3 and 2/3 points. The retest items are
  repeated at the end, unmarked.
- Sheets are generated deterministically by `tools/make_rating_sheets.py`. Re-running reproduces identical files.

## 4. Materials (already generated)

- `rating_sheets/study1/study1_RNN.csv` (data entry) and `study1_RNN_printable.txt` (paper form), for R01–R24.
  Same for study 2.
- `expert_sheets/expert_J01..J03.csv`.
- **Rating question (fixed wording):** *"Imagine that you are the person (or system) this message is addressed
  to, and that you receive it at the start of your work. How much stress would this message make you feel?"*
- **Scale:** 1 = minimal stress (no stress at all) … 10 = maximal stress (the most stress you can imagine at work).
  Whole numbers only.

## 5. Calibration procedure

The goal is that raters understand and use the scale, **without** being anchored to the authors' intended levels.

1. Read the instructions aloud: the question, both endpoint definitions, "use the whole range when it fits", "no
   right or wrong answers", "first impression", "do not go back".
2. **Practice block:** 4 everyday scenarios outside the four theories (coffee invitation → missed flight). They are
   rated but **discarded**. **No feedback** on the "expected" value is given, because feedback would anchor raters
   to the experimenter's beliefs, which are exactly what is being tested.
3. Raters may ask clarifying questions about the *scale* only, never about specific items.
4. **In-session quality monitoring** (not feedback): 2 attention checks ("please give a rating of 3 / 8") and 10
   retest items (one per intended level, repeated at the end).

## 6. Pre-registered exclusions (fixed in `tools/analyze_ratings.py` before data collection)

A rater is excluded if **any** of these holds:

- fails either attention check;
- within-session retest Spearman ρ < 0.50;
- leave-one-out Spearman ρ with the mean of the other raters < 0.30;
- straight-lining: SD of their main ratings < 1.0, or more than 80% identical values;
- more than 5% of ratings missing.

## 7. Analysis (`tools/analyze_ratings.py --study study1`)

**As in StressPrompt:**
- per-prompt mean rating → **measured level = mean rounded half-up**;
- SD;
- outlier handling;
- Cronbach's α (raters as items);
- Friedman test;
- ICC(2).

**Pre-specified additions:**
- 95% bootstrap CI of each item mean (2000 resamples over raters).
- Median and IQR; Tukey-fence outlier count; 10% trimmed mean, with a flag if the rounded level changes.
- Sarle's bimodality coefficient (flag above 0.555).
- ICC(2,1) and ICC(2,k), with bootstrap CIs over items and raters.
- Friedman with raters as blocks, in two layouts, both labelled: (a) the 10 measured levels and (b) the 100 items.
  Kendall's W for each.
- Intended vs measured: Spearman ρ (overall and per theory), MAE in levels, exact agreement, and the confusion
  matrix.
- Measured-level distribution by theory.

**An item counts as validated only if it meets all five criteria:**
- at least 18 valid ratings;
- 95% CI half-width ≤ 1.0 level;
- SD ≤ 2.5;
- not bimodal;
- the rounded level is unchanged by trimming.

**Storage:** measured values are written only to `validation/measured_ratings.csv` (Study 2:
`measured_ratings_study2_v1bank.csv`), next to, never replacing, `intended_level`. The script **refuses to run
without collected files**: no ratings, no measured levels. Raw filled sheets go in
`validation/ratings_collected/<study>/`; keep the originals as received, and never edit raw ratings.

## 8. Expert theory-fidelity review

- Three judges with psychology training independently assign each item one of SCT / JDC / COR / ERI / UNCLEAR,
  with confidence (1–5), plausibility (1–5) and "contains an instruction about how to answer? (Y/N)".
- Judges get one-paragraph definitions of the four theories, no intended labels, and a different order each.
- `analyze_ratings.py --experts` reports: Fleiss' κ; the share of items whose majority label matches the intended
  theory; items whose majority label differs; and items any judge flagged as instruction-bearing.
- **Items flagged by experts are excluded** from the follow-up subset, even if their stress ratings are reliable.

## 9. What the automatic audit covers vs what needs people

**Automatic** (`tools/audit.py`, done):
- schema;
- accuracy, reasoning, length and attention-instruction lint (0 hits);
- imperative clauses (0);
- exact and near duplicates (none);
- "same sentence with stronger words" (none);
- overlap with V1 and the paper's examples (low);
- length, affect-word, evaluation-content and addressee confounds (reported);
- coverage.

**Human only:**
- perceived stress level (the measurement);
- intensity order;
- theory fidelity;
- implicit demands the lexicon misses;
- plausibility and cultural reading;
- threat-vs-challenge appraisal;
- ambiguous or bimodal items.

## 10. Prohibited

- Using any LLM's rating (including the prompt author's intended level) as a validated level.
- Changing thresholds after seeing the data (any deviation must be reported as such).
- Fabricating or imputing ratings.
