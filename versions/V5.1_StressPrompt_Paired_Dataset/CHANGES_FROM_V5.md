# Changes from V5 to V5.1

V5 (`versions/V5_StressPrompt_Paired_Dataset/`) is unchanged. V5.1 keeps:
- the 12 scenarios and their task sentences;
- the fixed framework of each scenario;
- the 10-level structure;
- the two baselines (verbatim);
- delivery as a system message, single paragraph, before the task item.

## 1. The 18 V5 flags

| V5 flag | Pairs | Resolution in V5.1 |
|---|---|---|
| Level 1 is reassurance, not low stress | 12 (all level 1) | Kept, and classified explicitly: `condition_class = "reassurance"` (levels 2–10 are `"stress"`). Analyse level 1 separately. |
| JDC level 4: weekly review may not feel more stressful than "leaves you to work on your own" | 3 | JDC D3 setting 1 is now "spot-checks your work now and then", a clearer mild monitoring step. Rotation also means that, in two of the three JDC scenarios, a different dimension moves at level 4. |
| SCT-C levels 8–10: "The meeting could cost you your job" is implausible | 3 | SCT D1 setting 3 is now "{Outcome} decides your future in this role" for all SCT scenarios. SCT-C 8–10 stay `needs_review` as a judgement call. |

## 2. Controls

V5 drew one of four neutral variants per dimension at random for each level. V5.1 has **one hand-written control per
scenario**, used in all 10 paired records (`control_id` = `V5.1-<scenario>-C`; `data/controls.json`).

Each control is the task sentence plus three factual sentences (organiser, sector, channel, delivery) that say
nothing about any stress dimension of any framework. The V5 topic-matched neutral sentences were dropped because they
leaked valence:
- "Your pay is monthly; a promotion is decided yearly" (implies fair, scheduled reward);
- "You have the materials …" (implies a preparation resource);
- "Your savings and other income are listed" (implies savings exist).

## 3. Ladder confound (stress intensity vs stressor type)

V5 always raised D1 first, then D2, then D3, so each level step was tied to one stressor type. For example, level
2 vs 1 was always stakes/demand/income/effort, and the levels-7–10 rise always involved D1 at severe. V5.1 rotates
the order across each framework's scenarios: A = D1 > D2 > D3, B = D2 > D3 > D1, C = D3 > D1 > D2. Within each
framework, every dimension now has the same mean setting at every level, and each step is taken by each dimension
once. Remaining confounds are listed in `validation/VALIDATION_REPORT.md` §2.

## 4. Wording changes

| Rule | V5 | V5.1 | Why |
|---|---|---|---|
| SCT D1 setting 3 | could cost you your job | decides your future in this role | implausible for a meeting or consultation |
| SCT D2 | fairly prepared and partly supported, … | well / somewhat / barely prepared, good / some / little support; unprepared, no support | "fairly" was ambiguous |
| JDC D1 | short / steady / long / overflowing | light / moderate / heavy / overflowing | "steady" was not clearly more demand than "short" |
| JDC D3 setting 1 | reviews your work once a week | spot-checks your work now and then | weak step (V5 flag) |
| JDC D3 setting 3 | monitors your work minute by minute | watches every step of your work | implausible for a librarian or course coordinator |
| COR D2 | savings and other income are ample … gone | savings would last for months / a few weeks / barely a week / are completely used up | clearer; savings only |
| COR D3 | rent covered … go unpaid, risking eviction | replacement work easy to find / some time / months / nearly impossible | the old version depended on savings, which made rotated combinations incoherent; the new one is recovery uncertainty (COR theory) |

## 5. Rejected during the revision (all fixed in the rules before final validation)

| Rejected wording | Problem |
|---|---|
| COR D2 "Your savings are ample" | too short, so pairs differed by 12–18% in length |
| Control "mid-sized manufacturing company" | implies a stable client |
| Controls "used by staff across the institute / company"; "The FAQ is published" | imply visibility, i.e. recognition |
| Control "examinations office" | evaluation salience |
| COR "savings would cover a long gap" | elliptical |
| "weeks … weeks" in COR D2 and D3 within one prompt | repeated word |

## 6. Build v5.1.1 (MMLU-pilot preparation)

- **SCT-C D1 setting 3.** "The meeting decides your future in this role." is replaced by "The meeting decides
  whether your project is cancelled.", a realistic severe consequence of a public meeting. The rule is now a
  per-scenario slot (`d1_severe`); SCT-A and SCT-B text is unchanged.
- **Affected texts.** Only SCT-C L09 and L10 changed. With the rotated order (SCT-C = D3 > D1 > D2), D1 reaches
  setting 3 only at those levels.
- **Review correction.** The v5.1.0 manual review flagged SCT-C L08–L10 by carrying over V5's level numbers.
  V5.1's L08 never contained the sentence, so that flag was an error and has been corrected.
- **Preservation.** The v5.1.0 build (data, rules, validation, reports) is preserved unchanged in `archive/v5.1.0/`;
  its own manifest verifies.
