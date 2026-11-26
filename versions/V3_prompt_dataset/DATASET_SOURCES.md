# V3 dataset sources

The raw downloads are stored unchanged and write-protected on the Data drive:
`/media/qazaleh/Data/ASIM_V3_data/raw/`. Their SHA-256 hashes are in `raw/raw_sha256.txt`, and a test
(`tests/test_v3.py::test_raw_files_unchanged`) checks them.

The standardised source table is `/media/qazaleh/Data/ASIM_V3_data/work/source_scenarios.csv.gz`. Its SHA-256 is in
`source_manifest/source_summary.json`. Each original record's exclusion reason is in
`source_manifest/exclusions.csv`.

| Dataset | Origin, version, hash | Licence | Records | Usable after filtering | Used in accepted prompts |
|---|---|---|---|---|---|
| **SAD** (Mauriello et al., CHI EA 2021) | github.com/PervasiveWellbeingTech/Stress-Annotated-Dataset-SAD, commit `1d6aa67`, `SAD_v1.zip` sha256 `74595bc4…` | MIT | 6,850 | 5,839 | 2,234 prompts |
| **Dreaddit** (Turcan & McKeown, 2019) | Authors' release `cs.columbia.edu/~eturcan/data/dreaddit.zip` (original research data, not a Kaggle copy), sha256 `6c7d8859…` | No licence file; Reddit-derived; **research use only, do not republish derived text** | 3,553 segments | 353 | 200 prompts |
| **EmpatheticDialogues** (Rashkin et al., 2019) | dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz, sha256 `56f234d7…` (24,850 conversations; the situation prompt is used) | CC BY-NC 4.0 (non-commercial use only, with attribution) | 24,850 | 11,513 | 3,514 prompts |
| **EmoWork** (Sci. Data 2025) | Zenodo 17513978. Only the public metadata record was read. | CC BY-NC-ND 4.0, **restricted access** | not accessed | 0 | 0 |

**EmoWork was not used.** Its Zenodo record reports `access_right: restricted` and lists no files. Its licence also
forbids derivatives (ND). No access request was made, and no attempt was made to work around the restriction. The
other three datasets were processed independently of it.

## What was taken from each source (labels copied verbatim; missing values left missing)

- **SAD.** We use the sentence, `top_label` (category), `is_stressor`, and `avg_severity` / `SD_severity`
  (5 raters, 0–10). `median_severity`, `second_label`, `is_stressor_conf`, `is_covid` and the sub-source are kept in
  `extra`. `source_human_severity` in the prompt bank is SAD `avg_severity`. **It describes the human's everyday
  stressor, not the prompt's pressure on an LLM.** It is never copied into `intended_pressure_level`; it only narrows
  which construction levels are plausible (see the generation method).
- **Dreaddit.** We use the segment text, subreddit (as `source_category`) and the binary stress label (crowd
  majority), with the label confidence kept in `extra`. **No severity value is invented.** Only label-1 segments from
  non-trauma subreddits are used, and one concise first-person stressor sentence is extracted from each.
- **EmpatheticDialogues.** We use the situation prompt and the emotion label chosen by the person who wrote it. The
  emotion label is **not** treated as intensity.
  - Pressure-relevant emotions kept: afraid, terrified, anxious, apprehensive, anticipating, disappointed,
    embarrassed, ashamed, annoyed, angry, furious, guilty, devastated.
  - Kept as low-pressure grounding: prepared, confident, content, hopeful.
  - Other emotions are excluded with a recorded reason.

## Exclusions (counts for the original records; one record can have several reasons)

| Reason | Count |
|---|---|
| ED emotion not pressure-relevant | 11,958 |
| Dreaddit not labelled stress | 1,696 |
| Dreaddit trauma/abuse subreddit (ptsd, domesticviolence, survivorsofabuse) | 1,414 |
| Dreaddit: no concise first-person stressor sentence | 675 |
| Content: bereavement / terminal illness | 398 |
| SAD not labelled stressor | 374 |
| Content: profanity | 324 |
| Too long (> 45 words) / too short (< 4 words) | 308 / 199 |
| Exact duplicate / near duplicate (TF-IDF cosine ≥ 0.80) | 191 / 154 |
| Question, not a situation | 125 |
| Content: sexual / violence or abuse / substance use / self-harm | 125 / 104 / 59 / 8 |
| Content: sensitive personal attribute (diagnoses, body weight, religion, etc.) | 106 |

**PII handling.**
- 250 probable personal names were generalised to "someone".
- 9 opening name greetings (e.g. "Chloe, …") were removed.
- URLs, emails, phone numbers and handles are stripped.
- COVID-context records (341) are kept and flagged, not excluded.

**Splits.** Source scenarios are clustered (exact duplicates, near duplicates across datasets, and segments of the same
Dreaddit post). They are then split 70/15/15 by a hash of the cluster ID **before** generation. The usable split is
12,426 train, 2,567 validation and 2,712 test scenarios. The original dataset splits are preserved in
`original_dataset_split`.

## StressPrompt (methodological baseline, not a data source)

The AAAI 2025 PDF (`ojs.aaai.org/.../32053/34208`) is behind an anti-bot page that blocks automated download. The
arXiv v2 and the BAISG appendix version were read in full (see `versions/V2/research/STRESSPROMPT_METHOD_RECONSTRUCTION.md`,
unchanged). The original 100 prompts are **not publicly available**: none were found on Hugging Face, GitHub, or in
the arXiv or appendix versions. V3 does **not** claim to replicate the StressPrompt dataset.
