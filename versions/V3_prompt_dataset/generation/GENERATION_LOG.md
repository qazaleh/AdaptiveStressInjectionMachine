# Generation log (build iterations, 2026-11-22)

Generation model: none. The build is a deterministic rule-based pipeline. Code and banks were authored by Claude Opus
5.5 (`claude-opus-5-5`) in this session, with no paid API calls and no model downloads. Each iteration changed rules or
banks only, and each change was motivated by inspecting rejected and accepted examples. Accepted counts are given so
that the effect of each change is visible.

| Run | Change | Generated | Accepted |
|---|---|---|---|
| 1 | First build (cap 125 pairs per cell) | 6,058 | 4,229 (70%) |
| 2 | Fixed bank defects: "empty" removed from the neutral bank; "brief" (a length-lint term) removed from a JDC clause; B opener reworded. Validator false positives fixed: clause text no longer includes the topic opener; "no one" removed from the high-pressure lexicon; Stage A function words exempted. Added "!" and greeting handling, the fragment filter, the support-request filter, polarity-aware cues and **source-conditioned configurations**. Cap raised to 160. | 6,876 | 6,627 (96%) |
| — | Manual read of 48 prompts found roughly a third defective (non-stressor first sentences, memories, typos, stressor/clause contradictions). The 96% rate was **not** trusted. | | |
| 3 | Stressor sentence selected by pressure evidence; the sentence must carry evidence for **its own** framework (otherwise topic-only); evidence in the sentence forces a setting ≥ 2; zero OOV allowed; memory openers, garbled tokens and truncation rejected | 6,884 | 6,648 |
| 4 | Over-rejection found: a contraction bug in the short-token check, the finite-verb test, and a false truncation rule. Fixed. | 6,878 | 6,634 |
| 5 | Gate: topic-only prompts with only a generic domain topic are rejected as insufficiently grounded | 6,878 | 6,328 |
| 6 | Coherence constraints between overlapping dimensions; tense-neutral topics; negated-emotion filter | 6,866 | 6,331 |
| — | Assistant spot check of 100 prompts: about 70 OK, 18 minor, 12 defects | | |
| 7 | Skeleton-duplicate rule; feelings and no-antecedent filters; neutral cue nouns alone no longer count as pressure content; sensitive-personal-attribute screen at ingestion; more COR coherence pairs; config-aware level assignment | 6,840 | 5,944 |
| — | Assistant spot check of 60 prompts: 44 OK, 9 minor, 7 defects (all in `stressor_sentence`) | | |
| 8 | Medical-exam topic; "final" no longer counted as an exam; "await*" counted as uncertainty; adverb fragment openers; the 7 judged defects excluded by exact text | 6,840 | 5,948 |
| 9 | Email removal now runs before URL removal (a labelling bug). Full rebuild from ingestion; identical counts. | 6,840 | **5,948** |
