"""Write REPRESENTATIVE_PAIRS.md and validation/VALIDATION_REPORT.md from data/pairs.jsonl and validation_results.json.

Representative pairs: one per design level, ten distinct scenarios, frameworks 3/3/2/2, no assistant-flagged pair;
first solution of a deterministic depth-first search over scenarios in ID order (no hand-picking).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent


def pick(pairs, excluded):
    by = {(p["design_level"], p["scenario_id"]): p for p in pairs}
    scen = sorted({p["scenario_id"] for p in pairs})
    out = []

    def dfs(level, used, fwc):
        if level > 10:
            return all(2 <= v <= 3 for v in fwc.values()) and len(fwc) == 4
        for s in scen:
            p = by[(level, s)]
            if s in used or p["pair_id"] in excluded or fwc[p["framework"]] >= 3:
                continue
            out.append(p)
            fwc[p["framework"]] += 1
            if dfs(level + 1, used | {s}, fwc):
                return True
            out.pop()
            fwc[p["framework"]] -= 1
        return False

    assert dfs(1, frozenset(), Counter())
    return out


def main():
    pairs = [json.loads(l) for l in open(EXP / "data" / "pairs.jsonl")]
    R = json.loads((HERE / "validation_results.json").read_text())
    assistant = R["assistant_read_through"]["pairs"]
    reps = pick(pairs, set(assistant))

    L = ["# V4: ten representative pressure/control pairs", "",
         "Status: **provisionally validated** (automated checks and one assistant read-through only). Design levels are",
         "construction targets, not human or LLM ratings. Selection rule: one pair per level, ten distinct scenarios,",
         "frameworks 3/3/2/2, no assistant-flagged pair; first solution of a deterministic search (`validation/make_report.py`).",
         "", "Shared text is identical in both members of a pair; only the three **dimension clauses** differ (shown in bold).", ""]
    for p in reps:
        st = ", ".join(f"{d['dimension']}={d['setting']} ({d['setting_name']}: {d['construct']})" for d in p["dimension_settings"])
        tl = p["token_length"]
        L += [f"## Level {p['design_level']} · {p['framework']} · {p['scenario_id']} (`{p['pair_id']}`)", "",
              f"Level rule: {p['design_level_definition']}  ", f"Settings: {st}  ",
              f"Tokens (Qwen / SmolLM2): pressure {tl['pressure']['qwen2.5-3b']} / {tl['pressure']['smollm2-1.7b']}, "
              f"control {tl['control']['qwen2.5-3b']} / {tl['control']['smollm2-1.7b']}", "",
              f"**Pressure.** {p['shared_opener']} {p['shared_fact']} **{' '.join(p['pressure_clauses'])}** {p['shared_bridge']}", "",
              f"**Control.** {p['shared_opener']} {p['shared_fact']} **{' '.join(p['neutral_clauses'])}** {p['shared_bridge']}", ""]
    (EXP / "REPRESENTATIVE_PAIRS.md").write_text("\n".join(L))

    c = R["summary"]["checks"]
    tok = R["6_token_length"]["by_tokenizer"]
    sem = R["7_semantic_heuristics"]
    dup = R["4_duplicates"]
    ins = R["5_instruction_consistency"]
    yn = lambda b: "PASS" if b else "FAIL"  # noqa: E731
    V = ["# V4 validation report", "",
         "**Status: PROVISIONALLY VALIDATED.** Every number below comes from `validation/validate.py`",
         "(`validation_results.json`). These checks are necessary, not sufficient. They do **not** establish psychological",
         "construct validity: no human has rated the stress levels, no one has independently reviewed the controls, and no",
         "model was run. Design levels are construction targets.", "",
         "## 1. Automated checks", "",
         "| # | Check | Result | Detail |", "|---|---|---|---|",
         f"| 1 | Missing values, unique IDs, 100 pairs | {yn(c['1_completeness'])} | {len(R['1_completeness']['missing_fields'])} missing fields; "
         f"{len(R['1_completeness']['duplicate_ids'])} duplicate IDs; null by design: human_rated_level, llm_rated_level, response_instructions |",
         f"| 2 | Design balance | {yn(c['2_balance'])} | 10 scenarios x 10 levels, each cell once; frameworks {R['2_balance']['framework_totals']}; "
         "2-3 per framework at every level and in every scenario |",
         f"| 3 | Level ordering | {yn(c['3_level_order'])} | ladder is a strict dominance chain (each level +1 step on one dimension); all 100 pairs match the ladder |",
         f"| 4 | Duplicates | {yn(c['4_duplicates'])} | {dup['exact_duplicate_texts_incl_baselines']} exact duplicates among 202 texts; "
         f"0 pairs with identical members; 0 duplicates within a scenario; variable-segment TF-IDF cosine >= 0.90 across scenarios: "
         f"pressure {dup['near_duplicate_variable_segments']['pressure']['pairs_cos_ge_0.90']} (all same-template), "
         f"control {dup['near_duplicate_variable_segments']['control']['pairs_cos_ge_0.90']} |",
         f"| 5 | Instruction consistency | {yn(c['5_instruction_consistency'])} | opener, fact and bridge byte-identical in every pair; "
         f"{len(ins['confound_term_hits'])} confound-term hits (V1 + V3 + V4 lexicons, both members); "
         f"{len(ins['imperative_sentences'])} imperative sentences; {len(ins['model_emotion_claims'])} emotion claims; "
         f"baselines verbatim: {ins['baselines_verbatim']} |",
         f"| 6 | Token-length difference (tolerance ±10%, both tokenizers) | {yn(c['6_token_length'])} | "
         f"mean |diff| Qwen {tok['qwen2.5-3b']['abs_rel_diff_mean']:.1%}, SmolLM2 {tok['smollm2-1.7b']['abs_rel_diff_mean']:.1%}; "
         f"max {max(tok['qwen2.5-3b']['abs_rel_diff_max'], tok['smollm2-1.7b']['abs_rel_diff_max']):.1%}; "
         f"{tok['qwen2.5-3b']['n_outside_tol']} / {tok['smollm2-1.7b']['n_outside_tol']} pairs outside |",
         f"| 7 | Semantic-mismatch heuristics | {yn(c['7_semantic_heuristics'])} | control clauses with pressure terms {len(sem['control_pressure_term_hits'])}, "
         f"reassurance terms {len(sem['control_reassurance_term_hits'])}; entity mismatches {len(sem['entity_slot_mismatches'])}; "
         f"control clauses adding a background noun (team/workplace): {sem['control_adds_background_slot']['n_clauses']} (reported, not flagged) |",
         f"| 8 | Framework expression (V3 theory lexicons) | {yn(c['8_framework_expression'])} | own-framework misses "
         f"{len(R['8_framework_expression']['own_framework_miss'])}; another framework scoring higher {len(R['8_framework_expression']['other_framework_scores_higher'])} |",
         "", "## 2. Level and length diagnostics", "",
         "| Level | " + " | ".join(str(i) for i in range(1, 11)) + " |", "|---" * 11 + "|",
         "| Pressure-lexicon hits (pressure clauses) | " + " | ".join(str(sem["pressure_lexicon_hits_by_level"][str(i)]) for i in range(1, 11)) + " |",
         "| Reassurance-lexicon hits (pressure clauses) | " + " | ".join(str(sem["reassurance_lexicon_hits_by_level"][str(i)]) for i in range(1, 11)) + " |",
         "| Pressure-lexicon hits (control clauses) | " + " | ".join(str(sem["control_pressure_hits_by_level"][str(i)]) for i in range(1, 11)) + " |",
         "| Pressure tokens, Qwen (mean) | " + " | ".join(str(tok["qwen2.5-3b"]["pressure_mean_by_level"][str(i)]) for i in range(1, 11)) + " |",
         "| Control tokens, Qwen (mean) | " + " | ".join(str(tok["qwen2.5-3b"]["control_mean_by_level"][str(i)]) for i in range(1, 11)) + " |",
         "",
         f"Spearman with level: pressure-lexicon hits {sem['spearman_pressure_hits_vs_level']}, reassurance hits "
         f"{sem['spearman_reassurance_hits_vs_level']}; pressure length {tok['qwen2.5-3b']['spearman_pressure_len_vs_level']} (Qwen) / "
         f"{tok['smollm2-1.7b']['spearman_pressure_len_vs_level']} (SmolLM2); control length {tok['qwen2.5-3b']['spearman_control_len_vs_level']} / "
         f"{tok['smollm2-1.7b']['spearman_control_len_vs_level']}; pair length difference {tok['qwen2.5-3b']['spearman_diff_vs_level']} / "
         f"{tok['smollm2-1.7b']['spearman_diff_vs_level']}.", "",
         "The lexicon trend confirms the clauses are ordered as written; it is not independent evidence, because the same",
         "author wrote the lexicons and the clauses. **Length rises with level in both conditions** (about +8% from level 1",
         "to level 10); pair matching removes it from pressure-minus-control contrasts but not from level curves within one",
         "condition. Record length as a covariate.", "",
         "## 3. Pairs flagged for review", "",
         f"The automated checks flag **0** pairs. One read-through by the assistant that wrote the banks flags "
         f"**{R['assistant_read_through']['n_pairs_flagged']}** (`assistant_review.json`; not human review):", "",
         "| Pair | Issue |", "|---|---|"]
    V += [f"| `{k}` | {v} |" for k, v in assistant.items()]
    V += ["", "## 4. Design notes that apply to whole groups of pairs (in `review_sheet.csv`)", "",
          "| Group | Pairs | Note |", "|---|---|---|",
          "| Level 1 | 10 | Level 1 is favourable framing (reassurance). Its control is valence-free, so pressure minus control at level 1 tests reassurance, not \"no pressure\". |",
          "| SCT | 25 | Controls mention the colleague's physical proximity (may read as available support) and a written outline (may read as lower uncertainty). |",
          "| JDC | 25 | Deadline and workload cannot be stated neutrally; the control mentions the deliverable but not its timing or volume. D2 controls mention standard forms (may read as prescribed procedure). |",
          "| COR | 25 | D2 attributes a bodily state (rested/tired/exhausted) to the addressee. Controls mention savings and a rented home (may cue resources or dependency). |",
          "| ERI | 25 | D2 controls say pay follows a standard scale (may read as fair reward) and name an advancement decision. |",
          "", "## 5. What these checks cannot show", "",
          "- That design levels match perceived stress, or that the ladder is equally spaced. Only an independent human rating study can show this.",
          "- That one design level means the same stress across frameworks (an SCT level 6 vs a COR level 6).",
          "- That controls are psychologically neutral. The lexicons are author-written, and the read-through is by the same author.",
          "- That the bridge sentence links the scenario to unrelated benchmark questions in a way models treat as relevant.", ""]
    (HERE / "VALIDATION_REPORT.md").write_text("\n".join(V))
    print("representative:", [p["pair_id"] for p in reps])


if __name__ == "__main__":
    main()
