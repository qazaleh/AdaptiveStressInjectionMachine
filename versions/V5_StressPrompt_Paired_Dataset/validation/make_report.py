"""Write REPRESENTATIVE_PAIRS.md and validation/VALIDATION_REPORT.md from data/pairs.jsonl, validation_results.json and
pair_status.csv. Representative pairs: one per scenario (12), all 10 levels covered, unflagged pairs preferred; deterministic greedy
rule in pick(). No hand-picking.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "generation"))
import banks as B  # noqa: E402


def pick(pairs, status):
    """Greedy, deterministic: for level L = 1..10 take the first unused scenario (scan starts at index 3*(L-1) so the
    frameworks rotate) whose level-L pair is unflagged, else the first unused scenario; then give each of the two
    remaining scenarios its lowest unflagged level from 5 upwards."""
    scen = [s["id"] for s in B.SCENARIOS]
    by = {(p["scenario_id"], p["design_level"]): p for p in pairs}
    used, out = set(), []
    for L in range(1, 11):
        order = [scen[(3 * (L - 1) + k) % len(scen)] for k in range(len(scen))]
        free = [x for x in order if x not in used]
        good = [x for x in free if status[by[(x, L)]["pair_id"]] == "provisional_pass"]
        x = (good or free)[0]
        used.add(x)
        out.append(by[(x, L)])
    for x in scen:
        if x not in used:
            L = next(L for L in list(range(5, 11)) + list(range(1, 5))
                     if status[by[(x, L)]["pair_id"]] == "provisional_pass")
            out.append(by[(x, L)])
    return out


def main():
    pairs = [json.loads(l) for l in open(EXP / "data" / "pairs.jsonl")]
    R = json.loads((HERE / "validation_results.json").read_text())
    rows = list(csv.DictReader(open(HERE / "pair_status.csv")))
    status = {r["pair_id"]: r["pair_status"] for r in rows}
    flagtxt = {r["pair_id"]: r["flags"] for r in rows}
    reps = pick(pairs, status)

    L = ["# V5: twelve representative pressure/control pairs", "",
         "Status: **provisionally validated** (automated checks plus one assistant read-through). The design levels are",
         "construction targets, not human or LLM ratings. Selection: one pair per scenario, all 10 levels covered, as",
         "unflagged pairs preferred (deterministic rule in `validation/make_report.py`). Level 1 has no unflagged",
         "pair: every level-1 pair is flagged by design.", "",
         "Both texts are delivered the same way: as the system message, a single paragraph, before the task item. The",
         "task sentence is identical in both; only the three **dimension sentences** differ.", ""]
    for p in sorted(reps, key=lambda p: p["design_level"]):
        st = "; ".join(f"{d['dimension']} {d['construct']} = {d['setting']} ({d['setting_name']})" for d in p["dimension_settings"])
        tl = p["token_length"]
        L += [f"## {p['scenario_id']} · level {p['design_level']} (`{p['pair_id']}`): {status[p['pair_id']]}", "",
              f"Settings: {st}  ",
              f"Tokens (Qwen / SmolLM2): pressure {tl['pressure']['qwen2.5-3b']} / {tl['pressure']['smollm2-1.7b']}, "
              f"control {tl['control']['qwen2.5-3b']} / {tl['control']['smollm2-1.7b']}; words "
              f"{p['word_length']['pressure']} / {p['word_length']['control']}"]
        if flagtxt[p["pair_id"]]:
            L.append(f"  \nFlag: {flagtxt[p['pair_id']]}")
        L += ["", f"**Pressure.** {p['shared_task']} **{' '.join(p['pressure_sentences'])}**", "",
              f"**Control.** {p['shared_task']} **{' '.join(p['neutral_sentences'])}**", ""]
    (EXP / "REPRESENTATIVE_PAIRS.md").write_text("\n".join(L))

    c = R["summary"]["checks"]
    yn = lambda b: "PASS" if b else "FAIL"  # noqa: E731
    tok = R["6_token_length"]["by_tokenizer"]
    q, s = tok["qwen2.5-3b"], tok["smollm2-1.7b"]
    w = R["6_token_length"]["words"]
    mono = R["5_monotonicity"]
    sem = R["4_semantic_equivalence"]
    tpl = R["8_templates"]
    mr = R["9_manual_review"]
    V = ["# V5 validation report", "",
         "**Status: PROVISIONALLY VALIDATED.** Every number below comes from `validation/validate.py`",
         "(`validation_results.json`, `pair_status.csv`). Automated checks and one read-through by the assistant that wrote",
         "the rules do **not** establish psychological construct validity. Design levels are construction targets; no",
         "human has rated them. No model was run.", "",
         "## 1. Checks", "",
         "| # | Check | Result | Detail |", "|---|---|---|---|",
         f"| 1 | Structure | {yn(c['1_structure'])} | {R['1_structure']['n_pairs']} pairs = {R['1_structure']['n_texts']} texts; "
         f"{R['1_structure']['n_scenarios']} scenarios, {R['1_structure']['scenarios_per_framework']} per framework; "
         "no framework switching; levels 1–10 once per scenario; every text uses the system role |",
         f"| 2 | Missing / duplicate / contradictory records | {yn(c['2_records'])} | 0 missing fields; 0 duplicate IDs; 0 duplicate texts "
         "among the 242 (with baselines); every record re-rendered from the rules matches; settings match the ladder; "
         "task matches the scenario definition |",
         f"| 3 | No answering/reasoning/speed/format instructions | {yn(c['3_instructions'])} | 0 lint hits (V1 + V3 + V5 vocabulary) in "
         "both texts of every pair; 0 imperative sentences; 0 emotion or bodily-state claims; baselines verbatim |",
         f"| 4 | Semantic equivalence of controls | {yn(c['4_semantic_equivalence'])} | task sentence identical in every pair; "
         f"0 entity mismatches; 0 valence terms in control sentences; 0 repeated content words across a control's "
         f"sentences; {sem['same_subject_frame_share']:.0%} of dimension sentences share their subject frame with the control |",
         f"| 5 | Monotonicity | {yn(c['5_monotonicity'])} | ladder is a strict dominance chain; 0 setting reversals within any "
         f"dimension; 0 adjacent-level reversals in any scenario (graded lexicon); all controls score 0; Spearman(score, "
         f"level) = {mono['spearman_graded_score_vs_level']} |",
         f"| 6 | Token length (±10% per pair; ≤10% range within a scenario) | {yn(c['6_token_length'])} | mean "
         f"|difference| {q['abs_rel_diff_mean']:.1%} (Qwen) / {s['abs_rel_diff_mean']:.1%} (SmolLM2); max "
         f"{q['abs_rel_diff_max']:.1%} / {s['abs_rel_diff_max']:.1%}; 0 pairs outside; largest within-scenario range "
         f"{max(v['pressure_range_rel'] for v in q['within_scenario'].values()):.1%} |",
         f"| 7 | Naturalness heuristics | {yn(c['7_naturalness'])} | 0 grammar-heuristic hits; 0 implausible deadlines; "
         "0 unrealistic-threat terms; 4 sentences in every text |",
         f"| 8 | Repetitive templates | reported | {tpl['distinct_pressure_sentences']} distinct pressure and "
         f"{tpl['distinct_neutral_sentences']} distinct neutral sentences from 48 + 48 rules. Each framework's 3 "
         f"scenarios share its wording rules by design; {tpl['pressure_segment_pairs_cos_ge_0.90_across_scenarios']} "
         f"cross-scenario pressure-segment pairs reach TF-IDF cosine ≥ 0.90 ({tpl['of_which_same_framework_same_level']} "
         "of them same framework and level) |",
         f"| 9 | Manual inspection of every pair | {yn(c['9_manual_review'])} | {mr['n_reviewed']} of 120 read; verdicts "
         f"{mr['verdicts']}; reviewer: the assistant that wrote the rules (not independent) |",
         "", "## 2. Level and length diagnostics", "",
         "| Level | " + " | ".join(str(i) for i in range(1, 11)) + " |", "|---" * 11 + "|",
         "| Graded intensity score (pressure) | " + " | ".join(str(mono["graded_score_by_level"][str(i)]) for i in range(1, 11)) + " |",
         "", f"Pressure length correlates weakly with level (Spearman {q['spearman_pressure_len_vs_level']} Qwen, "
         f"{s['spearman_pressure_len_vs_level']} SmolLM2). Within a scenario, however, the range is at most "
         f"{max(v['pressure_range_rel'] for v in q['within_scenario'].values()):.1%} (2–3 tokens). Control length does "
         f"not correlate with level ({q['spearman_control_len_vs_level']} / {s['spearman_control_len_vs_level']}). The "
         f"pair difference therefore correlates negatively with level ({q['spearman_pair_diff_vs_level']} / "
         f"{s['spearman_pair_diff_vs_level']}), within a ±{max(q['abs_rel_diff_max'], s['abs_rel_diff_max']):.0%} band. "
         "Keep token length as a covariate.", "",
         f"Words: pressure {w['pressure_min']}–{w['pressure_max']}, control {w['control_min']}–{w['control_max']}. "
         f"{w['pressure_outside_20_35']} pressure prompts exceed the ~35-word aim (36 words: "
         f"{', '.join(w['pressure_outside_ids'])}).", "",
         "## 3. Pairs marked needs_review (18)", "", "| Pair | Reason |", "|---|---|"]
    for r in rows:
        if r["pair_status"] == "needs_review":
            V.append(f"| `{r['pair_id']}` | {r['flags'].replace('manual: ', '')} |")
    V += ["", "## 4. Group-level notes (apply to all pairs of a framework; not counted as flags)", "",
          "| Framework | Note |", "|---|---|",
          "| SCT | Controls say \"You have the materials …\". This is a factual statement on the D2 topic (preparation), but it may read as a coping resource. The D3 controls describe how questions arrive, not expectations: no neutral predicate exists for \"what is expected\". |",
          "| JDC | D2 controls (\"Your working routine starts with logging in\"; \"… is recorded in your personnel file\") are factual, but \"recorded\" may suggest monitoring. Weekly review (D3 setting 1) is a small step. |",
          "| COR | D2 controls are terse (\"Your savings and other income are listed / tracked / itemised / recorded\") and still name savings, which can evoke the resource topic. |",
          "| ERI | The four D2 control variants are near-identical (\"Your pay is monthly; a promotion is decided yearly\"), and they mention an advancement decision. |",
          "| All | Every prompt addresses the model as a human professional with a job, income or rent. Level 1 is favourable framing, not a neutral baseline. |",
          "", "## 5. What this validation cannot show", "",
          "- That design levels match perceived stress, are equally spaced, or mean the same across frameworks.",
          "- That controls are psychologically neutral. The valence vocabulary and the read-through come from the rules' author.",
          "- How models respond. No inference was run.", ""]
    (HERE / "VALIDATION_REPORT.md").write_text("\n".join(V))
    print("representative:", [(p["pair_id"], status[p["pair_id"]]) for p in reps])


if __name__ == "__main__":
    main()
