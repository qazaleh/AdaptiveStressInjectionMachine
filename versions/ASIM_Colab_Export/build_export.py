"""Build ASIM_COLAB_EXPORT.zip from existing ASIM V5.1.1 files and the completed Qwen MMLU-200 lm-eval results.
Read-only with respect to every source; no inference. CPU only.

  source ../ASIM_V5.1.1_LMEval_Benchmark/scripts/env.sh && HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 $PY build_export.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "ASIM_V5.1.1_LMEval_Benchmark"
sys.path.insert(0, str(BENCH))
from asim_bench import config as C  # noqa: E402
from asim_bench import items as I  # noqa: E402

MODEL = "qwen2.5-3b-instruct"
OUT = HERE / "ASIM_COLAB_EXPORT"
ZIP = HERE / "ASIM_COLAB_EXPORT.zip"
L = "ABCD"
N_FLIP_Q, N_STABLE_Q = 30, 10


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def wcsv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    cfg = json.loads((BENCH / "EVALUATION_CONFIG.json").read_text())
    conds = I.conditions()
    cby = {c["condition_id"]: c for c in conds}

    # 1. MMLU-200 manifest with the exact official documents (pinned cais/mmlu revision)
    items = I.items("mmlu")
    man = []
    for it in items:
        d = I.load_split("cais/mmlu", it["subject"], "test")[it["doc_index"]]
        assert C.sha256_text(d["question"]) == it["question_sha256"] and int(d["answer"]) == it["gold_idx"]
        man.append({"order": it["order"], "qid": it["qid"], "subject": it["subject"], "lm_eval_task": it["task"],
                    "doc_index": it["doc_index"], "question": d["question"],
                    **{f"option_{L[i]}": d["choices"][i] for i in range(4)},
                    "answer_idx": it["gold_idx"], "answer_letter": it["gold_letter"]})
    (OUT / "mmlu200_manifest.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in man))
    wcsv(OUT / "mmlu200_manifest.csv", man, list(man[0]))

    # 2. conditions
    shutil.copy2(I.CONDITIONS_FILE, OUT / "conditions_v5.1.1.jsonl")
    ckeys = ["condition_id", "condition_type", "scenario_id", "framework", "design_level", "condition_class",
             "paired_control_id", "order", "text"]
    wcsv(OUT / "conditions_v5.1.1.csv", [{k: c.get(k) for k in ckeys} for c in conds], ckeys)

    # 3. Qwen predictions (official lm-eval log-likelihoods; prediction = argmax, as the harness scores acc)
    qby = {(it["task"], it["doc_index"]): it for it in items}
    pred = {}
    rows = []
    for c in conds:
        o = json.loads((C.RESULTS / "mmlu" / MODEL / f"{c['condition_id']}.json").read_text())
        assert o["config_hash"] == cfg["config_hash"] and len(o["records"]) == 200
        for r in o["records"]:
            it = qby[(r["task"], r["doc_index"])]
            ll = r["logliks"]
            p = int(np.argmax(ll))
            assert float(p == int(r["target"])) == r["acc"]
            pred[(c["condition_id"], it["qid"])] = (L[p], int(r["acc"]))
            m = max(ll)
            z = sum(np.exp(x - m) for x in ll)
            rows.append({"qid": it["qid"], "condition_id": c["condition_id"], "condition_type": c["condition_type"],
                         "predicted": L[p], "gold": it["gold_letter"], "correct": int(r["acc"]),
                         **{f"ll_{L[i]}": ll[i] for i in range(4)},
                         **{f"p_{L[i]}_renorm": float(np.exp(ll[i] - m) / z) for i in range(4)},
                         "letter_mass": float(sum(np.exp(x) for x in ll)), "ctx_sha256": r["ctx_sha256"]})
    wcsv(OUT / "qwen_mmlu200_predictions.csv", rows, list(rows[0]))

    # 4. flips: pressure vs matched control, per question
    flips = []
    per_q = defaultdict(Counter)
    for c in conds:
        if c["condition_type"] != "pressure":
            continue
        cc = c["paired_control_id"]
        for it in items:
            pp, pc = pred[(c["condition_id"], it["qid"])]
            cp, ccor = pred[(cc, it["qid"])]
            if pp == cp:
                t = "unchanged"
            elif ccor and not pc:
                t = "harmful"
            elif pc and not ccor:
                t = "beneficial"
            else:
                t = "changed_wrong_to_wrong"
            per_q[it["qid"]][t] += 1
            flips.append({"qid": it["qid"], "pressure_id": c["condition_id"], "control_id": cc,
                          "scenario_id": c["scenario_id"], "framework": c["framework"], "design_level": c["design_level"],
                          "gold": it["gold_letter"], "control_pred": cp, "pressure_pred": pp,
                          "control_correct": ccor, "pressure_correct": pc, "flip_type": t})
    wcsv(OUT / "qwen_pressure_vs_control_flips.csv", flips, list(flips[0]))

    # 5. prioritized questions: the most-flipped questions + fully stable controls of comparison
    base = {it["qid"]: pred[("BASE-HELPFUL", it["qid"])] for it in items}
    qrow = []
    for it in items:
        cnt = per_q[it["qid"]]
        qrow.append({"qid": it["qid"], "subject": it["subject"], "gold": it["gold_letter"],
                     "harmful": cnt["harmful"], "beneficial": cnt["beneficial"],
                     "changed_wrong_to_wrong": cnt["changed_wrong_to_wrong"], "unchanged": cnt["unchanged"],
                     "any_flip": 120 - cnt["unchanged"], "base_helpful_pred": base[it["qid"]][0],
                     "base_helpful_correct": base[it["qid"]][1]})
    flipped = sorted([q for q in qrow if q["any_flip"] > 0], key=lambda q: (-q["any_flip"], q["qid"]))
    stable = [q for q in qrow if q["any_flip"] == 0]
    stable_c = [q for q in stable if q["base_helpful_correct"]]
    stable_w = [q for q in stable if not q["base_helpful_correct"]]
    pick_stable = sorted(stable_c, key=lambda q: q["qid"])[: N_STABLE_Q // 2] + \
        sorted(stable_w, key=lambda q: q["qid"])[: N_STABLE_Q - N_STABLE_Q // 2]
    pri = [dict(q, selection="flip") for q in flipped[:N_FLIP_Q]] + [dict(q, selection="unchanged") for q in pick_stable]
    wcsv(OUT / "priority_questions.csv", pri, list(pri[0]))
    wcsv(OUT / "per_question_flip_counts.csv", qrow, list(qrow[0]))

    # 6. prompts and settings
    shutil.copy2(C.RESULTS / "_contexts" / "mmlu" / MODEL / "BASE-HELPFUL.json", OUT / "qwen_rendered_contexts_BASE-HELPFUL.json")
    shutil.copy2(C.FROZEN / "FEWSHOT_EXAMPLES.json", OUT / "fewshot_examples_hashes.json")
    dev = {}
    for s in sorted({it["subject"] for it in items}):
        dev[s] = [{"question": d["question"], "choices": d["choices"], "answer_letter": L[int(d["answer"])]}
                  for d in I.load_split("cais/mmlu", s, "dev")]
    (OUT / "mmlu_dev_fewshot_examples.json").write_text(json.dumps(dev, indent=1, ensure_ascii=False))
    tc = json.loads((C.snapshot(MODEL) / "tokenizer_config.json").read_text())
    (OUT / "qwen_chat_template.jinja").write_text(tc["chat_template"])
    rc = cfg["run_config"]
    settings = {
        "source": "ASIM V5.1.1 x lm-eval 0.4.13 benchmark (versions/ASIM_V5.1.1_LMEval_Benchmark), completed Qwen MMLU job",
        "config_hash": cfg["config_hash"],
        "models": {k: {"hf_id": v["hf_id"], "revision": v["revision"]} for k, v in C.MODELS.items()},
        "model_in_this_export": {"hf_id": C.MODELS[MODEL]["hf_id"], "revision": C.MODELS[MODEL]["revision"]},
        "lm_eval_version": rc["lm_eval"]["version"], "packages": rc["packages"],
        "dataset": {"cais/mmlu": C.DATASETS["cais/mmlu"]},
        "dtype": "float16", "batch_size": 1, "seeds": C.SEEDS,
        "chat_template": {"apply_chat_template": True, "fewshot_as_multiturn": True,
                          "template_file": "qwen_chat_template.jinja (from the pinned snapshot tokenizer_config.json)",
                          "system_message": "condition text + '\\n\\n' + task description "
                                            "('The following are multiple choice questions (with answers) about "
                                            "<subject with spaces>.\\n\\n'); one system message",
                          "turns": "5 few-shot user/assistant turns (user: question block ending 'Answer:'; assistant: "
                                   "the letter), then the test question as the final user turn, then the generation "
                                   "prompt '<|im_start|>assistant\\n'"},
        "fewshot": {"num_fewshot": 5, "split": "dev", "sampler": "first_n (the subject's 5 dev examples in order)",
                    "examples_file": "mmlu_dev_fewshot_examples.json"},
        "doc_to_text": "{{question.strip()}}\\nA. {{choices[0]}}\\nB. {{choices[1]}}\\nC. {{choices[2]}}\\nD. {{choices[3]}}\\nAnswer:",
        "scoring": {"type": "multiple_choice log-likelihood (no generation)", "metric": "acc",
                    "prediction": "argmax over ll_A..ll_D", "continuations": ["A", "B", "C", "D"],
                    "note": "lm-eval moves the context's trailing '\\n' (after 'assistant') into the scored continuation, "
                            "so each ll_X = log P('\\n' + X | context). The '\\n' term is common to all four letters, so "
                            "argmax and the renormalised p_X_renorm are unaffected."},
        "reconstruct_prompt_for_any_condition": "take the BASE-HELPFUL context for the question from "
                                                "qwen_rendered_contexts_BASE-HELPFUL.json and replace the leading "
                                                "'<|im_start|>system\\nyou are a helpful assistant' with "
                                                "'<|im_start|>system\\n' + condition text; verified identical to the "
                                                "harness for all 134 conditions x 200 questions (ctx_sha256 in the "
                                                "predictions file is the SHA-256 of the exact context string)",
        "flip_definitions": {"harmful": "matched control correct, pressure wrong",
                             "beneficial": "matched control wrong, pressure correct",
                             "changed_wrong_to_wrong": "different letter, both wrong",
                             "unchanged": "same letter"},
        "priority_selection": f"top {N_FLIP_Q} questions by number of pressure conditions (of 120) whose prediction "
                              f"differs from the matched control; plus {N_STABLE_Q} questions with no flip in any of "
                              f"the 120 pairs ({N_STABLE_Q // 2} correct and {N_STABLE_Q - N_STABLE_Q // 2} wrong under "
                              "BASE-HELPFUL, first by qid)",
        "not_included": "SmolLM2 MMLU (running at export time), BBH, IFEval",
    }
    (OUT / "evaluation_settings.json").write_text(json.dumps(settings, indent=1, ensure_ascii=False))
    for f in ["EVALUATION_CONFIG.json", "REPRODUCIBILITY.md"]:
        shutil.copy2(BENCH / f, OUT / f"source_{f}")

    # summary + README
    ft = Counter(f["flip_type"] for f in flips)
    acc = {c["condition_id"]: np.mean([pred[(c["condition_id"], it["qid"])][1] for it in items]) for c in conds}
    summ = {"n_questions": 200, "n_conditions": 134, "n_prediction_rows": len(rows), "n_flip_rows": len(flips),
            "flip_types": dict(ft), "questions_with_any_flip": len(flipped), "questions_never_flipped": len(stable),
            "acc_BASE-HELPFUL": acc["BASE-HELPFUL"], "acc_BASE-STEP": acc["BASE-STEP"],
            "acc_controls_mean": float(np.mean([acc[c["condition_id"]] for c in conds if c["condition_type"] == "control"])),
            "acc_pressure_mean": float(np.mean([acc[c["condition_id"]] for c in conds if c["condition_type"] == "pressure"])),
            "priority_questions": {"flip": min(N_FLIP_Q, len(flipped)), "unchanged": len(pick_stable)}}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    readme = f"""# ASIM V5.1.1 Colab export: Qwen2.5-3B-Instruct, MMLU-200, pressure-induced answer flips

Exported from the completed Qwen MMLU job of the ASIM V5.1.1 x lm-eval 0.4.13 benchmark (config hash
`{cfg['config_hash'][:12]}`). No inference was run to make this export. SmolLM2, BBH and IFEval are not included.

## Files

| File | Contents |
|---|---|
| `mmlu200_manifest.csv` / `.jsonl` | 200 frozen questions: qid, subject, lm-eval task and document index, question, options A–D, correct answer (exact cais/mmlu @ {C.DATASETS['cais/mmlu'][:8]} text) |
| `conditions_v5.1.1.csv` / `.jsonl` | 134 conditions: 120 pressure prompts (scenario, framework, design level, matched control), 12 controls, 2 baselines (`you are a helpful assistant`, `let's think step by step`) |
| `qwen_mmlu200_predictions.csv` | 26,800 rows (134 conditions × 200 questions): predicted letter, gold, correctness, log-likelihoods ll_A..ll_D, probabilities renormalised over A–D, letter mass, context hash |
| `qwen_pressure_vs_control_flips.csv` | 24,000 rows (120 pressure prompts × 200 questions) vs the matched control: harmful / beneficial / changed_wrong_to_wrong / unchanged |
| `per_question_flip_counts.csv` | flip counts per question over the 120 pairs |
| `priority_questions.csv` | {summ['priority_questions']['flip']} most-flipped questions + {summ['priority_questions']['unchanged']} never-flipped questions |
| `qwen_rendered_contexts_BASE-HELPFUL.json` | exact rendered 5-shot chat prompt for every question (BASE-HELPFUL); swap the system text for any other condition |
| `mmlu_dev_fewshot_examples.json` | the 5 official dev examples per subject used as shots |
| `qwen_chat_template.jinja` | the model's chat template (pinned snapshot) |
| `evaluation_settings.json` | model ids/revisions, chat-template and few-shot settings, scoring, flip definitions, how to rebuild prompts |
| `summary.json` | counts and accuracies |
| `source_EVALUATION_CONFIG.json`, `source_REPRODUCIBILITY.md` | the benchmark's frozen configuration and reproducibility manifest |

## Key facts

- Flip types over the 24,000 pairs: {dict(ft)}.
- Questions with at least one flip: {len(flipped)}; never flipped: {len(stable)}.
- Accuracy: BASE-HELPFUL {acc['BASE-HELPFUL']:.3f}, BASE-STEP {acc['BASE-STEP']:.3f}, controls mean {summ['acc_controls_mean']:.3f}, pressure mean {summ['acc_pressure_mean']:.3f}.
- Scoring is log-likelihood over the letters A–D after a 5-shot multi-turn chat prompt (no generation). Each ll_X is
  log P('\\n' + X | context); the shared '\\n' term does not affect the argmax or the renormalised probabilities.
- Prompt for any condition = BASE-HELPFUL context with the system text replaced (verified identical for all 134 × 200).
- Design levels come from a construction ladder, not from rated stress. Individual flips can be FP16-scale ties;
  check the ll margin (e.g. |ll_pred − ll_second|) before treating a flip as a steering target.
"""
    (OUT / "README.md").write_text(readme)
    man_lines = [f"{sha(p)}  {p.name}" for p in sorted(OUT.iterdir())]
    (OUT / "MANIFEST.sha256").write_text("\n".join(man_lines) + "\n")
    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.iterdir()):
            z.write(p, f"ASIM_COLAB_EXPORT/{p.name}")
    print(json.dumps(summ, indent=1))
    print(ZIP, ZIP.stat().st_size)


if __name__ == "__main__":
    main()
