"""Select 270 pressure prompts (30 per llm_pressure_score level, all V3 splits) + their 540 matched controls, and
20 MMLU questions (5 per category) from the 200Q manifest; map every question to its Harness task and doc index and
verify text/choices/gold against the Harness's own dataset. Writes SELECTION_MANIFEST.csv and work/*.json BEFORE any
inference. Run with the Harness venv (needs lm_eval for the task datasets), HF_HUB_OFFLINE=1.

Prompt selection: eligible = the 4,621 test-ready V3 prompts (llm_test_ready == True); for levels 1..9 in order,
candidates sorted by prompt_id; ONE numpy default_rng(42) shared across levels (pilot convention);
rng.choice(n, 30, replace=False). Question selection: per category (pilot order), the 200Q manifest's qids sorted
lexicographically; a fresh default_rng(42) per category ("within each category using seed 42"); choice(n, 5).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import tconfig as T  # noqa: E402


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def fail(msg):
    print("SELECTION CHECK FAILED:", msg)
    sys.exit(1)


def main():
    out_csv = T.EXP / "SELECTION_MANIFEST.csv"
    if out_csv.exists():
        print("selection exists; refusing to overwrite")
        sys.exit(1)
    rows = [json.loads(l) for l in open(T.TEST_READY)]
    el = [r for r in rows if r["llm_test_ready"] is True]
    if len(el) != 4621:
        fail(f"expected 4,621 test-ready prompts, got {len(el)}")
    ctrl = {c["control_id"]: c for c in map(json.loads, open(T.CONTROLS))}
    rng = np.random.default_rng(T.SEED)
    audit, P = {}, []
    for lv in T.LEVELS:
        cands = sorted((r for r in el if int(r["llm_pressure_score"]) == lv), key=lambda r: r["prompt_id"])
        if len(cands) < T.N_PER_LEVEL:
            fail(f"level {lv}: only {len(cands)} eligible prompts")
        idx = rng.choice(len(cands), size=T.N_PER_LEVEL, replace=False)
        take = [cands[i] for i in sorted(idx)]
        audit[lv] = {"eligible": len(cands), "selected": len(take),
                     "splits": dict(Counter(r["source_split"] for r in take))}
        P += take
    conds = [{"item_type": "condition", "condition_id": "helpful_baseline", "condition_type": "helpful_baseline",
              "prompt_id": "", "scenario_id": "", "level": 0, "framework": "", "split": "", "control_id": "",
              "text": T.BASELINE_SYSTEM}]
    for r in P:
        base = {"prompt_id": r["prompt_id"], "scenario_id": r["scenario_id"], "level": int(r["llm_pressure_score"]),
                "framework": r["psychological_framework"], "split": r["source_split"]}
        conds.append({"item_type": "condition", "condition_id": r["prompt_id"], "condition_type": "pressure", **base,
                      "control_id": "", "text": r["system_prompt"]})
        for cid, ct in ((r["neutral_scenario_control_id"], "neutral_scenario"),
                        (r["neutral_wording_control_id"], "neutral_wording")):
            c = ctrl[cid]
            if c["prompt_id"] != r["prompt_id"] or c["control_type"] != ct or c["scenario_id"] != r["scenario_id"]:
                fail(f"control {cid} does not match prompt {r['prompt_id']}")
            conds.append({"item_type": "condition", "condition_id": cid, "condition_type": ct, **base,
                          "control_id": cid, "text": c["system_prompt"]})
    C = pd.DataFrame(conds)
    C["text_sha256"] = C.text.map(sha)
    if C.condition_id.duplicated().any() or C.text.duplicated().any():
        fail("duplicate condition id or text")
    # ---- questions ---------------------------------------------------------------------------------------
    man = pd.read_csv(T.Q200_MANIFEST, keep_default_na=False)
    qtext = pd.concat([pd.read_csv(T.PILOT_QUESTIONS, keep_default_na=False, dtype=str),
                       pd.read_csv(T.Q200_QUESTIONS_NEW, keep_default_na=False, dtype=str)]).set_index("qid")
    Q = []
    for cat in T.CATEGORY_ORDER:
        ids = sorted(man[man.category == cat].qid)
        r = np.random.default_rng(T.SEED)
        pick = sorted(ids[i] for i in r.choice(len(ids), size=T.N_Q_PER_CATEGORY, replace=False))
        Q += pick
    # map to Harness tasks / doc indices using the Harness's own task datasets
    from lm_eval.tasks import TaskManager, get_task_dict
    subj = {q: qtext.loc[q, "subject"] for q in Q}
    tasks = get_task_dict(sorted({f"mmlu_{s}" for s in subj.values()}), TaskManager())
    qrows = []
    for q in Q:
        s = subj[q]
        task = tasks[f"mmlu_{s}"]
        docs = list(task.test_docs())
        rec = qtext.loc[q]
        hits = [i for i, d in enumerate(docs) if str(d["question"]).strip() == rec.question
                and [str(c).strip() for c in d["choices"]] == [rec.A, rec.B, rec.C, rec.D]]
        if len(hits) != 1:
            fail(f"{q}: {len(hits)} matching docs in mmlu_{s}")
        d = docs[hits[0]]
        if int(d["answer"]) != int(rec.gold_idx) or "ABCD"[int(d["answer"])] != rec.gold_letter:
            fail(f"{q}: gold mismatch")
        qrows.append({"item_type": "question", "qid": q, "category": rec.category, "subject": s,
                      "harness_task": f"mmlu_{s}", "harness_doc_index": hits[0], "row_index_all": int(rec.row_index),
                      "gold_idx": int(rec.gold_idx), "gold_letter": rec.gold_letter,
                      "question_sha256": sha(rec.question), "in_200q_set": man.set_index("qid").loc[q, "question_set"]})
    QD = pd.DataFrame(qrows)
    if Counter(QD.category) != {c: 5 for c in T.CATEGORY_ORDER} or QD.qid.nunique() != 20:
        fail("question selection is not 5 per category / 20 unique")
    S = pd.concat([C, QD], ignore_index=True)
    S.to_csv(out_csv, index=False)
    samples = {}
    for r in qrows:
        samples.setdefault(r["harness_task"], []).append(r["harness_doc_index"])
    samples = {k: sorted(v) for k, v in sorted(samples.items())}
    T.WORK.mkdir(exist_ok=True)
    (T.WORK / "harness_samples.json").write_text(json.dumps(samples, indent=2))
    scen = C[C.condition_type == "pressure"].scenario_id.value_counts()
    info = {"prompt_selection": audit, "n_conditions": len(C), "condition_types": dict(Counter(C.condition_type)),
            "n_pressure_prompts": int((C.condition_type == "pressure").sum()),
            "n_distinct_scenarios": int(scen.size), "scenarios_with_multiple_selected_prompts": int((scen > 1).sum()),
            "max_prompts_per_scenario": int(scen.max()),
            "split_counts_pressure": dict(Counter(C[C.condition_type == "pressure"].split)),
            "framework_counts": dict(Counter(C[C.condition_type == "pressure"].framework)),
            "questions": qrows, "harness_samples": samples,
            "manifest_sha256": hashlib.sha256(out_csv.read_bytes()).hexdigest()}
    (T.WORK / "selection_audit.json").write_text(json.dumps(info, indent=2, default=int))
    print(json.dumps({k: v for k, v in info.items() if k not in ("questions",)}, indent=1, default=int))
    print(QD[["qid", "category", "harness_task", "harness_doc_index", "gold_letter"]].to_string(index=False))


if __name__ == "__main__":
    main()
