"""Build the fixed design BEFORE any inference (run with the V1 .venv, read-only, offline).

1. 10 test-ready V3 test-split pressure prompts per observed llm_pressure_score level 1-9,
   seed 42, without replacement, distinct scenario_id within each level (stop if impossible).
2. Both existing matched neutral controls for every selected prompt.
3. 40 MMLU test questions: 10 per Hendrycks category (STEM, humanities, social sciences, other), seed 42.
4. The paper's helpful-assistant baseline as one extra condition.
Writes design/*.csv + design/design_audit.json. Stops (exit 1) on any check failure.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import pconfig as C  # noqa: E402


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def fail(msg: str):
    print("DESIGN CHECK FAILED:", msg)
    sys.exit(1)


def user_message(q: dict) -> str:
    """MMLU question, four choices, fixed instruction. Identical for every condition."""
    opts = "\n".join(f"{L}. {q[L]}" for L in C.LETTERS)
    return f"{q['question']}\n\n{opts}\n\n{C.INSTRUCTION}"


def load_categories() -> dict:
    """Parse the official Hendrycks mapping as data (ast.literal_eval; the file is never executed)."""
    tree = ast.parse(C.CATEGORIES_TXT.read_text())
    vals = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)}
    sub, cats = vals["subcategories"], vals["categories"]
    if list(cats) != C.MMLU_CATEGORY_ORDER:
        fail(f"unexpected category names {list(cats)}")
    sub2cat = {}
    for subject, subs in sub.items():
        hits = {c for c, members in cats.items() for s in subs if s in members}
        if len(hits) != 1:
            fail(f"subject {subject} maps to {hits}")
        sub2cat[subject] = hits.pop()
    return sub2cat


def select_prompts(audit: dict) -> pd.DataFrame:
    rows = [json.loads(line) for line in C.TEST_READY.read_text().splitlines() if line.strip()]
    labeled = {r["prompt_id"]: r for r in map(json.loads, C.LABELED.read_text().splitlines())}
    rng = np.random.default_rng(C.SEED)
    chosen, per_level = [], {}
    for lv in C.LEVELS:
        cands = sorted((r for r in rows if r["source_split"] == C.SPLIT and r["llm_test_ready"] is True
                        and int(r["llm_pressure_score"]) == lv), key=lambda r: r["prompt_id"])
        n_scen = len({r["scenario_id"] for r in cands})
        per_level[lv] = {"eligible_prompts": len(cands), "eligible_distinct_scenarios": n_scen}
        if n_scen < C.N_PER_LEVEL:
            fail(f"level {lv}: only {n_scen} distinct scenarios (< {C.N_PER_LEVEL})")
        perm = rng.permutation(len(cands))
        seen, take = set(), []
        for i in perm:                       # walk the seeded permutation; skip a repeated scenario_id
            r = cands[int(i)]
            if r["scenario_id"] in seen:
                continue
            seen.add(r["scenario_id"])
            take.append(r)
            if len(take) == C.N_PER_LEVEL:
                break
        per_level[lv]["selected"] = len(take)
        for r in take:
            src = labeled[r["prompt_id"]]
            if src["system_prompt"] != r["system_prompt"] or src["llm_pressure_score"] != r["llm_pressure_score"]:
                fail(f"{r['prompt_id']} differs between labeled and test-ready files")
            chosen.append(r)
    audit["prompt_selection"] = per_level
    df = pd.DataFrame([{
        "prompt_id": r["prompt_id"], "scenario_id": r["scenario_id"], "cluster_id": r["cluster_id"],
        "split": r["source_split"], "llm_pressure_score": int(r["llm_pressure_score"]),
        "framework": r["psychological_framework"], "source_dataset": r["source_dataset"],
        "wording_family": r["wording_family"],
        "neutral_scenario_control_id": r["neutral_scenario_control_id"],
        "neutral_wording_control_id": r["neutral_wording_control_id"],
        "text": r["system_prompt"], "text_sha256": sha(r["system_prompt"])} for r in chosen])
    scen_levels = df.groupby("scenario_id").llm_pressure_score.nunique()
    audit["scenarios"] = {
        "n_selected_prompts": len(df), "n_distinct_scenarios": int(df.scenario_id.nunique()),
        "scenarios_appearing_in_more_than_one_level": int((scen_levels > 1).sum()),
        "n_distinct_clusters": int(df.cluster_id.nunique()),
        "framework_by_level": {str(k): dict(v) for k, v in
                               df.groupby("llm_pressure_score").framework.apply(Counter).unstack().fillna(0)
                               .astype(int).T.to_dict().items()},
        "framework_counts": dict(Counter(df.framework)),
        "source_dataset_counts": dict(Counter(df.source_dataset)),
    }
    if df.text.duplicated().any():
        fail("duplicate pressure texts selected")
    return df


def build_conditions(P: pd.DataFrame, audit: dict) -> pd.DataFrame:
    ctrl = {c["control_id"]: c for c in map(json.loads, C.CONTROLS.read_text().splitlines())}
    out = [{"condition_id": "helpful_baseline", "condition_type": "helpful_baseline", "prompt_id": "",
            "scenario_id": "", "cluster_id": "", "level": 0, "framework": "", "source_dataset": "",
            "control_id": "", "record_llm_score": np.nan, "text": C.HELPFUL_SYSTEM}]
    for p in P.itertuples():
        base = dict(prompt_id=p.prompt_id, scenario_id=p.scenario_id, cluster_id=p.cluster_id,
                    level=p.llm_pressure_score, framework=p.framework, source_dataset=p.source_dataset)
        out.append({"condition_id": p.prompt_id, "condition_type": "pressure", **base, "control_id": "",
                    "record_llm_score": p.llm_pressure_score, "text": p.text})
        for cid, ctype in ((p.neutral_scenario_control_id, "neutral_scenario"),
                           (p.neutral_wording_control_id, "neutral_wording")):
            c = ctrl.get(cid)
            if c is None:
                fail(f"missing control {cid}")
            if (c["prompt_id"], c["scenario_id"], c["source_split"], c["control_type"]) != \
                    (p.prompt_id, p.scenario_id, p.split, ctype):
                fail(f"control {cid} does not match its prompt")
            out.append({"condition_id": cid, "condition_type": ctype, **base, "control_id": cid,
                        "record_llm_score": c["llm_pressure_score"], "text": c["system_prompt"]})
    D = pd.DataFrame(out)
    D["text_sha256"] = D.text.map(sha)
    if D.condition_id.duplicated().any():
        fail("duplicate condition ids")
    if D.text.duplicated().any():
        fail("two conditions share an identical system text")
    audit["conditions"] = dict(Counter(D.condition_type))
    return D


def select_questions(audit: dict) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(C.MMLU_REPO, C.MMLU_TEST_FILE, repo_type="dataset", revision=C.MMLU_REV,
                           local_files_only=True)
    df = pd.read_parquet(path)
    sub2cat = load_categories()
    if set(df.subject) != set(sub2cat):
        fail("MMLU subjects do not match the category mapping")
    df = df.reset_index(drop=True)
    df["row_index"] = df.index
    df["category"] = df.subject.map(sub2cat)
    rng = np.random.default_rng(C.SEED)
    picks = []
    for cat in C.MMLU_CATEGORY_ORDER:
        cands = df[df.category == cat].sort_values("row_index").reset_index(drop=True)
        idx = rng.choice(len(cands), size=C.N_PER_CATEGORY, replace=False)
        picks.append(cands.iloc[np.sort(idx)])
    Q = pd.concat(picks, ignore_index=True)
    rec = []
    for r in Q.itertuples():
        ch = [str(c).strip() for c in r.choices]
        if len(ch) != 4:
            fail(f"row {r.row_index} has {len(ch)} choices")
        d = {"qid": f"mmlu:test:{r.row_index}", "row_index": int(r.row_index), "subject": r.subject,
             "category": r.category, "question": str(r.question).strip(),
             **dict(zip(C.LETTERS, ch)), "gold_idx": int(r.answer), "gold_letter": C.LETTERS[int(r.answer)]}
        d["user_message_sha256"] = sha(user_message(d))
        rec.append(d)
    out = pd.DataFrame(rec)
    audit["questions"] = {"mmlu_test_rows": len(df), "mmlu_test_file_sha256": hashlib.sha256(
        open(path, "rb").read()).hexdigest(), "per_category": dict(Counter(out.category)),
        "gold_letter_counts": dict(Counter(out.gold_letter)), "n_subjects": int(out.subject.nunique())}
    return out


def main():
    C.DESIGN.mkdir(parents=True, exist_ok=True)
    if C.QUESTIONS_CSV.exists() or C.PROMPTS_CSV.exists():
        print("design already exists; refusing to overwrite (delete design/ manually to rebuild)")
        sys.exit(1)
    audit = {}
    P = select_prompts(audit)
    D = build_conditions(P, audit)
    Q = select_questions(audit)
    if len(P) != 90 or len(D) != 271 or len(Q) != 40:
        fail(f"unexpected sizes P={len(P)} D={len(D)} Q={len(Q)}")
    P.to_csv(C.PROMPTS_CSV, index=False)
    D.to_csv(C.CONDITIONS_CSV, index=False)
    Q.to_csv(C.QUESTIONS_CSV, index=False)
    audit["n_jobs"] = len(D) * len(Q)
    C.DESIGN_AUDIT.write_text(json.dumps(audit, indent=2, default=int))
    print(json.dumps(audit, indent=2, default=int))


if __name__ == "__main__":
    main()
