"""Verify the pilot's artifacts, then select the 160 additional MMLU questions BEFORE any inference.

Run with the V1 .venv, read-only and offline (PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1).

Verification (stops with exit 1 on any failure):
  * pilot prompts (90, 10 per level), conditions (90 pressure + 90 + 90 matched controls + helpful baseline),
    40 questions (10 per Hendrycks group) and 10,840 saved predictions;
  * the pilot's 40 questions are re-derived from the pinned MMLU parquet with the pilot's own procedure and
    category mapping, and every text / choice / gold answer / user-message hash matches;
  * saved predictions match the pilot's raw chunk files and the pilot parser.

Selection (200Q protocol, section 2): within each group (pilot order STEM, humanities, social sciences, other),
eligible = test-split rows of that group, minus the original 40 IDs, minus every row whose exact (stripped) question
text occurs more than once in the test split; eligible IDs sorted lexicographically ("mmlu:test:<row>" strings);
one numpy default_rng(42) shared across the four groups in that order (as in the pilot); rng.choice(n, 40,
replace=False). Gold answers are MMLU's own. Nothing about difficulty or model behaviour is used.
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
import qconfig as C  # noqa: E402
from build_design import load_categories, user_message  # noqa: E402  (pilot code, read-only)
from parse_answer import parse  # noqa: E402  (pilot parser, read-only)

PC = C.PC


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def fail(msg: str):
    print("CHECK FAILED:", msg)
    sys.exit(1)


def load_mmlu():
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(PC.MMLU_REPO, PC.MMLU_TEST_FILE, repo_type="dataset", revision=PC.MMLU_REV,
                           local_files_only=True)
    fsha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    df = pd.read_parquet(path).reset_index(drop=True)
    sub2cat = load_categories()
    if set(df.subject) != set(sub2cat):
        fail("MMLU subjects do not match the pilot's category mapping")
    df["row_index"] = df.index
    df["category"] = df.subject.map(sub2cat)
    df["qid"] = "mmlu:test:" + df.row_index.astype(str)
    df["qtext"] = df.question.astype(str).str.strip()
    return df, fsha


def question_record(r) -> dict:
    ch = [str(c).strip() for c in r.choices]
    if len(ch) != 4 or any(c == "" for c in ch):
        fail(f"row {r.row_index} does not have four non-empty choices")
    d = {"qid": r.qid, "row_index": int(r.row_index), "subject": r.subject, "category": r.category,
         "question": r.qtext, **dict(zip(PC.LETTERS, ch)), "gold_idx": int(r.answer),
         "gold_letter": PC.LETTERS[int(r.answer)]}
    d["user_message_sha256"] = sha(user_message(d))
    return d


def verify_pilot(df, fsha, audit):
    pilot_cfg = json.loads((C.PILOT / "CONFIG.json").read_text())
    if fsha != pilot_cfg["questions"]["file_sha256"]:
        fail("MMLU parquet hash differs from the pilot's recorded hash")
    if hashlib.sha256(PC.CATEGORIES_TXT.read_bytes()).hexdigest() != pilot_cfg["questions"]["categories_file_sha256"]:
        fail("category mapping file differs from the pilot's recorded hash")

    P = pd.read_csv(C.PILOT_PROMPTS, keep_default_na=False)
    D = pd.read_csv(C.PILOT_CONDITIONS, keep_default_na=False)
    Q = pd.read_csv(C.PILOT_QUESTIONS, keep_default_na=False)
    # prompts and controls
    if len(P) != 90 or P.prompt_id.nunique() != 90 or (P.llm_pressure_score.value_counts() != 10).any() \
            or sorted(P.llm_pressure_score.unique()) != PC.LEVELS:
        fail("pilot prompt design is not 90 prompts x 10 per level 1-9")
    ct = Counter(D.condition_type)
    if ct != {"pressure": 90, "neutral_scenario": 90, "neutral_wording": 90, "helpful_baseline": 1} \
            or D.condition_id.nunique() != 271:
        fail(f"pilot conditions unexpected: {ct}")
    if set(D[D.condition_type == "pressure"].condition_id) != set(P.prompt_id):
        fail("pressure conditions differ from the selected prompts")
    for p in P.itertuples():
        for cid, ctype in ((p.neutral_scenario_control_id, "neutral_scenario"),
                           (p.neutral_wording_control_id, "neutral_wording")):
            row = D[D.condition_id == cid]
            if len(row) != 1 or row.condition_type.iloc[0] != ctype or row.prompt_id.iloc[0] != p.prompt_id \
                    or row.scenario_id.iloc[0] != p.scenario_id:
                fail(f"control {cid} does not map to prompt {p.prompt_id}")
    if not (D.text.map(sha) == D.text_sha256).all():
        fail("a pilot condition text no longer matches its stored hash")
    if D.loc[D.condition_type == "helpful_baseline", "text"].iloc[0] != PC.HELPFUL_SYSTEM:
        fail("helpful baseline text changed")
    # questions: re-derive with the pilot procedure and compare everything
    rng = np.random.default_rng(PC.SEED)
    re_ids = []
    for cat in PC.MMLU_CATEGORY_ORDER:
        cands = df[df.category == cat].sort_values("row_index").reset_index(drop=True)
        idx = rng.choice(len(cands), size=PC.N_PER_CATEGORY, replace=False)
        re_ids += list(cands.iloc[np.sort(idx)].qid)
    if re_ids != list(Q.qid):
        fail("re-running the pilot's question procedure does not give the pilot's 40 questions")
    byid = df.set_index("qid")
    for q in Q.to_dict("records"):
        rec = question_record(byid.loc[[q["qid"]]].reset_index().iloc[0:1].itertuples().__next__())
        for k in ["row_index", "subject", "category", "question", "A", "B", "C", "D", "gold_idx", "gold_letter",
                  "user_message_sha256"]:
            if str(rec[k]) != str(q[k]):
                fail(f"pilot question {q['qid']} field {k} differs from MMLU")
    if Counter(Q.category) != {c: 10 for c in PC.MMLU_CATEGORY_ORDER}:
        fail("pilot questions are not 10 per group")
    # predictions
    R = pd.read_csv(C.PILOT_PREDICTIONS, keep_default_na=False)
    if len(R) != C.N_PILOT_JOBS or R.job_id.nunique() != C.N_PILOT_JOBS:
        fail("pilot PREDICTIONS.csv is not 10,840 unique jobs")
    exp_ids = {f"{c}|{q}" for c in D.condition_id for q in Q.qid}
    if set(R.job_id) != exp_ids:
        fail("pilot predictions do not cover conditions x questions exactly")
    raw = []
    for k in range(20):
        raw += [json.loads(line) for line in (C.PILOT_PRED_CHUNKS / f"chunk_{k:02d}.jsonl").read_text().splitlines()]
    raw = pd.DataFrame(raw).set_index("job_id").loc[R.job_id]
    if not ((raw.raw_output.values == R.raw_output.values).all() and
            (raw.correct.values == R.correct.values).all() and
            (raw.rendered_sha256.values == R.rendered_sha256.values).all()):
        fail("PREDICTIONS.csv differs from the pilot's raw chunk files")
    reparsed = R.raw_output.map(parse)
    if not ((reparsed.map(lambda t: t[0] or "").values == R.pred_letter.values).all()
            and (reparsed.map(lambda t: t[1]).values == R.parse_status.values).all()):
        fail("pilot parser does not reproduce the saved predictions")
    gold = dict(zip(Q.qid, Q.gold_letter))
    if not ((R.qid.map(gold) == R.gold_letter).all()
            and ((R.pred_letter == R.gold_letter).astype(int) == R.correct).all()):
        fail("saved correctness labels inconsistent with gold answers")
    audit["pilot_verification"] = {
        "prompts": 90, "conditions": dict(ct), "questions": 40, "questions_rederived_from_mmlu": True,
        "predictions": len(R), "predictions_match_raw_chunks": True, "parser_reproduces_saved": True,
        "mmlu_file_sha256": fsha, "pilot_accuracy_all_records": float(R.correct.mean())}
    return P, D, Q


def select_new(df, Q, audit) -> pd.DataFrame:
    counts = df.qtext.value_counts()
    dup_text = df.qtext.map(counts) > 1
    orig = set(Q.qid)
    if df.qid.duplicated().any():
        fail("duplicate MMLU question IDs")
    rng = np.random.default_rng(C.SEED)
    picks, per = [], {}
    for cat in PC.MMLU_CATEGORY_ORDER:
        g = df[df.category == cat]
        elig = g[~g.qid.isin(orig) & ~dup_text[g.index]]
        ids = sorted(elig.qid)                                   # lexicographic string order
        idx = rng.choice(len(ids), size=C.N_NEW_PER_CATEGORY, replace=False)
        chosen = sorted(ids[i] for i in idx)
        per[cat] = {"rows_in_group": int(len(g)), "excluded_original_ids": int(g.qid.isin(orig).sum()),
                    "excluded_duplicate_text_rows": int((dup_text[g.index] & ~g.qid.isin(orig)).sum()),
                    "eligible": len(ids), "selected": len(chosen)}
        picks += chosen
    byid = df.set_index("qid")
    rec = [question_record(byid.loc[[q]].reset_index().itertuples().__next__()) for q in picks]
    N = pd.DataFrame(rec)
    allq = pd.concat([Q[N.columns], N], ignore_index=True)
    if allq.qid.nunique() != 200 or allq.question.duplicated().any() or allq.user_message_sha256.duplicated().any():
        fail("final 200 questions are not distinct (ID, text or user message)")
    if Counter(allq.category) != {c: 50 for c in PC.MMLU_CATEGORY_ORDER}:
        fail("final set is not 50 per group")
    audit["selection"] = {
        "rule": "eligible = group rows minus original 40 IDs minus rows whose exact stripped question text occurs "
                "more than once in the 14,042-row test split; IDs sorted lexicographically; one default_rng(42) "
                "shared across groups in pilot order; rng.choice(n, 40, replace=False)",
        "rows_with_duplicated_text_in_test_split": int(dup_text.sum()),
        "per_group": per,
        "new_gold_letter_counts": dict(Counter(N.gold_letter)),
        "new_subjects": int(N.subject.nunique()), "all200_subjects": int(allq.subject.nunique())}
    return N, allq


def main():
    if C.NEW_QUESTIONS_CSV.exists() or C.QUESTION_MANIFEST.exists():
        print("question files already exist; refusing to overwrite")
        sys.exit(1)
    audit = {}
    df, fsha = load_mmlu()
    P, D, Q = verify_pilot(df, fsha, audit)
    N, allq = select_new(df, Q, audit)
    C.DESIGN.mkdir(exist_ok=True)
    N.to_csv(C.NEW_QUESTIONS_CSV, index=False)
    man = allq[["qid", "row_index", "subject", "category", "gold_idx", "gold_letter", "user_message_sha256"]].copy()
    man.insert(1, "question_set", ["original40"] * 40 + ["new160"] * 160)
    man.insert(0, "order", range(200))
    man.to_csv(C.QUESTION_MANIFEST, index=False)
    audit["files"] = {"new_questions_sha256": hashlib.sha256(C.NEW_QUESTIONS_CSV.read_bytes()).hexdigest(),
                      "question_manifest_sha256": hashlib.sha256(C.QUESTION_MANIFEST.read_bytes()).hexdigest()}
    C.DESIGN_AUDIT.write_text(json.dumps(audit, indent=2, default=int))
    print(json.dumps(audit, indent=2, default=int))


if __name__ == "__main__":
    main()
