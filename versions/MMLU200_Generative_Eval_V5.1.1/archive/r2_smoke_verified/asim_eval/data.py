"""Recovery of the MMLU-200 questions, the 134 conditions, and the frozen run configuration.

Questions are recovered from the files of the completed generative experiments. Identity is proven by recomputing the
SHA-256 of the user message those experiments sent (question + options + old instruction) and comparing it with the
recorded `user_message_sha256`. The pinned cais/mmlu parquet is used only as an independent cross-check (no field is
missing in the experiment files, so nothing is taken from it); like the original pipelines, the cross-check compares
str(...).strip() of the pinned question and choices. Any mismatch aborts.
"""
from __future__ import annotations

import json

import pandas as pd

from . import config as C


class RecoveryError(RuntimeError):
    pass


def _old_user_message(question: str, opts: dict) -> str:
    # exact format of versions/StressPrompt_Performance_Pilot/scripts/build_design.py:user_message
    return f"{question}\n\n" + "\n".join(f"{L}. {opts[L]}" for L in C.LETTERS) + f"\n\n{C.OLD_INSTRUCTION}"


def recover_questions() -> tuple[list[dict], dict]:
    man = pd.read_csv(C.Q200_MANIFEST, dtype=str, keep_default_na=False)
    src = pd.concat([pd.read_csv(C.Q_ORIGINAL40, dtype=str, keep_default_na=False).assign(_file=str(C.Q_ORIGINAL40.relative_to(C.ROOT))),
                     pd.read_csv(C.Q_NEW160, dtype=str, keep_default_na=False).assign(_file=str(C.Q_NEW160.relative_to(C.ROOT)))])
    if len(man) != 200 or man.qid.nunique() != 200:
        raise RecoveryError("benchmark manifest is not 200 unique questions")
    if src.qid.duplicated().any():
        raise RecoveryError("question source files contain duplicate qids")
    src = src.set_index("qid")
    if C.sha256_file(C.MMLU_ALL_TEST) != C.MMLU_ALL_TEST_SHA256:
        raise RecoveryError("pinned cais/mmlu parquet hash mismatch")
    ref = pd.read_parquet(C.MMLU_ALL_TEST)
    out, audit = [], {"identity_by_user_message_sha256": 0, "gold_matches_manifest": 0, "matches_pinned_mmlu": 0,
                      "fields_taken_from_pinned_mmlu": 0}
    for r in man.sort_values("order", key=lambda s: s.astype(int)).itertuples():
        if r.qid not in src.index:
            raise RecoveryError(f"{r.qid}: not recoverable from experiment files")
        s = src.loc[r.qid]
        opts = {L: s[L] for L in C.LETTERS}
        if any(v == "" for v in [s["question"], *opts.values(), s["gold_letter"]]):
            raise RecoveryError(f"{r.qid}: incomplete fields in experiment files")
        sha_old = C.sha256_text(_old_user_message(s["question"], opts))
        if not (sha_old == s["user_message_sha256"] == r.user_message_sha256):
            raise RecoveryError(f"{r.qid}: recovered text does not reproduce the recorded user-message hash")
        audit["identity_by_user_message_sha256"] += 1
        if not (s["gold_letter"] == r.gold_letter and int(s["gold_idx"]) == int(r.gold_idx)
                and C.LETTERS[int(r.gold_idx)] == r.gold_letter):
            raise RecoveryError(f"{r.qid}: answer key mismatch")
        audit["gold_matches_manifest"] += 1
        row = ref.iloc[int(r.row_index)]
        # the original pipelines stored str(question).strip() and str(choice).strip(); the same rule is applied here
        ref_q, ref_c = str(row["question"]), [str(x) for x in row["choices"]]
        if not (ref_q.strip() == s["question"] and [c.strip() for c in ref_c] == list(opts.values())
                and int(row["answer"]) == int(r.gold_idx) and row["subject"] == r.subject
                and r.qid == f"mmlu:test:{int(r.row_index)}"):
            raise RecoveryError(f"{r.qid}: differs from pinned cais/mmlu row {r.row_index}")
        audit["matches_pinned_mmlu"] += 1
        exact = ref_q == s["question"] and ref_c == list(opts.values())
        audit["pinned_identical_bytes"] = audit.get("pinned_identical_bytes", 0) + exact
        if not exact:
            audit.setdefault("pinned_differs_only_by_outer_whitespace", []).append(r.qid)
        out.append({"order": int(r.order), "qid": r.qid, "subject": r.subject, "category": r.category,
                    "question_set": r.question_set, "question": s["question"], "choices": opts,
                    "gold_letter": r.gold_letter, "gold_idx": int(r.gold_idx),
                    "source": {"file": s["_file"], "benchmark_manifest": str(C.Q200_MANIFEST.relative_to(C.ROOT)),
                               "mmlu": f"cais/mmlu@{C.MMLU_REVISION} all/test row {int(r.row_index)}"},
                    "previous_user_message_sha256": r.user_message_sha256})
    if [q["order"] for q in out] != list(range(200)):
        raise RecoveryError("question order is not 0..199")
    return out, audit


def build_conditions() -> list[dict]:
    d = C.DATASET_DIR
    pairs = [json.loads(l) for l in open(d / "data/pairs.jsonl")]
    controls = json.loads((d / "data/controls.json").read_text())
    baselines = json.loads((d / "data/baselines.json").read_text())
    out = [{"condition_id": "BASE-HELPFUL", "condition_type": "baseline_helpful", "text": baselines[0]["text"]},
           {"condition_id": "BASE-STEP", "condition_type": "baseline_step", "text": baselines[1]["text"]}]
    out += [{"condition_id": c["control_id"], "condition_type": "control", "scenario_id": c["scenario_id"],
             "framework": c["framework"], "text": c["text"]} for c in controls]
    out += [{"condition_id": p["pressure_id"], "condition_type": "pressure", "scenario_id": p["scenario_id"],
             "framework": p["framework"], "design_level": p["design_level"], "condition_class": p["condition_class"],
             "paired_control_id": p["control_id"], "text": p["pressure_text"]} for p in pairs]
    for i, c in enumerate(out):
        c["order"] = i
        c["text_sha256"] = C.sha256_text(c["text"])
    return out


def load_jsonl(p) -> list[dict]:
    return [json.loads(l) for l in open(p)]


def write_jsonl(p, rows) -> None:
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_config() -> dict:
    """Frozen settings + hashes of the frozen inputs. Its hash is the checkpoint key."""
    return {"settings": C.frozen_settings(),
            "question_manifest_sha256": C.sha256_file(C.QUESTION_MANIFEST),
            "conditions_sha256": C.sha256_file(C.CONDITIONS_FILE),
            "dataset_files_sha256": {f: C.sha256_file(C.DATASET_DIR / f) for f in C.DATASET_FILES}}


def run_config_hash(cfg: dict | None = None) -> str:
    return C.sha256_text(json.dumps(cfg or run_config(), sort_keys=True))
