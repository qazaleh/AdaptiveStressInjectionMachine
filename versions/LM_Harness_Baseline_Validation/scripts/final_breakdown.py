"""Final per-example and per-task separation of outcomes for the 50-example baseline (HARNESS_VARIANT=override).

Layers (kept in separate columns; none changes an official score):
  1. official metrics (Harness per-sample values)
  2. automatic diagnostic class (collect.py) / BBH rule-based audit label (bbh_audit.py)
  3. manual reading (MANUAL_REVIEW.csv) for: GSM8K automatic 'model_error', BBH audit 'needs_review'/'no_answer'
Final outcome = manual label if reviewed, else automatic/audit class. Outcomes: correct_official |
correct_answer_format_rejected | model_error | ambiguous_flagged | truncation.
Writes override/BASELINE_FAILURE_BREAKDOWN.csv and override/work/final_rows.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "scripts"))
import hconfig as H  # noqa: E402

MAP_AUTO = {"correct": "correct_official", "format_scoring_error": "correct_answer_format_rejected",
            "model_error": "model_error", "truncation": "truncation", "no_final_answer": "ambiguous_flagged"}
MAP_AUDIT = {"official_correct": "correct_official",
             "correct_answer_rejected_by_official_extractor": "correct_answer_format_rejected",
             "wrong_answer": "model_error", "needs_review": "ambiguous_flagged", "no_answer": "ambiguous_flagged"}
MAP_MANUAL = {"format_scoring": "correct_answer_format_rejected", "model_error": "model_error",
              "ambiguous": "ambiguous_flagged", "truncation": "truncation"}


def main():
    R = pd.read_csv(H.WORK / "baseline_rows.csv", keep_default_na=False)
    A = pd.read_csv(H.OUT / "BBH_ANSWER_EXTRACTION_AUDIT_phasecombined.csv", keep_default_na=False)
    M = pd.read_csv(H.OUT / "MANUAL_REVIEW.csv", keep_default_na=False)
    audit = {(r.task, int(r.doc_id)): r.audit_label for r in A.itertuples()}
    man = {(r.task, int(r.doc_id)): r for r in M.itertuples()}
    out = []
    for r in R.itertuples():
        k = (r.task, int(r.doc_id))
        auto = MAP_AUDIT[audit[k]] if r.task.startswith("bbh") else MAP_AUTO[r.failure_type]
        final = MAP_MANUAL[man[k].manual_label] if k in man else auto
        out.append({"task": r.task, "doc_id": int(r.doc_id), "official_correct": int(r.correct),
                    "automatic_or_audit_class": auto, "manually_reviewed": k in man,
                    "manual_note": man[k].manual_note if k in man else "", "final_outcome": final,
                    "source": r.source})
    F = pd.DataFrame(out)
    F.to_csv(H.WORK / "final_rows.csv", index=False)
    T = F.groupby(["task", "final_outcome"]).size().unstack(fill_value=0)
    for c in ["correct_official", "correct_answer_format_rejected", "model_error", "ambiguous_flagged", "truncation"]:
        if c not in T:
            T[c] = 0
    T = T[["correct_official", "correct_answer_format_rejected", "model_error", "ambiguous_flagged", "truncation"]]
    T["n"] = T.sum(1)
    T["n_manually_reviewed"] = F.groupby("task").manually_reviewed.sum()
    T = T.loc[H.TASKS]
    T.to_csv(H.OUT / "BASELINE_FAILURE_BREAKDOWN.csv")
    print(T.to_string())


if __name__ == "__main__":
    main()
