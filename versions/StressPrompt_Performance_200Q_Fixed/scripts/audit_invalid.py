"""Step 1: identify every invalid response in the 200Q combined predictions and classify its cause (read-only).

Cause classes (from the saved record only):
  truncated_no_letter : parse_status no_letter, no EOS (finished False) and n_gen_tokens == 8 (the limit)
  finished_no_letter  : parse_status no_letter but the model stopped on its own
  ambiguous           : parse_status ambiguous (a second letter offered as an alternative)
  empty               : parse_status empty
Also lists responses that were truncated at 8 tokens but parsed VALID (a leading letter followed by text).
Writes work/invalid_responses.csv, work/truncated_valid_responses.csv and work/affected_questions.json.
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import fconfig as F  # noqa: E402
from parse_answer import parse  # noqa: E402  (pilot parser, read-only)


def cause(r) -> str:
    if r.parse_status == "ambiguous":
        return "ambiguous"
    if r.parse_status == "empty":
        return "empty"
    if r.parse_status == "no_letter":
        return "truncated_no_letter" if (not r.finished and r.n_gen_tokens == F.PC.MAX_NEW_TOKENS) \
            else "finished_no_letter"
    return "other"


def main():
    R = pd.read_csv(F.ORIG_COMBINED, keep_default_na=False)
    assert len(R) == 54_200 and not R.job_id.duplicated().any()
    # the saved status must be exactly what the original parser gives
    rp = R.raw_output.map(parse)
    assert (rp.map(lambda t: t[1]) == R.parse_status).all()
    bad = R[R.parse_status != "valid"].copy()
    bad["failure_cause"] = [cause(r) for r in bad.itertuples()]
    cols = ["job_id", "qid", "question_set", "subject", "condition_id", "condition_type", "prompt_id", "level",
            "gold_letter", "raw_output", "parse_status", "n_gen_tokens", "finished", "failure_cause"]
    bad[cols].to_csv(F.AUDIT_CSV, index=False)
    trunc_valid = R[(R.parse_status == "valid") & (~R.finished.astype(bool))]
    trunc_valid[cols[:-1]].to_csv(F.WORK / "truncated_valid_responses.csv", index=False)
    affected = sorted(bad.qid.unique(), key=lambda q: int(q.split(":")[-1]))
    man = pd.read_csv(F.QC.QUESTION_MANIFEST, keep_default_na=False)
    order = [q for q in man.qid if q in set(affected)]          # manifest order
    info = {
        "n_records": len(R), "n_invalid": len(bad),
        "by_cause": bad.failure_cause.value_counts().to_dict(),
        "by_parse_status": bad.parse_status.value_counts().to_dict(),
        "by_question": bad.qid.value_counts().to_dict(),
        "by_question_and_condition_type": {q: g.condition_type.value_counts().to_dict() for q, g in bad.groupby("qid")},
        "raw_output_counts": bad.raw_output.value_counts().to_dict(),
        "affected_questions_manifest_order": order,
        "truncated_but_valid": {"n": len(trunc_valid), "by_question": trunc_valid.qid.value_counts().to_dict(),
                                "in_affected_questions": int(trunc_valid.qid.isin(affected).sum()),
                                "in_unaffected_questions": int((~trunc_valid.qid.isin(affected)).sum())},
        "n_gen_tokens_counts": {int(k): int(v) for k, v in R.n_gen_tokens.value_counts().sort_index().items()},
    }
    F.AFFECTED_JSON.write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
