"""BBH answer-extraction AUDIT (diagnostic; the official scorer and official scores are untouched).

  HARNESS_VARIANT=override python bbh_audit.py A     -> override/BBH_ANSWER_EXTRACTION_AUDIT_phaseA.csv
  HARNESS_VARIANT=override python bbh_audit.py combined -> override/BBH_ANSWER_EXTRACTION_AUDIT_phasecombined.csv

For every BBH example it records the official extraction (regex '(?<=the answer is )(.*)(?=.)', take_first) and
official exact_match, the gold answer, the raw output, and an audit reading of the answer the model states:
  boolean_expressions : last "is [quote/markdown] True|False" in the output's final line (primary); if absent, the
                        last True/False token of the final line (fallback, flagged)
  date_understanding  : last "(X)" option letter in the final line; the date written after it (if any) is checked
                        against option X's text in the question
Review flags: no stated answer; fallback used; final line asserts two different answers; an earlier
"answer/result/option is ..." statement conflicts with the final answer; stated date does not match its option text.
Audit labels: official_correct | correct_answer_rejected_by_official_extractor | wrong_answer | no_answer |
needs_review (any flag). The audit label is NOT a score and never replaces exact_match.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "scripts"))
import hconfig as H  # noqa: E402

IS_BOOL = re.compile(r"\bis\s*:?\s*[`*\"'(]*\s*(True|False)\b")
TOKEN_BOOL = re.compile(r"\b(True|False)\b")
OPT = re.compile(r"\(([A-F])\)")
EARLIER = re.compile(r"(?:answer|result|option)\s+(?:is|would be)\s*:?\s*[`*\"']*\s*(\([A-F]\)|True|False)", re.I)


def final_line(text: str) -> str:
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def options_of(doc_input: str) -> dict:
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"^\(([A-F])\)\s*(.+)$", doc_input, re.M)}


def audit_one(task: str, raw: str, gold: str, doc: dict) -> dict:
    last = final_line(raw)
    flags, method, stated = [], None, None
    if "boolean" in task:
        prim = IS_BOOL.findall(last)
        if prim:
            stated, method = prim[-1], "final line: 'is X'"
            if len(set(prim)) > 1:
                flags.append("final line asserts both True and False with 'is'")
        else:
            tok = TOKEN_BOOL.findall(last)
            if tok:
                stated, method = tok[-1], "final line: last True/False token (fallback)"
                flags.append("fallback extraction (no 'is X' in final line)")
    else:
        letters = OPT.findall(last)
        if letters:
            stated, method = f"({letters[-1]})", "final line: last (X)"
            if len(set(letters)) > 1:
                flags.append(f"final line mentions several options {sorted(set(letters))}")
            mm = re.search(r"\(" + letters[-1] + r"\)\s*([0-9]{2}/[0-9]{2}/[0-9]{4})", last)
            opts = options_of(doc.get("input", ""))
            if mm and opts.get(letters[-1]) and mm.group(1) != opts[letters[-1]]:
                flags.append(f"stated date {mm.group(1)} != option {letters[-1]} text {opts[letters[-1]]}")
    if stated is None:
        flags.append("no stated answer in final line")
    earlier = [e if e.startswith("(") else e.capitalize() for e in EARLIER.findall(raw)]
    if stated is not None and earlier and any(e != stated for e in earlier):
        flags.append(f"other 'answer/result/option is' statements: {earlier}")
    return {"audit_stated_answer": stated, "audit_method": method, "audit_final_line": last,
            "audit_flags": "; ".join(flags)}


def main(phase: str):
    if phase == "combined":       # the final 50-example records (Phase A docs 0-4 reused + Phase B docs 5-49)
        raw = [json.loads(line) for line in open(H.OUT / "RAW_OUTPUTS_BASELINE.jsonl")]
        man = {(r["task"], r["doc_id"]): r for r in map(json.loads, open(H.WORK / "manifest_phaseB.jsonl"))}
    else:
        raw = [json.loads(line) for line in open(H.WORK / f"raw_outputs_phase{phase}.jsonl")]
        man = {(r["task"], r["doc_id"]): r for r in map(json.loads, open(H.WORK / f"manifest_phase{phase}.jsonl"))}
    rows = []
    for r in raw:
        if not r["task"].startswith("bbh"):
            continue
        doc = man[(r["task"], r["doc_id"])]["doc"]
        gold = str(r["gold"])
        em = float(r["metrics"]["exact_match|get-answer"])
        a = audit_one(r["task"], r["raw_output"], gold, doc)
        if em == 1.0:
            label = "official_correct"
        elif a["audit_stated_answer"] is None:
            label = "no_answer"
        elif a["audit_flags"]:
            label = "needs_review"
        elif a["audit_stated_answer"] == gold:
            label = "correct_answer_rejected_by_official_extractor"
        else:
            label = "wrong_answer"
        rows.append({"phase": phase, "task": r["task"], "doc_id": r["doc_id"], "gold": gold,
                     "official_extracted": r["filtered"].get("get-answer"), "official_exact_match": em,
                     **a, "audit_label": label, "audit_is_diagnostic_not_a_score": True,
                     "n_output_tokens": r["n_output_tokens"], "raw_output": r["raw_output"]})
    A = pd.DataFrame(rows)
    out = H.OUT / f"BBH_ANSWER_EXTRACTION_AUDIT_phase{phase}.csv"
    A.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    print(A[["task", "doc_id", "gold", "official_extracted", "official_exact_match", "audit_stated_answer",
             "audit_label", "audit_flags"]].to_string(index=False))
    print(A.groupby(["task", "audit_label"]).size())


if __name__ == "__main__":
    main(sys.argv[1])
