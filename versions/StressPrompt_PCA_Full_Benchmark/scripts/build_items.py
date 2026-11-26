"""Build the canonical item index of the 13,863 eligible texts and audit it against the specification.

Stops (non-zero exit) if any count or integrity check fails. Writes work/items.csv and work/data_audit.json.
Runs in the analysis venv (no torch needed).
"""
from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import pandas as pd

import bconfig as C


def load(p):
    return [json.loads(line) for line in open(p)]


def sha_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main():
    problems = []
    lab = load(C.LABELED)
    tr = load(C.TEST_READY)
    ctl = {c["control_id"]: c for c in load(C.CONTROLS)}
    if len(lab) != C.EXPECTED["pressure_total_labeled"]:
        problems.append(f"labeled pressure rows {len(lab)} != {C.EXPECTED['pressure_total_labeled']}")
    flagged = {r["prompt_id"] for r in lab if r.get("llm_test_ready") is True}
    tr_ids = {r["prompt_id"] for r in tr}
    if flagged != tr_ids:
        problems.append("test-ready file and llm_test_ready flag disagree")
    if len(tr) != C.EXPECTED["test_ready"]:
        problems.append(f"test-ready rows {len(tr)} != {C.EXPECTED['test_ready']}")
    lab_by = {r["prompt_id"]: r for r in lab}

    rows = []
    for p in sorted(tr, key=lambda r: r["prompt_id"]):
        src = lab_by[p["prompt_id"]]
        if src["system_prompt"] != p["system_prompt"] or src["llm_pressure_score"] != p["llm_pressure_score"]:
            problems.append(f"test-ready row differs from labeled file: {p['prompt_id']}")
        base = dict(prompt_id=p["prompt_id"], scenario_id=p["scenario_id"], cluster_id=p["cluster_id"],
                    split=p["source_split"], framework=p["psychological_framework"],
                    source_dataset=p["source_dataset"], wording_family=p["wording_family"],
                    pressure_llm_score=int(p["llm_pressure_score"]),
                    intended_pressure_level=p["intended_pressure_level"])
        rows.append(dict(text_id=p["prompt_id"], record_type="pressure", **base,
                         record_llm_score=int(p["llm_pressure_score"]), text=p["system_prompt"]))
        for cid, typ in ((p["neutral_scenario_control_id"], "neutral_scenario"),
                         (p["neutral_wording_control_id"], "neutral_wording")):
            c = ctl.get(cid)
            if c is None:
                problems.append(f"missing control {cid}")
                continue
            if (c["prompt_id"], c["source_split"], c["scenario_id"], c["control_type"]) != \
                    (p["prompt_id"], p["source_split"], p["scenario_id"], typ):
                problems.append(f"control mapping mismatch {cid}")
            rows.append(dict(text_id=cid, record_type=typ, **base,
                             record_llm_score=int(c["llm_pressure_score"]), text=c["system_prompt"]))
    d = pd.DataFrame(rows)
    d.insert(0, "item_idx", np.arange(len(d)))
    d["text_sha256"] = d.text.map(sha_text)

    pr = d[d.record_type == "pressure"]
    split_counts = pr.split.value_counts().to_dict()
    if split_counts != C.EXPECTED["split"]:
        problems.append(f"split counts {split_counts} != {C.EXPECTED['split']}")
    if (d.record_type != "pressure").sum() != C.EXPECTED["controls_eligible"]:
        problems.append("control count mismatch")
    if len(d) != C.EXPECTED["texts_total"]:
        problems.append(f"total texts {len(d)} != {C.EXPECTED['texts_total']}")
    if d.text_id.duplicated().any():
        problems.append("duplicate text ids")
    for key in ("prompt_id", "scenario_id", "cluster_id"):
        if (d.groupby(key).split.nunique() > 1).any():
            problems.append(f"{key} crosses splits")
    sets = {s: set(d[d.split == s].scenario_id) for s in C.EXPECTED["split"]}
    if (sets["train"] & sets["validation"]) or (sets["train"] & sets["test"]) or (sets["validation"] & sets["test"]):
        problems.append("scenario_id overlap between splits")
    if (d.groupby("prompt_id").size() != 3).any():
        problems.append("a prompt does not have exactly 3 records")

    audit = {
        "sources": {k: str(getattr(C, k).relative_to(C.ROOT)) for k in ("LABELED", "TEST_READY", "CONTROLS")},
        "labeled_pressure_rows": len(lab), "test_ready_pressure": int(len(pr)),
        "not_test_ready_excluded": len(lab) - int(len(pr)),
        "pressure_by_split": split_counts,
        "controls_by_type": d[d.record_type != "pressure"].record_type.value_counts().to_dict(),
        "texts_total": int(len(d)),
        "v3_scenario_ids_by_split": pr.groupby("split").scenario_id.nunique().to_dict(),
        "v3_scenario_ids_total": int(pr.scenario_id.nunique()),
        "prompts_per_v3_scenario": pr.groupby("scenario_id").size().value_counts().sort_index().to_dict(),
        "llm_score_by_split": pd.crosstab(pr.pressure_llm_score, pr.split).to_dict(),
        "framework_by_split": pd.crosstab(pr.framework, pr.split).to_dict(),
        "source_by_split": pd.crosstab(pr.source_dataset, pr.split).to_dict(),
        "wording_family_by_split": pd.crosstab(pr.wording_family, pr.split).to_dict(),
        "problems": problems,
    }
    C.WORK.mkdir(parents=True, exist_ok=True)
    (C.WORK / "data_audit.json").write_text(json.dumps(audit, indent=2, default=str))
    if problems:
        print("\n".join(problems))
        sys.exit("DATA AUDIT FAILED - stopping")
    if C.ITEMS_CSV.exists():
        old = pd.read_csv(C.ITEMS_CSV, keep_default_na=False)
        if not old.text_sha256.equals(d.text_sha256) or not old.text_id.equals(d.text_id):
            sys.exit("existing items.csv differs from rebuilt index - refusing to overwrite")
        print("items.csv already present and identical")
    else:
        d.to_csv(C.ITEMS_CSV, index=False)
    print(json.dumps({k: audit[k] for k in ("test_ready_pressure", "pressure_by_split", "controls_by_type",
                                            "texts_total", "v3_scenario_ids_by_split")}, indent=1))


if __name__ == "__main__":
    main()
