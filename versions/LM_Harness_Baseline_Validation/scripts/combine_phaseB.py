"""Combine Phase A (docs 0-4) and Phase B (docs 5-49) into the 50-example baseline (HARNESS_VARIANT=override).

Reuse rule: MMLU is never reused (Phase A MMLU ran at batch 8, Phase B MMLU at batch 4; all 50 come from Phase B).
For generative tasks (batch 8 in both phases) a Phase A record replaces the Phase B record of the same (task, doc_id) only when the rendered input and
the request arguments (including generation settings) are identical. All metric values are the Harness's own
per-sample values; per-task metrics are their means (the Harness's 'mean' aggregation). Phase B's rerun of docs 0-4
is compared with Phase A and reported (FP16 batch-composition differences are possible).
Writes override/BASELINE_RESULTS.csv, override/work/baseline_rows.csv, override/RAW_OUTPUTS_BASELINE.jsonl,
override/work/phaseB_combine.json.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "scripts"))
import hconfig as H  # noqa: E402

assert H.VARIANT == "override"


def main():
    A = pd.read_csv(H.OUT / "SMOKE_RESULTS.csv", keep_default_na=False)
    B = pd.read_csv(H.WORK / "phaseB_rows.csv", keep_default_na=False)
    mA = {(r["task"], r["doc_id"]): r for r in map(json.loads, open(H.WORK / "manifest_phaseA.jsonl"))}
    mB = {(r["task"], r["doc_id"]): r for r in map(json.loads, open(H.WORK / "manifest_phaseB.jsonl"))}
    rawA = {(r["task"], r["doc_id"]): r for r in map(json.loads, open(H.WORK / "raw_outputs_phaseA.jsonl"))}
    rawB = {(r["task"], r["doc_id"]): r for r in map(json.loads, open(H.WORK / "raw_outputs_phaseB.jsonl"))}
    assert len(B) == 300 and len(A) == 30
    reuse, rerun_same, rerun_diff = [], [], []
    rows, raws = [], []
    for _, b in B.iterrows():
        k = (b.task, int(b.doc_id))
        if k in mA and H.FAMILY[b.task] != "MMLU":      # MMLU Phase A ran at batch 8; Phase B MMLU at batch 4
            ok = mA[k]["rendered_input"] == mB[k]["rendered_input"] and mA[k]["arguments"] == mB[k]["arguments"]
            if not ok:
                raise SystemExit(f"Phase A record {k} not compatible with Phase B; stop")
            a = A[(A.task == b.task) & (A.doc_id.astype(int) == k[1])].iloc[0]
            same = (rawA[k].get("raw_output") == rawB[k].get("raw_output")) if "raw_output" in rawA[k] else \
                (rawA[k]["loglikelihoods"] == rawB[k]["loglikelihoods"])
            (rerun_same if same else rerun_diff).append(f"{k[0]}:{k[1]}")
            reuse.append(f"{k[0]}:{k[1]}")
            rows.append({**a.to_dict(), "source": "phaseA_reused"})
            raws.append({**rawA[k], "source": "phaseA_reused"})
        else:
            rows.append({**b.to_dict(), "source": "phaseB"})
            raws.append({**rawB[k], "source": "phaseB"})
    R = pd.DataFrame(rows)
    R.to_csv(H.WORK / "baseline_rows.csv", index=False)
    (H.OUT / "RAW_OUTPUTS_BASELINE.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raws))
    # Harness's own 50-example aggregates (Phase B run, which recomputed docs 0-4)
    hres = {}
    for f in glob.glob(str(H.LOGS / "phaseB" / "*" / "*" / "results_*.json")):
        hres.update(json.load(open(f))["results"])
    summ = []
    for task in H.TASKS:
        g = R[R.task == task]
        row = {"task": task, "family": H.FAMILY[task], "n_examples": len(g),
               "n_reused_from_phaseA": int((g.source == "phaseA_reused").sum())}
        for k, f in H.PRIMARY_METRICS[task]:
            col = "acc" if H.FAMILY[task] == "MMLU" else f"metric:{k}|{f}"
            vals = g[col].astype(float)
            row[f"{k}[{f}]"] = round(float(vals.mean()), 4)
            row[f"{k}[{f}]_n_correct"] = int(vals.sum())
            hk = hres.get(task, {})
            row[f"{k}[{f}]_harness_phaseB_run"] = hk.get(f"{k},{f}")
            row[f"{k}[{f}]_harness_stderr"] = hk.get(f"{k}_stderr,{f}")
        if H.FAMILY[task] != "MMLU":
            row["n_strict_extractor_invalid"] = int((g.invalid_strict.astype(str) == "True").sum())
            row["n_truncated_token_limit"] = int((g.truncated_token_limit.astype(str) == "True").sum())
            row["n_stopped_before_answer"] = int((g.stopped_before_answer.astype(str) == "True").sum())
            row["mean_output_tokens"] = round(float(g.n_output_tokens.astype(float).mean()), 1)
            row["max_output_tokens"] = int(g.n_output_tokens.astype(float).max())
        else:
            row["n_strict_extractor_invalid"] = 0
            row["n_truncated_token_limit"] = 0
            row["n_stopped_before_answer"] = 0
        for ft in ["correct", "model_error", "format_scoring_error", "truncation", "no_final_answer"]:
            row[f"n_{ft}"] = int((g.failure_type == ft).sum())
        summ.append(row)
    S = pd.DataFrame(summ)
    S.to_csv(H.OUT / "BASELINE_RESULTS.csv", index=False)
    info = {"reused_from_phaseA": len(reuse), "phaseB_rerun_identical_to_phaseA": len(rerun_same),
            "phaseB_rerun_different_from_phaseA": rerun_diff,
            "harness_phaseB_aggregates": {t: {k: v for k, v in d.items() if "," in k and "stderr" not in k}
                                          for t, d in hres.items()}}
    (H.WORK / "phaseB_combine.json").write_text(json.dumps(info, indent=2))
    pd.set_option("display.width", 250)
    print(S.T.to_string())
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
