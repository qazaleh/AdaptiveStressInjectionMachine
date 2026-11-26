"""MMLU batch-size-4 validation (HARNESS_VARIANT=override): compare the batch-4 rerun of the 10 Phase A MMLU docs
with the batch-8 Phase A results. Pass criteria (fixed beforehand in hconfig): identical inputs, identical selected
answers and acc, all log-likelihoods finite, max |delta loglik| <= MMLU_B4_TOL. Writes work/mmlu_b4_validation.json
and work/mmlu_b4_comparison.csv."""
from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "scripts"))
import hconfig as H  # noqa: E402

assert H.VARIANT == "override"


def samples(group):
    out = {}
    for f in glob.glob(str(H.LOGS / "phaseA" / group / "*" / "samples_*.jsonl")):
        task = Path(f).name[len("samples_"):].rsplit("_", 1)[0]
        for line in open(f):
            s = json.loads(line)
            args = [(v["arg_0"], v["arg_1"]) for _, v in sorted(s["arguments"].items(),
                                                                key=lambda kv: int(kv[0].rsplit("_", 1)[-1]))]
            out[(task, s["doc_id"])] = {"args": args, "ll": [float(x[0][0]) for x in s["resps"]],
                                        "acc": float(s["acc"]), "gold": s["target"]}
    return out


def main():
    b8, b4 = samples("mmlu"), samples("mmlu_b4")
    rows = []
    for k in sorted(b8):
        a, b = b8[k], b4[k]
        sa, sb = max(range(4), key=lambda i: a["ll"][i]), max(range(4), key=lambda i: b["ll"][i])
        d = [abs(x - y) for x, y in zip(a["ll"], b["ll"])]
        rows.append({"task": k[0], "doc_id": k[1], "inputs_identical": a["args"] == b["args"],
                     **{f"ll_b8_{L}": a["ll"][i] for i, L in enumerate("ABCD")},
                     **{f"ll_b4_{L}": b["ll"][i] for i, L in enumerate("ABCD")},
                     "selected_b8": "ABCD"[sa], "selected_b4": "ABCD"[sb], "acc_b8": a["acc"], "acc_b4": b["acc"],
                     "max_abs_delta": max(d), "finite": all(math.isfinite(x) for x in a["ll"] + b["ll"])})
    R = pd.DataFrame(rows)
    R.to_csv(H.WORK / "mmlu_b4_comparison.csv", index=False)
    checks = {"n_docs_10": len(R) == 10 and set(b4) == set(b8),
              "inputs_identical": bool(R.inputs_identical.all()),
              "selected_identical": bool((R.selected_b8 == R.selected_b4).all()),
              "acc_identical": bool((R.acc_b8 == R.acc_b4).all()),
              "all_finite": bool(R.finite.all()),
              f"max_abs_delta_le_{H.MMLU_B4_TOL}": bool(R.max_abs_delta.max() <= H.MMLU_B4_TOL)}
    run = json.loads((H.WORK / "run_phaseA_mmlu_b4.json").read_text())
    out = {"passed": all(checks.values()), "checks": checks, "tolerance_nats": H.MMLU_B4_TOL,
           "max_abs_delta": float(R.max_abs_delta.max()), "n_exactly_equal_logliks": int(sum(
               R[f"ll_b8_{L}"].eq(R[f"ll_b4_{L}"]).sum() for L in "ABCD")),
           "peak_gpu_memory_reserved_gb": run["peak_gpu_memory_reserved_gb"], "wall_seconds": run["wall_seconds"],
           "weights_unchanged": run["weights_unchanged"]}
    (H.WORK / "mmlu_b4_validation.json").write_text(json.dumps(out, indent=2))
    print(R[["task", "doc_id", "selected_b8", "selected_b4", "acc_b8", "acc_b4", "max_abs_delta"]].to_string(index=False))
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
