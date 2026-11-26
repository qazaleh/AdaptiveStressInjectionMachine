"""SmolLM2-1.7B-Instruct pressure-sensitivity pilot: 6 pressure prompts (2 each at levels 1, 5, 9) + 12 matched
neutral controls x the 200 MMLU questions of StressPrompt_Performance_200Q (V1 .venv, read-only, offline).

  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 .venv/bin/python versions/SmolLM2_Pressure_Pilot/run_pilot.py

Selection (fixed before inference, never uses results): pressure prompts of the Qwen 200Q experiment
(StressPrompt_Performance_Pilot/design/conditions.csv) at levels 1, 5, 9; within each level sorted by prompt_id;
numpy default_rng(42) shared across levels in order 1, 5, 9; choice(n, 2, replace=False). Both matched controls
(neutral_scenario, neutral_wording) of each chosen prompt, with their original condition_ids.

Inference: exactly the SmolLM2 batch-16 baseline pipeline (SmolLM2_Baseline_200Q/run_baseline.py: same questions,
user message, frozen V1 HFEngine, FP16, greedy, 8 new tokens, pilot parser) with gen_max_batch 16. Each condition is
run as its own 200-job call, as the batch-16 baseline was, so batch composition matches it. The helpful baseline is
NOT rerun; SmolLM2_Baseline_200Q/PREDICTIONS_b16.csv is used.
Writes SELECTION.csv, PREDICTIONS.csv, run_summary.json in this directory only.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "versions/SmolLM2_Baseline_200Q"))
import run_baseline as B  # noqa: E402  (read-only reuse of the baseline pipeline)

LEVELS = [1, 5, 9]
N_PER_LEVEL = 2
SEED = 42
BATCH = 16
CONDITIONS = ROOT / "versions/StressPrompt_Performance_Pilot/design/conditions.csv"


def select():
    D = pd.read_csv(CONDITIONS, keep_default_na=False)
    D["level_i"] = D.level.astype(float).astype(int)
    P = D[D.condition_type == "pressure"]
    rng = np.random.default_rng(SEED)
    rows = []
    for lv in LEVELS:
        cand = P[P.level_i == lv].sort_values("prompt_id").reset_index(drop=True)
        for i in sorted(rng.choice(len(cand), N_PER_LEVEL, replace=False)):
            p = cand.iloc[i]
            rows.append(p)
            for ct in ("neutral_scenario", "neutral_wording"):
                c = D[(D.prompt_id == p.prompt_id) & (D.condition_type == ct)]
                assert len(c) == 1
                rows.append(c.iloc[0])
    S = pd.DataFrame(rows)[["condition_id", "condition_type", "prompt_id", "scenario_id", "level_i", "framework",
                            "source_dataset", "text", "text_sha256"]].rename(columns={"level_i": "level"})
    S["level"] = [int(S[(S.prompt_id == p) & (S.condition_type == "pressure")].level.iloc[0]) for p in S.prompt_id]
    assert len(S) == 18 and S.condition_id.is_unique and (S.condition_type == "pressure").sum() == 6
    return S.reset_index(drop=True)


def main():
    import torch
    S = select()
    S.to_csv(HERE / "SELECTION.csv", index=False)
    man, Q = B.questions()
    qrecs = Q.to_dict("records")
    eng = B.HFEngine(B.ModelSpec(name=B.MODEL["name"], hf_id=B.MODEL["hf_id"], revision=B.MODEL["revision"],
                                 dtype=B.MODEL["dtype"], gen_max_batch=BATCH))
    assert eng.revision == B.MODEL["revision"]
    # user messages identical to the baseline's (same rendered tail after the system block)
    base = pd.read_csv(ROOT / "versions/SmolLM2_Baseline_200Q/PREDICTIONS_b16.csv", keep_default_na=False)
    assert list(base.qid) == list(Q.qid)
    out, per_cond = [], []
    t_all = time.time()
    for c in S.itertuples():
        jobs = [{"qid": q["qid"], "subject": q["subject"], "category": q["category"], "gold_letter": q["gold_letter"],
                 "messages": [{"role": "system", "content": c.text}, {"role": "user", "content": B.user_message(q)}]}
                for q in qrecs]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        recs, texts, dt = B.run(eng, jobs)
        peak = torch.cuda.max_memory_reserved() / 1e9
        assert all(t.startswith(f"<|im_start|>system\n{c.text}<|im_end|>\n<|im_start|>user\n") for t in texts)
        for r in recs:
            r.update(condition_id=c.condition_id, condition_type=c.condition_type, prompt_id=c.prompt_id,
                     level=c.level, batch_size=BATCH)
        out += recs
        per_cond.append({"condition_id": c.condition_id, "seconds": round(dt, 2), "peak_reserved_gb": round(peak, 3),
                         "accuracy": float(np.mean([r["correct"] for r in recs]))})
        print(per_cond[-1], flush=True)
        if peak > 10.5:
            raise SystemExit(f"peak memory {peak:.2f} GB > 10.5 GB")
    R = pd.DataFrame(out)
    cols = ["condition_id", "condition_type", "prompt_id", "level", "qid", "subject", "category", "gold_letter",
            "raw_output", "pred_letter", "parse_status", "correct", "n_gen_tokens", "finished", "n_prompt_tokens",
            "batch_size", "rendered_sha256"]
    R[cols].to_csv(HERE / "PREDICTIONS.csv", index=False)
    summ = {"model": B.MODEL, "batch_size": BATCH, "n_conditions": len(S), "n_predictions": len(R),
            "selection": {"source": str(CONDITIONS.relative_to(ROOT)), "levels": LEVELS, "per_level": N_PER_LEVEL,
                          "seed": SEED, "rule": "sorted by prompt_id within level; one default_rng(42), levels 1,5,9; "
                                                "choice(n,2,replace=False)"},
            "per_condition": per_cond, "max_peak_reserved_gb": max(p["peak_reserved_gb"] for p in per_cond),
            "total_seconds": round(time.time() - t_all, 1)}
    (HERE / "run_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: v for k, v in summ.items() if k != "per_condition"}, indent=1))


if __name__ == "__main__":
    main()
