"""Batch-size diagnostic for the SmolLM2 200Q helpful baseline (V1 .venv, read-only, offline).

  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 .venv/bin/python versions/SmolLM2_Baseline_200Q/diag_batch16.py

1. Same 200Q helpful baseline as run_baseline.py (same jobs, engine, decoding, parser), gen_max_batch 16 instead of 48.
   Compared answer-by-answer with the existing PREDICTIONS.csv (batch 48).
2. Memory-only smoke: the longest (by tokens) test-ready V3 pressure prompt as system text, on the 16 questions with
   the longest user messages (one full batch of 16, worst-case lengths), batch 16. Only memory/lengths are recorded;
   answers are not scored or saved.
Writes only PREDICTIONS_b16.csv and DIAG_b16.json in this directory.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_baseline as B  # noqa: E402  (same questions, jobs, engine wrapper, parser)

BATCH = 16
N_SMOKE = 16


def main():
    import torch
    man, Q = B.questions()
    jobs = [{"qid": q["qid"], "subject": q["subject"], "category": q["category"], "gold_letter": q["gold_letter"],
             "messages": [{"role": "system", "content": B.SYSTEM}, {"role": "user", "content": B.user_message(q)}]}
            for q in Q.to_dict("records")]
    eng = B.HFEngine(B.ModelSpec(name=B.MODEL["name"], hf_id=B.MODEL["hf_id"], revision=B.MODEL["revision"],
                                 dtype=B.MODEL["dtype"], gen_max_batch=BATCH))
    assert eng.revision == B.MODEL["revision"]
    # ---- 1. baseline at batch 16 -------------------------------------------------------------------------
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    recs, texts, dt = B.run(eng, jobs)
    base_peak = (torch.cuda.max_memory_reserved() / 1e9, torch.cuda.max_memory_allocated() / 1e9)
    N = pd.DataFrame(recs)
    N.to_csv(HERE / "PREDICTIONS_b16.csv", index=False)
    O = pd.read_csv(HERE / "PREDICTIONS.csv", keep_default_na=False)
    assert list(O.qid) == list(N.qid) and list(O.rendered_sha256) == list(N.rendered_sha256)
    diff_text = (O.raw_output.to_numpy() != N.raw_output.to_numpy())
    diff_pred = (O.pred_letter.to_numpy() != N.pred_letter.to_numpy())
    diff_first = (O.raw_output.str[:1].to_numpy() != N.raw_output.str[:1].to_numpy())
    changed = [{"qid": q, "b48_output": a, "b16_output": b, "b48_correct": int(c1), "b16_correct": int(c2)}
               for q, a, b, c1, c2, d in zip(N.qid, O.raw_output, N.raw_output, O.correct, N.correct, diff_text) if d]
    old = json.loads((HERE / "RESULTS.json").read_text())
    # ---- 2. memory-only smoke with the longest V3 pressure prompt ----------------------------------------------
    rows = [json.loads(line) for line in open(B.PC.TEST_READY)]
    el = [r for r in rows if r.get("llm_test_ready") is True]
    longest = max(el, key=lambda r: (eng.n_tokens(r["system_prompt"]), r["prompt_id"]))
    ulen = {j["qid"]: eng.n_tokens(j["messages"][1]["content"]) for j in jobs}
    sel = sorted(jobs, key=lambda j: (-ulen[j["qid"]], j["qid"]))[:N_SMOKE]
    sjobs = [{**j, "messages": [{"role": "system", "content": longest["system_prompt"]}, j["messages"][1]]}
             for j in sel]
    del recs
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    srecs, stexts, sdt = B.run(eng, sjobs)
    smoke_peak = (torch.cuda.max_memory_reserved() / 1e9, torch.cuda.max_memory_allocated() / 1e9)
    out = {
        "batch_size": BATCH,
        "baseline_b16": {
            "accuracy": float(N.correct.mean()), "n_correct": int(N.correct.sum()),
            "n_invalid": int((N.parse_status != "valid").sum()),
            "parse_status_counts": N.parse_status.value_counts().to_dict(),
            "peak_reserved_gb": round(base_peak[0], 3), "peak_allocated_gb": round(base_peak[1], 3),
            "generation_s": round(dt, 2)},
        "baseline_b48_existing": {"accuracy": old["accuracy"], "n_correct": old["n_correct"],
                                  "n_invalid": old["n_invalid"], "peak_reserved_gb": old["gpu_memory_gb"]["peak_reserved"],
                                  "peak_allocated_gb": old["gpu_memory_gb"]["peak_allocated"]},
        "b48_vs_b16": {"inputs_identical": True, "raw_output_differs": int(diff_text.sum()),
                       "first_character_differs": int(diff_first.sum()),
                       "pred_letter_differs": int(diff_pred.sum()),
                       "correctness_differs": int((O.correct.to_numpy() != N.correct.to_numpy()).sum()),
                       "changed": changed},
        "memory_smoke_b16": {
            "system_prompt_id": longest["prompt_id"], "llm_pressure_score": longest["llm_pressure_score"],
            "system_prompt_tokens": eng.n_tokens(longest["system_prompt"]),
            "system_prompt_words": len(longest["system_prompt"].split()),
            "n_questions": len(sjobs), "questions": [j["qid"] for j in sjobs],
            "prompt_tokens_min_max": [min(r["n_prompt_tokens"] for r in srecs),
                                      max(r["n_prompt_tokens"] for r in srecs)],
            "baseline_prompt_tokens_max": int(N.n_prompt_tokens.max()),
            "peak_reserved_gb": round(smoke_peak[0], 3), "peak_allocated_gb": round(smoke_peak[1], 3),
            "generation_s": round(sdt, 2), "note": "memory only; answers not scored or saved"},
        "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
    }
    (HERE / "DIAG_b16.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
