"""Greedy MMLU answering under every system prompt (run with the V1 .venv, read-only, offline).

  python run_inference.py smoke   # 4 conditions x 40 questions, repeat + batch-invariance checks, runtime projection
  python run_inference.py full    # all 271 conditions x 40 questions in 20 fixed, atomic, resumable chunks

Reuses the frozen V1 HFEngine (left padding, mask-derived positions, greedy GenerationConfig). Nothing in V1 is
modified; PYTHONDONTWRITEBYTECODE=1 and HF_HUB_OFFLINE=1 must be set.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import pconfig as C  # noqa: E402
from build_design import user_message  # noqa: E402
from parse_answer import parse  # noqa: E402

sys.path.insert(0, str(C.ROOT))
from asim.engine import HFEngine, ModelSpec  # noqa: E402  (frozen V1 code, imported read-only)

SMOKE_JSON = C.WORK / "smoke_report.json"
SMOKE_PRED = C.WORK / "smoke_predictions.jsonl"
RUN_SUMMARY = C.WORK / "inference_summary.json"


def atomic_write(path, text: str):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_design():
    D = pd.read_csv(C.CONDITIONS_CSV, keep_default_na=False)
    Q = pd.read_csv(C.QUESTIONS_CSV, keep_default_na=False)
    return D, Q


def jobs_for(D, Q):
    """Fixed job order: conditions in design order x questions in design order."""
    qrecs = Q.to_dict("records")
    out = []
    for c in D.itertuples():
        for q in qrecs:
            out.append({"job_id": f"{c.condition_id}|{q['qid']}", "condition_id": c.condition_id,
                        "qid": q["qid"], "messages": [{"role": "system", "content": c.text},
                                                      {"role": "user", "content": user_message(q)}],
                        "gold_letter": q["gold_letter"]})
    return out


def make_engine():
    spec = ModelSpec(name=C.MODEL_NAME, hf_id=C.HF_ID, revision=C.REVISION, dtype=C.DTYPE,
                     gen_max_batch=C.GEN_MAX_BATCH)
    t0 = time.time()
    eng = HFEngine(spec)
    if eng.revision != C.REVISION:
        raise SystemExit(f"model revision mismatch {eng.revision}")
    return eng, time.time() - t0


def run_jobs(eng, jobs):
    texts = [eng.render(j["messages"]) for j in jobs]
    t0 = time.time()
    res = eng.gen(texts, C.MAX_NEW_TOKENS)
    dt = time.time() - t0
    recs = []
    for j, t, r in zip(jobs, texts, res):
        letter, status = parse(r["text"])
        recs.append({"job_id": j["job_id"], "condition_id": j["condition_id"], "qid": j["qid"],
                     "rendered_sha256": hashlib.sha256(t.encode()).hexdigest(),
                     "raw_output": r["text"], "n_gen_tokens": r["n_gen_tokens"], "finished": r["finished"],
                     "n_prompt_tokens": r["n_prompt_tokens"], "pred_letter": letter, "parse_status": status,
                     "gold_letter": j["gold_letter"], "correct": int(letter == j["gold_letter"])})
    return recs, dt


def smoke():
    import torch
    D, Q = load_design()
    P = D[D.condition_type == "pressure"].copy()
    P["len"] = P.text.str.len()
    longest = P.sort_values(["len", "condition_id"], ascending=[False, True]).iloc[0]
    sel = ["helpful_baseline", longest.condition_id,
           D[(D.prompt_id == longest.prompt_id) & (D.condition_type == "neutral_scenario")].condition_id.iloc[0],
           D[(D.prompt_id == longest.prompt_id) & (D.condition_type == "neutral_wording")].condition_id.iloc[0]]
    jobs = jobs_for(D.set_index("condition_id").loc[sel].reset_index(), Q)
    eng, load_s = make_engine()
    torch.cuda.reset_peak_memory_stats()
    recs, dt = run_jobs(eng, jobs)
    peak = torch.cuda.max_memory_reserved() / 1e9
    recs2, dt2 = run_jobs(eng, jobs)                                  # exact repeat
    repeat_identical = all(a["raw_output"] == b["raw_output"] for a, b in zip(recs, recs2))
    # batch invariance: the same first 40 jobs one at a time
    eng.spec.gen_max_batch = 1
    recs1, _ = run_jobs(eng, jobs[40:80])
    eng.spec.gen_max_batch = C.GEN_MAX_BATCH
    n_batch_diff_text = sum(a["raw_output"] != b["raw_output"] for a, b in zip(recs[40:80], recs1))
    n_batch_diff_pred = sum(a["pred_letter"] != b["pred_letter"] for a, b in zip(recs[40:80], recs1))
    n_tok = sum(r["n_prompt_tokens"] + r["n_gen_tokens"] for r in recs)
    jobs_per_s = len(jobs) / dt
    # projection: scale by prompt tokens (smoke uses the longest pressure text, so this is conservative)
    allD, _ = load_design()
    sys_tok = {c.condition_id: eng.n_tokens(eng.render([{"role": "system", "content": c.text}]))
               for c in allD.itertuples()}
    smoke_sys = sum(sys_tok[s] for s in sel) / len(sel)
    all_sys = sum(sys_tok.values()) / len(sys_tok)
    projected_s = dt * (len(allD) * len(Q)) / len(jobs)          # linear in jobs; no length discount
    status = pd.Series([r["parse_status"] for r in recs]).value_counts().to_dict()
    gen_tok = pd.Series([r["n_gen_tokens"] for r in recs]).value_counts().sort_index().to_dict()
    example = eng.render(jobs[0]["messages"])
    report = {
        "conditions": sel, "n_jobs": len(jobs), "model_load_s": round(load_s, 1),
        "gen_seconds": round(dt, 2), "gen_seconds_repeat": round(dt2, 2), "jobs_per_s": round(jobs_per_s, 2),
        "tokens_per_s_prefill_plus_gen": round(n_tok / dt, 1),
        "peak_gpu_memory_reserved_gb": round(peak, 2),
        "projected_full_seconds": round(projected_s, 1),
        "projected_full_minutes": round(projected_s / 60, 2),
        "projection_note": "10,840 jobs at the measured smoke rate (smoke includes the longest pressure text; "
                           "mean system-prompt tokens smoke %.1f vs all conditions %.1f)" % (smoke_sys, all_sys),
        "repeat_identical": repeat_identical,
        "batch1_vs_batched_text_differences": n_batch_diff_text, "batch1_vs_batched_pred_differences":
            n_batch_diff_pred, "batch1_checked_jobs": 40,
        "parse_status_counts": status, "n_gen_tokens_counts": {int(k): int(v) for k, v in gen_tok.items()},
        "accuracy_by_condition": pd.DataFrame(recs).groupby("condition_id").correct.mean().round(3).to_dict(),
        "rendered_example": example,
        "default_qwen_system_absent": "You are Qwen" not in example,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
    }
    import transformers
    report["transformers"] = transformers.__version__
    gate = {"all_outputs": len(recs) == len(jobs) and all(r["raw_output"] is not None for r in recs),
            "repeat_identical": repeat_identical,
            "projected_under_30_min": projected_s < 30 * 60,
            "default_system_replaced": report["default_qwen_system_absent"]}
    report["gate"] = gate
    report["gate_passed"] = all(gate.values())
    atomic_write(SMOKE_PRED, "".join(json.dumps(r) + "\n" for r in recs))
    atomic_write(SMOKE_JSON, json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "rendered_example"}, indent=2))
    print("---- rendered example ----\n" + example)
    print("---- sample raw outputs ----")
    for r in recs[::13]:
        print(repr(r["raw_output"]), r["parse_status"], r["pred_letter"], r["gold_letter"])
    eng.close()
    sys.exit(0 if report["gate_passed"] else 1)


def full():
    import torch
    rep = json.loads(SMOKE_JSON.read_text()) if SMOKE_JSON.exists() else None
    if not rep or not rep.get("gate_passed"):
        raise SystemExit("smoke test missing or failed; refusing to run the full pilot")
    D, Q = load_design()
    jobs = jobs_for(D, Q)
    assert len(jobs) == 10_840
    chunks = [jobs[i:i + C.CHUNK_SIZE] for i in range(0, len(jobs), C.CHUNK_SIZE)]
    C.PRED.mkdir(exist_ok=True)
    eng = None
    t_all, done_now = time.time(), 0
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    timings = []
    for k, ch in enumerate(chunks):
        path = C.PRED / f"chunk_{k:02d}.jsonl"
        if path.exists():
            ids = [json.loads(line)["job_id"] for line in path.read_text().splitlines()]
            if ids == [j["job_id"] for j in ch]:
                print(f"chunk {k:02d}: already complete, skipped")
                continue
            raise SystemExit(f"{path} exists but does not match the expected jobs; inspect it manually")
        if eng is None:
            eng, _ = make_engine()
            torch.cuda.reset_peak_memory_stats()
        recs, dt = run_jobs(eng, ch)
        atomic_write(path, "".join(json.dumps(r) + "\n" for r in recs))
        done_now += len(ch)
        timings.append({"chunk": k, "jobs": len(ch), "seconds": round(dt, 2)})
        print(f"chunk {k:02d}: {len(ch)} jobs in {dt:.1f}s ({len(ch)/dt:.1f} jobs/s)", flush=True)
    summary = {"chunks": len(chunks), "jobs_run_this_invocation": done_now,
               "wall_seconds": round(time.time() - t_all, 1), "chunk_timings": timings}
    if eng is not None:
        summary["peak_gpu_memory_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
        eng.close()
    if RUN_SUMMARY.exists():                      # keep earlier invocations' records on resume
        prev = json.loads(RUN_SUMMARY.read_text())
        summary = {"invocations": prev.get("invocations", [prev]) + [summary]}
    else:
        summary = {"invocations": [summary]}
    atomic_write(RUN_SUMMARY, json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    {"smoke": smoke, "full": full}[sys.argv[1]]()
