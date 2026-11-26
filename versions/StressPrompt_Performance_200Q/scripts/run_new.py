"""Greedy MMLU answering for the 160 NEW questions under all 271 pilot conditions (V1 .venv, read-only, offline).

  python run_new.py smoke   # 32 inputs (pilot smoke conditions x 8 longest new questions) + preflight checks
  python run_new.py full    # 271 x 160 = 43,360 jobs in 80 fixed, atomic, resumable chunks of 542

Everything that touches the model is the pilot's own code, imported read-only: jobs_for (message construction),
make_engine (frozen V1 HFEngine, FP16, gen_max_batch 48), run_jobs (render, greedy generate, 8 new tokens, parse).
The existing 10,840 pilot answers are never regenerated.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import qconfig as C  # noqa: E402
import run_inference as RI  # noqa: E402  (pilot inference code, read-only)

PC = C.PC
SMOKE_JSON = C.WORK / "smoke_report.json"
SMOKE_PRED = C.WORK / "smoke_predictions.jsonl"
RUN_SUMMARY = C.WORK / "inference_summary.json"


def load():
    D = pd.read_csv(C.PILOT_CONDITIONS, keep_default_na=False)
    N = pd.read_csv(C.NEW_QUESTIONS_CSV, keep_default_na=False)
    man = pd.read_csv(C.QUESTION_MANIFEST, keep_default_na=False)
    if list(man[man.question_set == "new160"].qid) != list(N.qid) or len(N) != C.N_NEW:
        raise SystemExit("new question file does not match QUESTION_MANIFEST.csv")
    return D, N


def new_jobs():
    D, N = load()
    jobs = RI.jobs_for(D, N)                 # conditions in pilot design order x new questions in manifest order
    assert len(jobs) == C.N_NEW_JOBS and len({j["job_id"] for j in jobs}) == C.N_NEW_JOBS
    return D, N, jobs


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def smoke():
    import torch
    import transformers
    D, N, jobs = new_jobs()
    eng, load_s = RI.make_engine()
    # ---- input checks (tokenizer only) --------------------------------------------------------------
    # (1) the pilot's 10,840 inputs re-render to exactly the rendered_sha256 stored with their saved answers
    Qp = pd.read_csv(C.PILOT_QUESTIONS, keep_default_na=False)
    pilot_jobs = RI.jobs_for(D, Qp)
    stored = pd.read_csv(C.PILOT_PREDICTIONS, keep_default_na=False).set_index("job_id").rendered_sha256
    pilot_mismatch = sum(sha(eng.render(j["messages"])) != stored[j["job_id"]] for j in pilot_jobs)
    # (2) the new inputs: same template, system text verbatim, user message identical across the 271 conditions
    texts = [eng.render(j["messages"]) for j in jobs]
    ntok = [eng.n_tokens(t) for t in texts]
    umsg = pd.Series([j["messages"][1]["content"] for j in jobs]).groupby([j["qid"] for j in jobs]).nunique()
    man = pd.read_csv(C.QUESTION_MANIFEST).set_index("qid").user_message_sha256
    umsg_hash_ok = all(sha(j["messages"][1]["content"]) == man[j["qid"]] for j in jobs)
    sys_ok = all(t.startswith(f"<|im_start|>system\n{j['messages'][0]['content']}<|im_end|>\n<|im_start|>user\n")
                 and t.endswith("<|im_end|>\n<|im_start|>assistant\n") for j, t in zip(jobs, texts))
    # ---- 32 smoke inputs: the pilot's 4 smoke conditions x the 8 longest new questions ---------------
    pilot_smoke = json.loads((PC.WORK / "smoke_report.json").read_text())["conditions"]
    qlen = {q.qid: eng.n_tokens(RI.user_message(q._asdict())) for q in N.itertuples()}
    longest_q = sorted(qlen, key=lambda q: (-qlen[q], q))[:8]
    sel = [j for j in jobs if j["condition_id"] in pilot_smoke and j["qid"] in longest_q]
    assert len(sel) == C.N_SMOKE
    torch.cuda.reset_peak_memory_stats()
    recs, dt = RI.run_jobs(eng, sel)
    peak = torch.cuda.max_memory_reserved() / 1e9
    recs2, dt2 = RI.run_jobs(eng, sel)
    repeat_identical = all(a["raw_output"] == b["raw_output"] for a, b in zip(recs, recs2))
    eng.spec.gen_max_batch = 1                                   # pilot's batch-invariance diagnostic
    recs1, _ = RI.run_jobs(eng, sel)
    eng.spec.gen_max_batch = PC.GEN_MAX_BATCH
    n_b1_text = sum(a["raw_output"] != b["raw_output"] for a, b in zip(recs, recs1))
    n_b1_pred = sum(a["pred_letter"] != b["pred_letter"] for a, b in zip(recs, recs1))
    hash_ok = all(r["rendered_sha256"] == sha(texts[jobs.index(j)]) for r, j in zip(recs, sel))
    # ---- runtime projections (gate on the most pessimistic) -------------------------------------------
    smoke_tok = sum(r["n_prompt_tokens"] for r in recs)
    total_new_tok = sum(ntok)
    pilot_R = pd.read_csv(C.PILOT_PREDICTIONS)
    pilot_tok = int(pilot_R.n_prompt_tokens.sum())
    pilot_s = json.loads((PC.WORK / "inference_summary.json").read_text())["invocations"][0]["wall_seconds"]
    proj = {"smoke_seconds_per_prompt_token_x_new_tokens": dt / smoke_tok * total_new_tok,
            "pilot_fullrun_seconds_per_prompt_token_x_new_tokens": pilot_s / pilot_tok * total_new_tok,
            "pilot_fullrun_seconds_per_job_x_new_jobs": pilot_s / C.N_PILOT_JOBS * C.N_NEW_JOBS}
    projected = max(proj.values())
    rep = {
        "n_jobs": len(sel), "conditions": pilot_smoke, "questions": longest_q,
        "question_user_message_tokens": [qlen[q] for q in longest_q],
        "smoke_prompt_tokens_min_max": [min(r["n_prompt_tokens"] for r in recs),
                                        max(r["n_prompt_tokens"] for r in recs)],
        "model_load_s": round(load_s, 1), "gen_seconds": round(dt, 2), "gen_seconds_repeat": round(dt2, 2),
        "jobs_per_s": round(len(sel) / dt, 2), "prompt_tokens_per_s": round(smoke_tok / dt, 1),
        "peak_gpu_memory_reserved_gb": round(peak, 2),
        "repeat_identical": repeat_identical,
        "batch1_vs_batched_text_differences": n_b1_text, "batch1_vs_batched_pred_differences": n_b1_pred,
        "parse_status_counts": pd.Series([r["parse_status"] for r in recs]).value_counts().to_dict(),
        "n_gen_tokens_counts": {int(k): int(v) for k, v in
                                pd.Series([r["n_gen_tokens"] for r in recs]).value_counts().sort_index().items()},
        "sample_outputs": [[r["job_id"], r["raw_output"], r["parse_status"], r["pred_letter"], r["gold_letter"]]
                           for r in recs[::4]],
        "input_checks": {"pilot_inputs_rerendered": len(pilot_jobs), "pilot_rendered_sha256_mismatches": pilot_mismatch,
                         "new_inputs": len(jobs), "new_prompt_tokens_total": total_new_tok,
                         "new_prompt_tokens_min_mean_max": [min(ntok), round(sum(ntok) / len(ntok), 1), max(ntok)],
                         "pilot_prompt_tokens_total": pilot_tok,
                         "pilot_prompt_tokens_min_mean_max": [int(pilot_R.n_prompt_tokens.min()),
                                                              round(float(pilot_R.n_prompt_tokens.mean()), 1),
                                                              int(pilot_R.n_prompt_tokens.max())],
                         "user_message_identical_across_conditions": bool((umsg == 1).all()),
                         "user_message_sha256_matches_manifest": umsg_hash_ok,
                         "system_text_verbatim_and_template_ok": sys_ok,
                         "smoke_rendered_sha256_ok": hash_ok},
        "projection_seconds": {k: round(v, 1) for k, v in proj.items()},
        "projected_remaining_minutes": round(projected / 60, 2),
        "memory_note": "smoke = one batch of 32 long inputs; production batches hold up to 48 inputs, so peak memory "
                       "is also checked after every chunk of the full run (stop if > 10.5 GB)",
        "rendered_example": texts[0],
        "torch": torch.__version__, "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0),
    }
    gate = {"all_outputs": len(recs) == C.N_SMOKE and all(r["raw_output"] is not None for r in recs),
            "repeat_identical": repeat_identical,
            "pilot_inputs_reproduced": pilot_mismatch == 0,
            "new_inputs_well_formed": rep["input_checks"]["user_message_identical_across_conditions"]
            and umsg_hash_ok and sys_ok and hash_ok,
            "peak_memory_under_10.5_GB": peak <= C.MEM_LIMIT_GB,
            "projected_under_45_min": projected < C.RUNTIME_LIMIT_MIN * 60}
    rep["gate"] = gate
    rep["gate_passed"] = all(gate.values())
    C.WORK.mkdir(exist_ok=True)
    RI.atomic_write(SMOKE_PRED, "".join(json.dumps(r) + "\n" for r in recs))
    RI.atomic_write(SMOKE_JSON, json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k != "rendered_example"}, indent=2))
    eng.close()
    sys.exit(0 if rep["gate_passed"] else 1)


def full():
    import torch
    rep = json.loads(SMOKE_JSON.read_text()) if SMOKE_JSON.exists() else None
    if not rep or not rep.get("gate_passed"):
        raise SystemExit("smoke test missing or failed; refusing to run")
    D, N, jobs = new_jobs()
    chunks = [jobs[i:i + C.CHUNK_SIZE] for i in range(0, len(jobs), C.CHUNK_SIZE)]
    assert len(chunks) == C.N_CHUNKS == 80
    C.PRED.mkdir(exist_ok=True)
    eng, t_all, done_now, timings, stopped = None, time.time(), 0, [], None
    for k, ch in enumerate(chunks):
        path = C.PRED / f"chunk_{k:02d}.jsonl"
        if path.exists():
            ids = [json.loads(line)["job_id"] for line in path.read_text().splitlines()]
            if ids == [j["job_id"] for j in ch]:
                continue
            raise SystemExit(f"{path} exists but does not match the expected jobs; inspect it manually")
        if eng is None:
            eng, _ = RI.make_engine()
            torch.cuda.reset_peak_memory_stats()
        recs, dt = RI.run_jobs(eng, ch)
        RI.atomic_write(path, "".join(json.dumps(r) + "\n" for r in recs))
        peak = torch.cuda.max_memory_reserved() / 1e9
        done_now += len(ch)
        timings.append({"chunk": k, "jobs": len(ch), "seconds": round(dt, 2), "peak_reserved_gb_so_far": round(peak, 2),
                        "max_prompt_tokens": max(r["n_prompt_tokens"] for r in recs)})
        print(f"chunk {k:02d}: {len(ch)} jobs in {dt:.1f}s, peak {peak:.2f} GB", flush=True)
        if peak > C.MEM_LIMIT_GB:
            stopped = f"peak reserved GPU memory {peak:.2f} GB > {C.MEM_LIMIT_GB} GB after chunk {k}"
            break
        if len(timings) >= 5:                                  # running projection from measured chunk rate
            remaining = sum(1 for kk in range(k + 1, len(chunks)) if not (C.PRED / f"chunk_{kk:02d}.jsonl").exists())
            proj = (time.time() - t_all) / done_now * remaining * C.CHUNK_SIZE
            if proj > C.RUNTIME_LIMIT_MIN * 60:
                stopped = f"projected remaining {proj/60:.1f} min > {C.RUNTIME_LIMIT_MIN} min after chunk {k}"
                break
    summary = {"chunks": len(chunks), "jobs_run_this_invocation": done_now,
               "wall_seconds": round(time.time() - t_all, 1), "chunk_timings": timings, "stopped": stopped}
    if eng is not None:
        summary["peak_gpu_memory_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
        eng.close()
    prev = json.loads(RUN_SUMMARY.read_text())["invocations"] if RUN_SUMMARY.exists() else []
    RI.atomic_write(RUN_SUMMARY, json.dumps({"invocations": prev + [summary]}, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "chunk_timings"}, indent=2))
    sys.exit(1 if stopped else 0)


if __name__ == "__main__":
    {"smoke": smoke, "full": full}[sys.argv[1]]()
