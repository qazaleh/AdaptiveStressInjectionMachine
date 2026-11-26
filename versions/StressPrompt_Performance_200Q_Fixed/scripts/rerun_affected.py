"""Steps 2-3: re-run ALL 271 conditions for every question with >= 1 invalid response, max_new_tokens = 64, batch 8.

  python rerun_affected.py smoke   # 32 inputs: the 32 longest originally-invalid jobs; memory, repeat, prefix checks
  python rerun_affected.py full    # all 271 x |affected| jobs, one atomic file per question; prefix check on all

V1 .venv, read-only, offline (PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1). Input texts come from the pilot's own
jobs_for (pilot conditions x 200Q question file) and must reproduce the stored rendered_sha256 of the original
records. Model, template, greedy GenerationConfig and parser are the pilot's; only max_new_tokens (8 -> 64) and the
generation batch size (48 -> 8) differ, as specified.

Prefix rule (checked on decoded text, the only form the original records keep): if the original response ended with
EOS inside 8 tokens, the new response must be identical and also finished; otherwise the new response must start with
the original 8-token text and contain >= 8 tokens. Any violation -> report and exit 1 (nothing merged).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import fconfig as F  # noqa: E402
import run_inference as RI  # noqa: E402  (pilot inference code, read-only)
from parse_answer import parse  # noqa: E402

QC, PC = F.QC, F.PC


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def build_jobs():
    info = json.loads(F.AFFECTED_JSON.read_text())
    aff = info["affected_questions_manifest_order"]
    D = pd.read_csv(QC.PILOT_CONDITIONS, keep_default_na=False)
    N = pd.read_csv(QC.NEW_QUESTIONS_CSV, keep_default_na=False)
    if not set(aff) <= set(N.qid):
        raise SystemExit("an affected question is not among the 160 new questions")
    Q = N.set_index("qid").loc[aff].reset_index()
    jobs = RI.jobs_for(D, Q)
    assert len(jobs) == F.N_CONDITIONS * len(aff)
    orig = pd.read_csv(F.ORIG_COMBINED, keep_default_na=False).set_index("job_id")
    return aff, jobs, orig


def make_engine():
    eng, load_s = RI.make_engine()                       # pilot spec (FP16, frozen weights, revision check)
    eng.spec.gen_max_batch = F.BATCH_SIZE
    return eng, load_s


def run(eng, jobs):
    texts = [eng.render(j["messages"]) for j in jobs]
    t0 = time.time()
    res = eng.gen(texts, F.MAX_NEW_TOKENS)
    dt = time.time() - t0
    recs = []
    for j, t, r in zip(jobs, texts, res):
        letter, status = parse(r["text"])
        recs.append({"job_id": j["job_id"], "condition_id": j["condition_id"], "qid": j["qid"],
                     "rendered_sha256": sha(t), "raw_output": r["text"], "n_gen_tokens": r["n_gen_tokens"],
                     "finished": r["finished"], "n_prompt_tokens": r["n_prompt_tokens"], "pred_letter": letter,
                     "parse_status": status, "gold_letter": j["gold_letter"],
                     "correct": int(letter == j["gold_letter"]), "max_new_tokens": F.MAX_NEW_TOKENS,
                     "gen_batch_size": F.BATCH_SIZE})
    return recs, dt


def prefix_check(recs, orig):
    rows = []
    for r in recs:
        o = orig.loc[r["job_id"]]
        o_fin = bool(o.finished) if not isinstance(o.finished, str) else o.finished == "True"
        if o_fin:
            ok = r["raw_output"] == o.raw_output and r["finished"] and r["n_gen_tokens"] == int(o.n_gen_tokens)
            rule = "original finished: identical text and length"
        else:
            ok = r["raw_output"].startswith(o.raw_output) and r["n_gen_tokens"] >= int(o.n_gen_tokens)
            rule = "original truncated: new text starts with original 8-token text"
        rows.append({"job_id": r["job_id"], "qid": r["qid"], "rule": rule, "prefix_ok": bool(ok),
                     "rendered_sha256_ok": r["rendered_sha256"] == o.rendered_sha256,
                     "orig_raw_output": o.raw_output, "orig_parse_status": o.parse_status,
                     "orig_pred_letter": o.pred_letter, "new_parse_status": r["parse_status"],
                     "new_pred_letter": r["pred_letter"] or "", "new_n_gen_tokens": r["n_gen_tokens"],
                     "new_finished": r["finished"]})
    return pd.DataFrame(rows)


def smoke():
    import torch
    aff, jobs, orig = build_jobs()
    bad = pd.read_csv(F.AUDIT_CSV, keep_default_na=False)
    eng, load_s = make_engine()
    ntok = {j["job_id"]: eng.n_tokens(eng.render(j["messages"])) for j in jobs if j["job_id"] in set(bad.job_id)}
    pick = sorted(ntok, key=lambda k: (-ntok[k], k))[:F.N_SMOKE]
    sel = [j for j in jobs if j["job_id"] in set(pick)]
    torch.cuda.reset_peak_memory_stats()
    recs, dt = run(eng, sel)
    peak = torch.cuda.max_memory_reserved() / 1e9
    recs2, _ = run(eng, sel)
    repeat = all(a["raw_output"] == b["raw_output"] for a, b in zip(recs, recs2))
    pc = prefix_check(recs, orig)
    rep = {"n_jobs": len(sel), "selection": "32 longest originally-invalid jobs (prompt tokens), ties by job_id",
           "questions": pd.Series([r["qid"] for r in recs]).value_counts().to_dict(),
           "model_load_s": round(load_s, 1), "gen_seconds": round(dt, 2),
           "peak_gpu_memory_reserved_gb": round(peak, 2), "repeat_identical": repeat,
           "prefix_ok": int(pc.prefix_ok.sum()), "rendered_sha256_ok": int(pc.rendered_sha256_ok.sum()),
           "new_parse_status_counts": pc.new_parse_status.value_counts().to_dict(),
           "new_n_gen_tokens_counts": {int(k): int(v) for k, v in pc.new_n_gen_tokens.value_counts().sort_index().items()},
           "new_finished_counts": pc.new_finished.value_counts().to_dict(),
           "examples": [r["raw_output"] for r in recs[:3]],
           "max_new_tokens": F.MAX_NEW_TOKENS, "gen_batch_size": eng.spec.gen_max_batch,
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    rep["gate"] = {"all_outputs": len(recs) == F.N_SMOKE and all(r["raw_output"] is not None for r in recs),
                   "peak_memory_under_10.5_GB": peak <= F.MEM_LIMIT_GB, "repeat_identical": repeat,
                   "inputs_identical_to_original": bool(pc.rendered_sha256_ok.all()),
                   "prefixes_consistent": bool(pc.prefix_ok.all())}
    rep["gate_passed"] = all(rep["gate"].values())
    RI.atomic_write(F.SMOKE_PRED, "".join(json.dumps(r) + "\n" for r in recs))
    RI.atomic_write(F.SMOKE_JSON, json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    eng.close()
    sys.exit(0 if rep["gate_passed"] else 1)


def full():
    import torch
    rep = json.loads(F.SMOKE_JSON.read_text()) if F.SMOKE_JSON.exists() else None
    if not rep or not rep.get("gate_passed"):
        raise SystemExit("smoke test missing or failed; refusing to run")
    aff, jobs, orig = build_jobs()
    F.RERUN.mkdir(exist_ok=True)
    eng, t_all, out, timings, stopped = None, time.time(), [], [], None
    for q in aff:
        qjobs = [j for j in jobs if j["qid"] == q]
        path = F.RERUN / f"{q.replace(':', '_')}.jsonl"
        if path.exists():
            recs = [json.loads(line) for line in path.read_text().splitlines()]
            if [r["job_id"] for r in recs] != [j["job_id"] for j in qjobs]:
                raise SystemExit(f"{path} does not match the expected jobs")
            out += recs
            continue
        if eng is None:
            eng, _ = make_engine()
            torch.cuda.reset_peak_memory_stats()
        recs, dt = run(eng, qjobs)
        peak = torch.cuda.max_memory_reserved() / 1e9
        RI.atomic_write(path, "".join(json.dumps(r) + "\n" for r in recs))
        out += recs
        timings.append({"qid": q, "jobs": len(qjobs), "seconds": round(dt, 2), "peak_reserved_gb_so_far": round(peak, 2)})
        print(f"{q}: {len(qjobs)} jobs in {dt:.1f}s, peak {peak:.2f} GB", flush=True)
        if peak > F.MEM_LIMIT_GB:
            stopped = f"peak reserved GPU memory {peak:.2f} GB > {F.MEM_LIMIT_GB} GB after {q}"
            break
    pc = prefix_check(out, orig)
    pc.to_csv(F.PREFIX_REPORT, index=False)
    summary = {"jobs": len(out), "expected_jobs": len(jobs), "wall_seconds": round(time.time() - t_all, 1),
               "timings": timings, "stopped": stopped, "prefix_ok": int(pc.prefix_ok.sum()),
               "prefix_violations": int((~pc.prefix_ok).sum()), "rendered_sha256_ok": int(pc.rendered_sha256_ok.sum())}
    if eng is not None:
        summary["peak_gpu_memory_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
        eng.close()
    RI.atomic_write(F.RERUN_SUMMARY, json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    sys.exit(0 if (stopped is None and summary["prefix_violations"] == 0 and len(out) == len(jobs)
                   and summary["rendered_sha256_ok"] == len(jobs)) else 1)


if __name__ == "__main__":
    {"smoke": smoke, "full": full}[sys.argv[1]]()
