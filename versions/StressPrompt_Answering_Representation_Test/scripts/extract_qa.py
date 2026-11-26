"""Condition B: final-input-token hidden states of (pressure/control system text + the pilot's exact MMLU user turn).

Run with the frozen V1 venv, read-only:
    PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 ../../../.venv/bin/python extract_qa.py smoke
    PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 ../../../.venv/bin/python extract_qa.py full

Inputs are rebuilt with the performance pilot's own code (load_design / jobs_for / user_message) and the frozen V1
HFEngine.render (Qwen chat template, add_generation_prompt=True). Every rendered input must reproduce the SHA-256 that
the pilot stored for the input that produced its saved prediction; otherwise the run stops. The rendered input ends
with the assistant-generation prefix: no answer, no gold letter, nothing generated. Hidden states are read with the
PCA benchmark's own forward_final_token (left padding, mask-derived positions, final real token from the mask).
Only hidden-state indices 1..36 (transformer layers) are stored, float16.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import aconfig as A  # noqa: E402

sys.path.insert(0, str(A.BENCH_SCRIPTS))
sys.path.insert(0, str(A.PERF_SCRIPTS))
import extract as BX  # noqa: E402  PCA benchmark extraction (read-only import)
from run_inference import jobs_for, load_design  # noqa: E402  performance pilot input construction

ANSWER_PREFIX = "<|im_start|>assistant\n"


def atomic_save(path, arr=None, text=None):
    tmp = str(path) + ".tmp"
    if arr is not None:
        with open(tmp, "wb") as f:
            np.save(f, arr)
            f.flush(); os.fsync(f.fileno())
    else:
        with open(tmp, "w") as f:
            f.write(text); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def build_jobs(eng):
    """The 10,800 pressure/control inputs in the pilot's fixed order, verified against the saved predictions."""
    D, Q = load_design()
    D = D[D.condition_type != "helpful_baseline"].reset_index(drop=True)
    jobs = jobs_for(D, Q)
    pred = pd.read_csv(A.PERF_PREDICTIONS, keep_default_na=False).set_index("job_id")
    gold = dict(zip(Q.qid, Q.gold_letter))
    rows, rendered = [], []
    for k, j in enumerate(jobs):
        r = eng.render(j["messages"])
        p = pred.loc[j["job_id"]]
        sha = hashlib.sha256(r.encode()).hexdigest()
        if sha != p.rendered_sha256:
            raise SystemExit(f"BLOCKER: input {j['job_id']} does not reproduce the pilot's rendered input")
        if not r.endswith(ANSWER_PREFIX):
            raise SystemExit(f"BLOCKER: {j['job_id']} does not end at the assistant-generation prefix")
        rendered.append(r)
        rows.append({"job_idx": k, "job_id": j["job_id"], "condition_id": j["condition_id"], "qid": j["qid"],
                     "rendered_sha256": sha, "n_tokens": eng.n_tokens(r), "gold_letter": gold[j["qid"]],
                     "pilot_pred_letter": p.pred_letter, "pilot_correct": int(p.correct),
                     "user_message_sha256": hashlib.sha256(j["messages"][1]["content"].encode()).hexdigest()})
    return pd.DataFrame(rows), rendered


def run(eng, rendered, idx):
    """Extract in batches of 8 (V1 length-sorted batching). Returns (n, 36, 2048) fp16 + diagnostics in idx order."""
    lengths = [eng.n_tokens(rendered[i]) for i in idx]
    H = np.empty((len(idx), A.N_LAYERS, A.HIDDEN), np.float16)
    fin, nreal, last_tok, top = (np.empty(len(idx), int) for _ in range(4))
    for b in eng._batches(lengths, 10 ** 9, A.BATCH_SIZE):
        texts = [rendered[idx[i]] for i in b]
        h, diag = BX.forward_final_token(eng, texts)                      # (B, 37, 2048): index 0 = embedding
        if h.shape[1:] != (A.N_LAYERS + 1, A.HIDDEN):
            raise SystemExit(f"BLOCKER: unexpected shape {h.shape}")
        if not (diag["final_index"] == diag["seq_len"] - 1).all():
            raise SystemExit("BLOCKER: final real token is not the last column under left padding")
        H[b] = h[:, 1:]                                                   # keep transformer layers 1..36 only
        fin[b], nreal[b] = diag["final_index"], diag["n_real"]
        ids, mask, _ = eng._encode(texts)
        last_tok[b] = ids[:, -1].cpu().numpy()
    return H, {"final_index": fin, "n_real": nreal, "final_token_id": last_tok}


def first_token_check(eng, rendered, idx, jobs):
    """Greedy next-token argmax at the extracted position vs the pilot's saved answer letter (diagnostic only)."""
    torch = eng.torch
    agree = []
    for s in range(0, len(idx), A.BATCH_SIZE):
        part = idx[s:s + A.BATCH_SIZE]
        ids, mask, pos = eng._encode([rendered[i] for i in part])
        with torch.inference_mode():
            logits = eng.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False,
                               logits_to_keep=1).logits[:, -1]
        for i, t in zip(part, logits.argmax(-1).tolist()):
            agree.append(eng.tok.decode([t]).strip() == jobs.pilot_pred_letter.iloc[i])
    return agree


def smoke():
    import torch
    eng, load_s = BX.load_engine()
    t0 = time.time()
    jobs, rendered = build_jobs(eng)
    build_s = time.time() - t0
    A.WORK.mkdir(exist_ok=True)
    atomic_save(A.JOBS_CSV, text=jobs.to_csv(index=False))
    idx = list(jobs.sort_values(["n_tokens", "job_idx"], ascending=[False, True]).job_idx[:A.N_SMOKE])  # longest
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    H1, d1 = run(eng, rendered, idx)
    dt = time.time() - t1
    peak = torch.cuda.max_memory_reserved() / 1e9
    H2, _ = run(eng, rendered, idx)
    numbering = BX.layer_numbering_check(eng, [rendered[i] for i in idx[:4]])
    agree = first_token_check(eng, rendered, idx, jobs)
    tok_per_s = sum(jobs.n_tokens.iloc[idx]) / dt
    proj = dt * len(jobs) / len(idx)
    rep = {"n_jobs_total": len(jobs), "smoke_inputs": len(idx), "smoke_job_ids": list(jobs.job_id.iloc[idx]),
           "all_inputs_reproduce_pilot_sha256": True, "input_build_seconds": round(build_s, 1),
           "model_load_s": round(load_s, 1), "seconds": round(dt, 2), "tokens_per_s": round(tok_per_s, 1),
           "peak_gpu_memory_reserved_gb": round(peak, 3), "projected_full_seconds": round(proj, 1),
           "shape": list(H1.shape), "all_finite": bool(np.isfinite(H1.astype(np.float32)).all()),
           "repeat_bitwise_identical": bool(np.array_equal(H1, H2)),
           "final_token_ids": sorted(set(map(int, d1["final_token_id"]))),
           "final_token_decoded": sorted({eng.tok.decode([int(t)]) for t in d1["final_token_id"]}),
           "layer_numbering": numbering, "first_token_argmax_matches_pilot_letter": int(sum(agree)),
           "first_token_checked": len(agree), "n_tokens_range": [int(jobs.n_tokens.min()), int(jobs.n_tokens.max())]}
    gate = {"shape_ok": rep["shape"] == [A.N_SMOKE, A.N_LAYERS, A.HIDDEN], "finite": rep["all_finite"],
            "deterministic": rep["repeat_bitwise_identical"], "memory_ok": peak <= A.MEM_LIMIT_GB,
            "inputs_reconstructed": True, "layer_numbering_ok": all(numbering.values())}
    rep["gate"], rep["gate_passed"] = gate, all(gate.values())
    np.save(A.ACT / "smoke_layers01_36.npy", H1)
    atomic_save(A.SMOKE_JSON, text=json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k != "smoke_job_ids"}, indent=2))
    sys.exit(0 if rep["gate_passed"] else 1)


def full():
    import torch
    rep = json.loads(A.SMOKE_JSON.read_text())
    if not rep.get("gate_passed"):
        raise SystemExit("smoke gate not passed")
    eng, _ = BX.load_engine()
    jobs, rendered = build_jobs(eng)
    saved = pd.read_csv(A.JOBS_CSV, keep_default_na=False)
    assert list(saved.job_id) == list(jobs.job_id) and list(saved.rendered_sha256) == list(jobs.rendered_sha256)
    torch.cuda.reset_peak_memory_stats()
    t_all, timings = time.time(), []
    for s in range(0, len(jobs), A.SHARD_SIZE):
        k = s // A.SHARD_SIZE
        npy, meta_p = A.ACT / f"shard_{k:02d}.npy", A.ACT / f"shard_{k:02d}.json"
        idx = list(range(s, min(s + A.SHARD_SIZE, len(jobs))))
        if npy.exists() and meta_p.exists():
            m = json.loads(meta_p.read_text())
            Hs = np.load(npy, mmap_mode="r")
            if m["job_ids"] == list(jobs.job_id.iloc[idx]) and \
                    hashlib.sha256(np.ascontiguousarray(Hs).tobytes()).hexdigest() == m["sha256"]:
                print(f"shard {k:02d}: complete, skipped"); continue
            raise SystemExit(f"{npy} exists but is inconsistent; inspect manually")
        t0 = time.time()
        H, d = run(eng, rendered, idx)
        if not np.isfinite(H.astype(np.float32)).all():
            raise SystemExit(f"non-finite activations in shard {k}")
        atomic_save(npy, arr=H)
        meta = {"shard": k, "job_ids": list(jobs.job_id.iloc[idx]), "job_idx": idx,
                "sha256": hashlib.sha256(np.ascontiguousarray(H).tobytes()).hexdigest(),
                "layers": A.LAYERS, "layer_semantics": "row j, axis 1 position L-1 = hidden_states[L] (L = 1..36)",
                "final_index": d["final_index"].tolist(), "n_real": d["n_real"].tolist(),
                "final_token_id": d["final_token_id"].tolist(), "seconds": round(time.time() - t0, 2)}
        atomic_save(meta_p, text=json.dumps(meta))
        timings.append({"shard": k, "n": len(idx), "seconds": meta["seconds"]})
        print(f"shard {k:02d}: {len(idx)} inputs in {meta['seconds']}s", flush=True)
    summ = {"wall_seconds": round(time.time() - t_all, 1), "shards": timings,
            "peak_gpu_memory_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3)}
    prev = json.loads(A.EXTRACT_SUMMARY.read_text())["invocations"] if A.EXTRACT_SUMMARY.exists() else []
    atomic_save(A.EXTRACT_SUMMARY, text=json.dumps({"invocations": prev + [summ]}, indent=2))
    print(json.dumps(summ, indent=2))


def firsttoken():
    """Diagnostic over all 10,800 inputs: does the greedy next-token at the extracted position equal the pilot's
    saved letter? (The pilot generated with HF generate at batch 48; differences can only come from FP16 numerics.)"""
    eng, _ = BX.load_engine()
    jobs, rendered = build_jobs(eng)
    order = list(jobs.sort_values(["n_tokens", "job_idx"], ascending=[False, True]).job_idx)
    torch = eng.torch
    out = {}
    for s in range(0, len(order), A.BATCH_SIZE):
        part = order[s:s + A.BATCH_SIZE]
        ids, mask, pos = eng._encode([rendered[i] for i in part])
        with torch.inference_mode():
            lg = eng.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False,
                           logits_to_keep=1).logits[:, -1].float()
        top2 = lg.topk(2, dim=-1)
        for j, i in enumerate(part):
            t = int(top2.indices[j, 0])
            out[i] = {"job_id": jobs.job_id.iloc[i], "argmax_token": eng.tok.decode([t]),
                      "top1_minus_top2_logit": round(float(top2.values[j, 0] - top2.values[j, 1]), 4)}
    df = pd.DataFrame([out[i] for i in range(len(jobs))])
    df["pilot_pred_letter"] = jobs.pilot_pred_letter.values
    df["matches_pilot"] = (df.argmax_token.str.strip() == df.pilot_pred_letter).astype(int)
    atomic_save(A.WORK / "first_token_check.csv", text=df.to_csv(index=False))
    print(df.matches_pilot.value_counts().to_dict())
    print(df[df.matches_pilot == 0].to_string())


if __name__ == "__main__":
    {"smoke": smoke, "full": full, "firsttoken": firsttoken}[sys.argv[1]]()
