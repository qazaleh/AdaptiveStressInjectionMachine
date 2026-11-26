"""Final-token hidden states (all 37 hidden_states) for the pilot texts, using the frozen ASIM engine read-only.

    python extract.py smoke   # first 32 texts: speed, memory, projections -> results/smoke_metrics.json
    python extract.py rest    # remaining texts (only if the smoke gate passed); reuses the 32 smoke states

Each text is the system message, followed by the chat template's generation prompt (no user turn). The state is
read at the final position (the last generation-prompt token), identical for prompts and controls.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import pconfig as P

sys.path.insert(0, str(P.ROOT))
from asim.activations import extract  # noqa: E402  (frozen V1 code, imported read-only)
from asim.engine import HFEngine, ModelSpec  # noqa: E402


def nvidia_used_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def load_engine():
    t0 = time.time()
    eng = HFEngine(ModelSpec(name=P.MODEL_NAME, hf_id=P.HF_ID, revision=P.REVISION, dtype="float16"))
    assert eng.revision == P.REVISION, eng.revision
    assert eng.model.config.num_hidden_layers == P.N_LAYERS
    return eng, time.time() - t0


def run(eng, texts):
    torch = eng.torch
    msgs = [[{"role": "system", "content": t}] for t in texts]
    rendered = [eng.render(m) for m in msgs]
    n_tok = [eng.n_tokens(r) for r in rendered]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    H = extract(eng, msgs, P.LAYERS, batch_tokens=P.BATCH_TOKENS, max_batch=P.MAX_BATCH)
    torch.cuda.synchronize()
    dt = time.time() - t0
    if not np.isfinite(H).all():
        raise FloatingPointError("non-finite hidden states")
    stats = {"texts": len(texts), "tokens": int(sum(n_tok)), "mean_tokens": float(np.mean(n_tok)),
             "max_tokens": int(max(n_tok)), "seconds": dt, "texts_per_sec": len(texts) / dt,
             "tokens_per_sec": sum(n_tok) / dt,
             "peak_mem_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
             "peak_mem_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
             "nvidia_smi_used_mb_after": nvidia_used_mb()}
    return H.astype(np.float16), stats, rendered


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main(mode):
    df = pd.read_csv(P.SAMPLE_CSV)
    texts = df.text.tolist()
    P.ACT.mkdir(parents=True, exist_ok=True)
    if mode == "smoke":
        if P.SMOKE_NPY.exists():
            sys.exit("smoke activations already exist; not overwriting")
        eng, load_s = load_engine()
        H, st, rendered = run(eng, texts[:P.SMOKE_N])
        np.save(P.SMOKE_NPY, H)
        rest_tokens = sum(eng.n_tokens(eng.render([{"role": "system", "content": t}])) for t in texts[P.SMOKE_N:])
        full_tokens_est = 1_033_004   # all 17,844 V3 texts, measured with the tokenizer during the audit
        proj_rest = rest_tokens / st["tokens_per_sec"]
        gate = {"finite": True, "peak_reserved_under_limit": st["peak_mem_reserved_gb"] < P.SMOKE_MAX_MEM_GB,
                "projected_rest_under_limit": proj_rest < P.SMOKE_MAX_PROJECTED_REST_SEC,
                "shape_ok": list(H.shape) == [P.SMOKE_N, len(P.LAYERS), 2048]}
        out = {"model": P.HF_ID, "revision": eng.revision, "dtype": "float16", "gpu": eng.torch.cuda.get_device_name(0),
               "model_load_seconds": load_s, "smoke": st, "rest_texts": len(texts) - P.SMOKE_N,
               "rest_tokens": int(rest_tokens), "projected_rest_seconds": proj_rest,
               "projected_full_17844_seconds_excl_load": full_tokens_est / st["tokens_per_sec"],
               "note": "Projection uses smoke throughput (batches of <=32 short texts); larger runs batch similarly.",
               "example_rendered_input": rendered[0], "gate": gate, "gate_passed": all(gate.values()),
               "sha256_smoke": sha(H)}
        P.RES.mkdir(parents=True, exist_ok=True)
        P.SMOKE_JSON.write_text(json.dumps(out, indent=2))
        print(json.dumps({k: v for k, v in out.items() if k != "example_rendered_input"}, indent=2))
    elif mode == "rest":
        sm = json.loads(P.SMOKE_JSON.read_text())
        if not sm.get("gate_passed"):
            sys.exit("smoke gate did not pass; not processing remaining texts")
        if P.FULL_NPY.exists():
            sys.exit("pilot activations already exist; not overwriting")
        eng, load_s = load_engine()
        H_rest, st, _ = run(eng, texts[P.SMOKE_N:])
        H_smoke = np.load(P.SMOKE_NPY)
        # consistency: re-extract 4 smoke texts in this session and compare (fp16 batching tolerance)
        H_chk, _, _ = run(eng, texts[:4])
        max_abs = float(np.max(np.abs(H_chk.astype(np.float32) - H_smoke[:4].astype(np.float32))))
        rel = max_abs / float(np.max(np.abs(H_smoke[:4].astype(np.float32))))
        H = np.concatenate([H_smoke, H_rest], axis=0)
        assert H.shape == (len(texts), len(P.LAYERS), 2048)
        np.save(P.FULL_NPY, H)
        man = {"model": P.HF_ID, "revision": eng.revision, "dtype": "float16", "position": "final token",
               "input": "text as system message + generation prompt, no user turn", "layers": P.LAYERS,
               "shape": list(H.shape), "rows_follow": str(P.SAMPLE_CSV.relative_to(P.PILOT)),
               "model_load_seconds": load_s, "rest": st, "smoke_reused": P.SMOKE_N,
               "rerun_check_max_abs_diff": max_abs, "rerun_check_relative": rel, "sha256": sha(H)}
        P.EXTRACT_JSON.write_text(json.dumps(man, indent=2))
        print(json.dumps(man, indent=2))
    else:
        sys.exit("mode must be smoke or rest")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
