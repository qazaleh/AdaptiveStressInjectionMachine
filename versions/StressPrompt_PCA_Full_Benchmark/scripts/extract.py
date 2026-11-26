"""Final-token hidden states for the 13,863 eligible texts (frozen Qwen2.5-3B-Instruct, FP16).

Run with the frozen V1 venv, read-only:
    PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 ../../../.venv/bin/python extract.py smoke
    PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 ../../../.venv/bin/python extract.py full

Input construction is identical to the MMD/PCA pilot: the text is the only (system) message, rendered with the
tokenizer's own chat template plus the generation prompt (no user turn, no response), tokenised with
add_special_tokens=False, left-padded with explicit attention mask and mask-derived position_ids (frozen
asim.engine.HFEngine._encode). The state is read at the final real (non-padding) token, located from the
attention mask. All 37 hidden_states are stored (index 0 = embedding output; 1..35 = outputs of blocks 1..35;
36 = output of block 36 after the model's final RMSNorm, as returned by transformers 4.57).

Pilot activations are reused for the 600 overlapping texts after verification; everything else is extracted in
fixed batches of 32 and written in atomic shards (resumable).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import bconfig as C

sys.path.insert(0, str(C.ROOT))
from asim.engine import HFEngine, ModelSpec  # noqa: E402  (frozen V1 code, imported read-only)


# ---------------------------------------------------------------------------------------------- utils
def sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_save_npy(path: Path, arr):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj):
    tmp = path.with_suffix(".jtmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def nvidia_used_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------- pilot reuse
def verify_pilot(items: pd.DataFrame):
    """Return (dict text_id -> pilot row index for verified rows, report)."""
    man = json.loads(C.PILOT_MANIFEST.read_text())
    H = np.load(C.PILOT_NPY, mmap_mode="r")
    samp = pd.read_csv(C.PILOT_SAMPLE, keep_default_na=False)
    checks = {
        "model_id": man["model"] == C.HF_ID,
        "revision": man["revision"] == C.REVISION,
        "dtype": man["dtype"] == C.DTYPE and H.dtype == np.float16,
        "position": man["position"] == "final token",
        "input_construction": man["input"] == "text as system message + generation prompt, no user turn",
        "layer_numbering": man["layers"] == C.HIDDEN_STATE_INDICES,
        "shape": list(H.shape) == man["shape"] == [len(samp), len(C.HIDDEN_STATE_INDICES), C.HIDDEN],
        "sha256_matches_pilot_manifest": sha_arr(np.asarray(H)) == man["sha256"],
    }
    by_id = items.set_index("text_id")
    ok, row_status = {}, []
    for i, r in samp.iterrows():
        st = {"text_id": r.text_id, "pilot_row": i}
        if r.text_id not in by_id.index:
            st["status"] = "not_eligible"
        else:
            it = by_id.loc[r.text_id]
            conds = {"text": it.text == r.text, "record_type": it.record_type == r.kind,
                     "prompt_id": it.prompt_id == r.prompt_id, "scenario_id": it.scenario_id == r.scenario_id,
                     "split": it.split == r.split,
                     "finite": bool(np.isfinite(np.asarray(H[i], dtype=np.float32)).all())}
            st["status"] = "verified" if all(conds.values()) and all(checks.values()) else \
                "rejected:" + ",".join(k for k, v in {**checks, **conds}.items() if not v)
            if st["status"] == "verified":
                ok[r.text_id] = i
        row_status.append(st)
    return ok, {"file_checks": checks, "rows": row_status,
                "n_verified": len(ok), "n_rejected": sum(s["status"].startswith("rejected") for s in row_status)}


# ---------------------------------------------------------------------------------------------- engine
def load_engine():
    t0 = time.time()
    eng = HFEngine(ModelSpec(name=C.MODEL_NAME, hf_id=C.HF_ID, revision=C.REVISION, dtype=C.DTYPE))
    assert eng.revision == C.REVISION, eng.revision
    cfg = eng.model.config
    assert cfg.num_hidden_layers == C.N_LAYERS and cfg.hidden_size == C.HIDDEN
    assert not eng.model.training
    eng.torch.set_grad_enabled(False)
    return eng, time.time() - t0


def environment(eng):
    import platform

    import torch
    import transformers
    from huggingface_hub import snapshot_download
    snap = Path(snapshot_download(C.HF_ID, revision=C.REVISION, local_files_only=True))
    tok_files = {f: sha_file(snap / f) for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json",
                                                 "merges.txt", "config.json") if (snap / f).exists()}
    template_probe = eng.render([{"role": "system", "content": "<<SYSTEM_TEXT>>"}])
    return {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0), "model": C.HF_ID, "revision": eng.revision,
            "dtype": C.DTYPE, "attn_implementation": "sdpa", "padding_side": eng.tok.padding_side,
            "snapshot_file_sha256": tok_files,
            "chat_template_sha256": hashlib.sha256(eng.tok.chat_template.encode()).hexdigest(),
            "rendered_template": template_probe}


def forward_final_token(eng, rendered):
    """One batch -> (B, 37, 2048) float16 states at the final real token, plus indexing diagnostics."""
    torch = eng.torch
    ids, mask, pos = eng._encode(rendered)
    with torch.inference_mode():
        out = eng.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False,
                        output_hidden_states=True, logits_to_keep=1)
    hs = out.hidden_states
    if len(hs) != C.N_LAYERS + 1:
        raise RuntimeError(f"expected {C.N_LAYERS + 1} hidden states, got {len(hs)}")
    T = mask.shape[1]
    last = (mask.long() * torch.arange(T, device=mask.device)).argmax(-1)          # final real token per row
    rows = torch.arange(mask.shape[0], device=mask.device)
    H = torch.stack([h[rows, last] for h in hs], dim=1)                              # (B, 37, 2048), fp16
    if H.dtype != torch.float16:
        raise RuntimeError(f"unexpected dtype {H.dtype}")
    diag = {"final_index": last.cpu().numpy(), "seq_len": T, "n_real": mask.sum(1).cpu().numpy()}
    return H.cpu().numpy(), diag


def plan(items, reused):
    pend = items[~items.text_id.isin(reused)].sort_values("text_id").reset_index(drop=True)
    return pend


def batches_for(eng, pend):
    rendered = [eng.render([{"role": "system", "content": t}]) for t in pend.text]
    lengths = [eng.n_tokens(r) for r in rendered]
    bs = list(eng._batches(lengths, 10 ** 9, C.BATCH_SIZE))       # exactly 32 per batch, longest first
    return rendered, lengths, bs


def run_batch(eng, pend, rendered, lengths, b):
    H, d = forward_final_token(eng, [rendered[i] for i in b])
    n_tok = np.array([lengths[i] for i in b])
    if not np.array_equal(d["n_real"], n_tok):
        raise RuntimeError("token count mismatch (possible truncation)")
    if not np.all(d["final_index"] == d["seq_len"] - 1):
        raise RuntimeError("final real token is not the last column under left padding")
    if not np.isfinite(H.astype(np.float32)).all():
        bad = [pend.text_id[b[i]] for i in np.where(~np.isfinite(H.astype(np.float32)).all((1, 2)))[0]]
        raise FloatingPointError(f"non-finite states for {bad}")
    return H, n_tok, d


def shard_meta(pend, idx, n_tok, final_index, H, name, seconds):
    return {"name": name, "text_ids": [pend.text_id[i] for i in idx], "n_tokens": [int(x) for x in n_tok],
            "final_token_index": [int(x) for x in final_index], "shape": list(H.shape), "dtype": str(H.dtype),
            "sha256": sha_arr(H), "seconds": seconds}


def shard_ok(npy, meta_p, expected_ids):
    if not (npy.exists() and meta_p.exists()):
        return False
    m = json.loads(meta_p.read_text())
    if m["text_ids"] != expected_ids:
        return False
    H = np.load(npy)
    return list(H.shape) == m["shape"] and sha_arr(H) == m["sha256"]


def layer_numbering_check(eng, rendered):
    """Hooks on embedding, block 1, block 35, block 36 and compare with hidden_states indices 0, 1, 35, 36."""
    torch = eng.torch
    m = eng.model.model
    cap = {}

    def hook(name):
        def f(_mod, _inp, out):
            cap[name] = (out[0] if isinstance(out, tuple) else out).detach()
        return f
    hs_handles = [m.embed_tokens.register_forward_hook(hook("embed")),
                  m.layers[0].register_forward_hook(hook("block1")),
                  m.layers[34].register_forward_hook(hook("block35")),
                  m.layers[35].register_forward_hook(hook("block36"))]
    try:
        ids, mask, pos = eng._encode(rendered)
        with torch.inference_mode():
            hs = eng.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False,
                           output_hidden_states=True, logits_to_keep=1).hidden_states
            normed36 = m.norm(cap["block36"])
    finally:
        for h in hs_handles:
            h.remove()
    eq = lambda a, b: bool(torch.equal(a[:, -1], b[:, -1]))  # noqa: E731
    return {"index0_is_embedding_output": eq(hs[0], cap["embed"]),
            "index1_is_block1_output": eq(hs[1], cap["block1"]),
            "index35_is_block35_output": eq(hs[35], cap["block35"]),
            "index36_is_final_norm_of_block36_output": eq(hs[36], normed36),
            "index36_differs_from_raw_block36_output": not eq(hs[36], cap["block36"])}


def diff_stats(A, B):
    A, B = A.astype(np.float32), B.astype(np.float32)
    out = []
    for L in range(A.shape[1]):
        a, b = A[:, L], B[:, L]
        na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        cos = np.where((na > 0) & (nb > 0), (a * b).sum(1) / np.maximum(na * nb, 1e-30), 1.0)
        mx = float(np.max(np.abs(a - b)))
        out.append({"hidden_state_index": L, "max_abs_diff": mx,
                    "max_rel_diff": mx / max(float(np.max(np.abs(b))), 1e-30), "min_cosine": float(cos.min())})
    return out


def v1_engine_code_unchanged():
    want = {}
    for line in (C.ROOT / "versions" / "V1" / "project_core.sha256").read_text().splitlines():
        h, p = line.split(None, 1)
        want[p.strip()] = h
    return {p: sha_file(C.ROOT / p[2:]) == want.get(p) for p in ("./asim/engine.py", "./asim/activations.py")}


# ---------------------------------------------------------------------------------------------- modes
def smoke():
    if C.SMOKE_REPORT.exists():
        sys.exit("smoke report already exists; not overwriting")
    items = pd.read_csv(C.ITEMS_CSV, keep_default_na=False)
    reused, prep = verify_pilot(items)
    eng, load_s = load_engine()
    env = environment(eng)
    pend = plan(items, reused)
    rendered, lengths, bs = batches_for(eng, pend)
    torch = eng.torch
    b0 = bs[0]

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    H, n_tok, d = run_batch(eng, pend, rendered, lengths, b0)
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / 1e9
    peak_res = torch.cuda.max_memory_reserved() / 1e9

    # deterministic repeated extraction (same batch) — report numerical differences
    H2, _, _ = run_batch(eng, pend, rendered, lengths, b0)
    rep = diff_stats(H2, H)
    # existing-cache compatibility: re-extract 8 verified pilot rows and compare with the cached states
    pilot_ids = sorted(reused)[:8]
    Hp = np.load(C.PILOT_NPY, mmap_mode="r")
    pr_render = [eng.render([{"role": "system", "content": items.set_index("text_id").text[t]}]) for t in pilot_ids]
    Hn, _ = forward_final_token(eng, pr_render)
    comp = diff_stats(Hn, np.stack([Hp[reused[t]] for t in pilot_ids]))
    sm_pilot = json.loads((C.PILOT / "results" / "smoke_metrics.json").read_text())
    first_pilot = pd.read_csv(C.PILOT_SAMPLE, keep_default_na=False).text[0]
    template_same = eng.render([{"role": "system", "content": first_pilot}]) == sm_pilot["example_rendered_input"]
    numbering = layer_numbering_check(eng, [rendered[i] for i in b0[:4]])
    code_ok = v1_engine_code_unchanged()

    pend_tokens = int(sum(lengths))
    tps = float(n_tok.sum()) / dt
    gate = {
        "shape": list(H.shape) == [C.BATCH_SIZE, len(C.HIDDEN_STATE_INDICES), C.HIDDEN],
        "hidden_state_count_37": True,
        "layer_numbering": all(numbering.values()),
        "final_token_from_mask_is_last_real_token": bool(np.all(d["final_index"] == d["seq_len"] - 1)),
        "no_truncation": bool(np.array_equal(d["n_real"], n_tok)),
        "finite": bool(np.isfinite(H.astype(np.float32)).all()),
        "peak_reserved_below_10GB": peak_res < 10.0,
        "repeat_max_rel_diff_le_1e-2": max(r["max_rel_diff"] for r in rep) <= 1e-2,
        "pilot_cache_min_cosine_ge_0.999": min(r["min_cosine"] for r in comp[1:]) >= 0.999,
        "pilot_cache_max_rel_diff_le_2e-2": max(r["max_rel_diff"] for r in comp[1:]) <= 2e-2,
        "pilot_cache_file_checks": all(prep["file_checks"].values()),
        "pilot_rows_all_verified": prep["n_verified"] == 600 and prep["n_rejected"] == 0,
        "chat_template_identical_to_pilot": template_same,
        "v1_engine_and_extractor_code_unchanged": all(code_ok.values()),
    }
    atomic_save_npy(C.SMOKE_NPY, H)
    atomic_write_json(C.SMOKE_META, shard_meta(pend, b0, n_tok, d["final_index"], H, "smoke", dt))
    rep_out = {
        "model_load_seconds": load_s, "environment": env,
        "smoke": {"texts": len(b0), "tokens": int(n_tok.sum()), "max_tokens": int(n_tok.max()),
                  "seconds": dt, "tokens_per_sec": tps, "texts_per_sec": len(b0) / dt,
                  "peak_mem_allocated_gb": peak_alloc, "peak_mem_reserved_gb": peak_res,
                  "nvidia_smi_used_mb_after": nvidia_used_mb(),
                  "note": "batch 0 = the 32 longest pending texts (worst case for memory)"},
        "pending_texts_total": int(len(pend)), "pending_tokens_total": pend_tokens,
        "pending_after_smoke": int(len(pend) - len(b0)),
        "projected_remaining_seconds": (pend_tokens - int(n_tok.sum())) / tps,
        "reused_pilot_rows": prep["n_verified"], "pilot_file_checks": prep["file_checks"],
        "repeat_extraction_diff": rep, "pilot_cache_comparison": {"text_ids": pilot_ids, "per_index": comp},
        "layer_numbering": numbering, "v1_code_hashes_ok": code_ok,
        "gate": gate, "gate_passed": all(gate.values())}
    C.WORK.mkdir(exist_ok=True)
    atomic_write_json(C.SMOKE_REPORT, rep_out)
    atomic_write_json(C.WORK / "pilot_reuse_verification.json", prep)
    short = {k: v for k, v in rep_out.items() if k not in ("repeat_extraction_diff", "pilot_cache_comparison",
                                                          "environment")}
    short["repeat_max_rel_diff"] = max(r["max_rel_diff"] for r in rep)
    short["repeat_max_abs_diff"] = max(r["max_abs_diff"] for r in rep)
    short["pilot_cache_min_cosine_layers1_36"] = min(r["min_cosine"] for r in comp[1:])
    short["pilot_cache_max_rel_diff_layers1_36"] = max(r["max_rel_diff"] for r in comp[1:])
    print(json.dumps(short, indent=1, default=str))
    if not rep_out["gate_passed"]:
        sys.exit("SMOKE GATE FAILED")


def full():
    rep = json.loads(C.SMOKE_REPORT.read_text())
    if not rep.get("gate_passed"):
        sys.exit("smoke gate not passed - stopping")
    items = pd.read_csv(C.ITEMS_CSV, keep_default_na=False)
    reused, prep = verify_pilot(items)
    if prep["n_verified"] != rep["reused_pilot_rows"]:
        sys.exit("pilot verification changed since smoke test")
    eng, load_s = load_engine()
    pend = plan(items, reused)
    rendered, lengths, bs = batches_for(eng, pend)
    if json.loads(C.SMOKE_META.read_text())["text_ids"] != [pend.text_id[i] for i in bs[0]]:
        sys.exit("batch plan differs from smoke test")
    torch = eng.torch
    torch.cuda.reset_peak_memory_stats()
    rest = bs[1:]
    shards = [rest[i:i + C.SHARD_BATCHES] for i in range(0, len(rest), C.SHARD_BATCHES)]
    done_before, n_new, tok_new, t_all = 0, 0, 0, 0.0
    for si, sb in enumerate(shards):
        idx = [i for b in sb for i in b]
        npy, meta = C.ACT / f"shard_{si:04d}.npy", C.ACT / f"shard_{si:04d}.json"
        if shard_ok(npy, meta, [pend.text_id[i] for i in idx]):
            done_before += len(idx)
            continue
        parts, toks, fidx = [], [], []
        torch.cuda.synchronize()
        t0 = time.time()
        for b in sb:
            H, n_tok, d = run_batch(eng, pend, rendered, lengths, b)
            parts.append(H)
            toks.append(n_tok)
            fidx.append(d["final_index"])
        torch.cuda.synchronize()
        dt = time.time() - t0
        H = np.concatenate(parts)
        atomic_save_npy(npy, H)
        atomic_write_json(meta, shard_meta(pend, idx, np.concatenate(toks), np.concatenate(fidx), H,
                                           npy.stem, dt))
        n_new += len(idx)
        tok_new += int(np.concatenate(toks).sum())
        t_all += dt
        print(f"shard {si + 1}/{len(shards)}: {len(idx)} texts in {dt:.2f}s "
              f"({n_new + done_before}/{len(pend) - len(bs[0])})", flush=True)
    summ = {"model_load_seconds": load_s, "shards": len(shards), "texts_extracted_this_run": n_new,
            "texts_in_shards_completed_before": done_before, "smoke_texts_reused": len(bs[0]),
            "pilot_texts_reused": prep["n_verified"], "tokens_this_run": tok_new, "seconds_this_run": t_all,
            "tokens_per_sec": tok_new / t_all if t_all else None,
            "texts_per_sec": n_new / t_all if t_all else None,
            "peak_mem_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
            "peak_mem_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
            "nvidia_smi_used_mb_after": nvidia_used_mb(),
            "total_eligible_texts": int(len(items)),
            "total_inference_forward_texts_full_run": n_new}
    atomic_write_json(C.EXTRACT_SUMMARY, summ)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    {"smoke": smoke, "full": full}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit("smoke|full"))()
