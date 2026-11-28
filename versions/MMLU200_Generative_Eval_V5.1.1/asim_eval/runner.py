"""GPU runner (NOT executed during implementation/verification).

Refuses to start unless:
  - EVALUATION_CONFIG.json matches the recomputed run configuration (hash);
  - verification_results.json reports overall PASS for that same config hash and the same code hash.
Never reduces question count, token limit, batch size or precision. An out-of-memory error or exceeding the GPU limit
stops the run; completed predictions stay on disk and resume is exact.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

from . import checkpoint as K
from . import config as C
from . import data as D
from . import generation as G
from . import parser as P
from . import prompting as PR

CODE_FILES = ["asim_eval/__init__.py", "asim_eval/config.py", "asim_eval/data.py", "asim_eval/prompting.py",
              "asim_eval/parser.py", "asim_eval/generation.py", "asim_eval/checkpoint.py", "asim_eval/runner.py",
              "scripts/run_eval.py", "scripts/smoke_test.py", "scripts/pilot.py"]


def code_hash() -> str:
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update(f.encode() + b"\0" + (C.EVAL_DIR / f).read_bytes() + b"\0")
    return h.hexdigest()


def preflight_guard() -> tuple[dict, str]:
    stored = json.loads(C.CONFIG_FILE.read_text())
    cfg = D.run_config()
    h = D.run_config_hash(cfg)
    if stored.get("config_hash") != h or stored.get("run_config") != cfg:
        raise SystemExit("EVALUATION_CONFIG.json does not match the current settings/inputs; rebuild and re-verify")
    v = json.loads(C.VERIFICATION_FILE.read_text()) if C.VERIFICATION_FILE.exists() else {}
    if v.get("overall") != "PASS" or v.get("config_hash") != h or v.get("code_hash") != code_hash():
        raise SystemExit("verification has not passed for this exact configuration and code; run scripts/verify.py")
    return cfg, h


def execute(out: Path, model_key: str, h: str, planned: list, make_record, log=print) -> int:
    """Validate the checkpoint, then produce and append every missing planned item in order. make_record(i, key)
    returns the full record; its key and config hash are checked before it is written. Returns the final count."""
    done = K.load(out, model_key, h, planned, log=log)
    for i in range(done, len(planned)):
        rec = make_record(i, planned[i])
        if (rec["model"], rec["condition_id"], rec["qid"]) != planned[i] or rec["config_hash"] != h:
            raise K.CheckpointError(f"record for item {i} does not match the plan/config")
        K.append(out, rec)
    K.final_check(out, model_key, h, planned)
    return len(planned)


LIMIT_BYTES = int(C.GPU_MEMORY_LIMIT_GB * 1e9)   # decimal GB (stricter than GiB)


class GpuSession:
    """Loads one model under the frozen settings and generates one record per call. Used by both the full run and
    the smoke test, so the smoke test exercises exactly the benchmark code path."""

    def __init__(self, model_key: str, cfg_hash: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.key, self.h = torch, model_key, cfg_hash
        torch.manual_seed(C.SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        self.dev = torch.device("cuda:0")
        total = torch.cuda.get_device_properties(self.dev).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, LIMIT_BYTES / total), self.dev)
        path = str(C.snapshot_path(model_key))
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.float16,
                                                          attn_implementation=C.ATTN_IMPLEMENTATION).to(self.dev).eval()
        self.load_seconds = time.time() - t0
        self.gcfg = G.generation_config(self.tok, model_key)
        self.model.generation_config = copy.deepcopy(self.gcfg)
        self.stop = set(G.stop_token_ids(self.tok, model_key))
        self.device_peak_bytes = 0

    def device_used_bytes(self) -> int:
        free, total = self.torch.cuda.mem_get_info(self.dev)
        return total - free

    def record(self, i: int, c: dict, q: dict) -> dict:
        torch = self.torch
        rendered = PR.render(self.tok, c["text"], q)
        ids = PR.encode(self.tok, rendered)
        x = torch.tensor([ids], device=self.dev)
        torch.cuda.synchronize(self.dev)
        t0 = time.time()
        with torch.inference_mode():
            y = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), generation_config=self.gcfg,
                                    **G.generate_kwargs())
        torch.cuda.synchronize(self.dev)
        dt = time.time() - t0
        gen = y[0, len(ids):].tolist()
        ended_eos = bool(gen) and gen[-1] in self.stop
        hit_cap = len(gen) >= C.MAX_NEW_TOKENS and not ended_eos
        text = self.tok.decode(gen, skip_special_tokens=True)
        s = P.score(text, hit_cap, q["gold_letter"], q["choices"])
        alloc_peak = torch.cuda.max_memory_allocated(self.dev)
        self.device_peak_bytes = max(self.device_peak_bytes, self.device_used_bytes())
        return {"model": self.key, "condition_id": c["condition_id"], "qid": q["qid"], "config_hash": self.h,
                "index": i, "condition_type": c["condition_type"], "scenario_id": c.get("scenario_id"),
                "design_level": c.get("design_level"), "question_order": q["order"], "gold": q["gold_letter"],
                "raw_response": text, "extracted": s["extracted"], "status": s["status"], "correct": s["correct"],
                "failure_reason": None if s["status"] == "valid" else s["status"],
                "n_input_tokens": len(ids), "n_generated_tokens": len(gen), "ended_with_eos": ended_eos,
                "hit_token_cap": hit_cap, "rendered_prompt_sha256": C.sha256_text(rendered),
                "generated_token_ids_sha256": C.sha256_text(json.dumps(gen)),
                "seconds": round(dt, 3), "peak_torch_allocated_gb": round(alloc_peak / 1e9, 3),
                "peak_device_used_gb": round(self.device_peak_bytes / 1e9, 3)}

    def over_limit(self) -> bool:
        return (self.torch.cuda.max_memory_allocated(self.dev) > LIMIT_BYTES
                or self.device_peak_bytes > LIMIT_BYTES)


def run(model_key: str) -> None:
    import torch

    cfg, h = preflight_guard()
    questions = D.load_jsonl(C.QUESTION_MANIFEST)
    conditions = D.load_jsonl(C.CONDITIONS_FILE)
    planned = K.plan(model_key, conditions, questions)
    C.PREDICTIONS.mkdir(exist_ok=True)
    out = C.PREDICTIONS / f"{model_key}.jsonl"
    log_path = C.PREDICTIONS / f"{model_key}.log"

    def log(msg):
        line = f"{time.strftime('%F %T')} {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    done = K.load(out, model_key, h, planned, log=log)
    log(f"start model={model_key} config={h[:12]} completed={done}/{len(planned)}")
    if done == len(planned):
        K.final_check(out, model_key, h, planned)
        log("already complete")
        return
    gs = GpuSession(model_key, h)
    qby = {q["qid"]: q for q in questions}
    cby = {c["condition_id"]: c for c in conditions}

    def make_record(i, key):
        _, cid, qid = key
        try:
            rec = gs.record(i, cby[cid], qby[qid])
        except torch.cuda.OutOfMemoryError:
            log(f"OUT OF MEMORY at item {i} ({cid}, {qid}); stopping without changing any setting")
            raise SystemExit(2)
        if gs.over_limit():
            log(f"GPU memory limit {C.GPU_MEMORY_LIMIT_GB} GB exceeded at item {i}; stopping")
            raise SystemExit(3)
        if (i + 1) % 200 == 0:
            log(f"{i + 1}/{len(planned)} done (condition {cid}); device peak {gs.device_peak_bytes / 1e9:.2f} GB")
        return rec

    execute(out, model_key, h, planned, make_record, log=log)
    log(f"complete: {len(planned)} predictions")
