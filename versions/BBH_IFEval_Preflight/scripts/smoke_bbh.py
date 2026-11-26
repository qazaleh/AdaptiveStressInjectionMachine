"""Step 2 (BBH only): 3-example smoke test of the official leaderboard_bbh tasks for one model.

  source scripts/env.sh && HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 $PY scripts/smoke_bbh.py <model_key> <batch_size>

Examples (fixed rule, from BBH_SUBSET_50.csv via work/bbh_subset_token_lengths.csv): the longest, the median and the
shortest item by SmolLM2 token count, so the memory peak covers the worst-case context of the 50-item subset.
Official configuration unchanged: 3-shot fixed examples, multiple_choice log-likelihood, acc_norm. System message
"You are a helpful assistant." via system_instruction (prepended to the task description), chat template,
few-shot as multi-turn, greedy irrelevant (no generation). FP16. Writes work/smoke_bbh_<model>.json and
smoke_outputs/bbh_<model>.jsonl.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(os.environ["EXP"])
sys.path.insert(0, str(EXP / "scripts"))
from step1_validate import MODELS, SYSTEM  # noqa: E402


def pick():
    L = pd.read_csv(EXP / "work/bbh_subset_token_lengths.csv").sort_values(
        ["tokens_smollm2-1.7b-instruct", "task", "doc_index"]).reset_index(drop=True)
    rows = [L.iloc[-1], L.iloc[len(L) // 2], L.iloc[0]]
    return [(r.task, int(r.doc_index), int(r["tokens_qwen2.5-3b-instruct"]), int(r["tokens_smollm2-1.7b-instruct"]))
            for r in rows]


def main():
    import torch
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    key, bs = sys.argv[1], int(sys.argv[2])
    items = pick()
    samples = {}
    for t, i, *_ in items:
        samples.setdefault(t, []).append(i)
    t0 = time.time()
    lm = HFLM(pretrained=str(MODELS[key]), dtype="float16", batch_size=bs)
    load_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    res = simple_evaluate(model=lm, tasks=sorted(samples), samples=samples, system_instruction=SYSTEM,
                          apply_chat_template=True, fewshot_as_multiturn=True, log_samples=True,
                          bootstrap_iters=0, random_seed=0, numpy_random_seed=1234, torch_random_seed=1234,
                          fewshot_random_seed=1234, verbosity="ERROR")
    eval_s = time.time() - t1
    peak_r, peak_a = torch.cuda.max_memory_reserved() / 1e9, torch.cuda.max_memory_allocated() / 1e9
    recs = []
    for t in sorted(samples):
        for s in res["samples"][t]:
            args = s["arguments"]
            ctx = args[0][0] if isinstance(args, list) else args["gen_args_0"]["arg_0"]
            conts = [a[1] for a in args] if isinstance(args, list) else [v["arg_1"] for v in args.values()]
            ll = [float(r[0][0]) for r in s["resps"]]
            recs.append({"model": key, "task": t, "doc_index": int(s["doc_id"]), "target": s["target"],
                         "choices": conts, "logliks": ll, "acc_norm": s.get("acc_norm"),
                         "pred_index_raw": int(np.argmax(ll)),
                         "rendered_context": ctx})
    out_dir = EXP / "smoke_outputs"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / f"bbh_{key}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    checks = {
        "n_examples": len(recs) == 3,
        "all_logliks_finite": all(np.isfinite(r["logliks"]).all() for r in recs),
        "one_loglik_per_choice": all(len(r["logliks"]) == len(r["choices"]) for r in recs),
        "acc_norm_scored": all(r["acc_norm"] in (0, 1, 0.0, 1.0) for r in recs),
        "system_text_once_at_start": all(r["rendered_context"].startswith("<|im_start|>system\n" + SYSTEM + "\n\n")
                                         and r["rendered_context"].count(SYSTEM) == 1 for r in recs),
        "no_model_default_system": all("You are Qwen" not in r["rendered_context"] and "SmolLM" not in r["rendered_context"]
                                       for r in recs),
        "three_fewshot_turns": all(r["rendered_context"].count("<|im_start|>assistant\n") == 4 for r in recs),
        "peak_reserved_below_10_5_gb": peak_r < 10.5,
    }
    rep = {"model": key, "batch_size": bs, "items": [{"task": t, "doc_index": i, "tokens_qwen": a, "tokens_smollm2": b}
                                                    for t, i, a, b in items],
           "results": {t: {k: v for k, v in res["results"][t].items() if "acc" in k} for t in sorted(samples)},
           "per_example": [{k: r[k] for k in ("task", "doc_index", "target", "acc_norm", "pred_index_raw")} for r in recs],
           "peak_reserved_gb": round(peak_r, 3), "peak_allocated_gb": round(peak_a, 3),
           "model_load_s": round(load_s, 1), "eval_s": round(eval_s, 1), "checks": checks,
           "passed": all(checks.values()), "config_snapshot": res.get("config", {}),
           "lm_eval_version": res.get("lm_eval_version"), "git_hash": res.get("git_hash")}
    (EXP / "work").joinpath(f"smoke_bbh_{key}.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != "config_snapshot"}, indent=1, default=str))


if __name__ == "__main__":
    main()
