"""BBH 50-item baseline (fixed subset BBH_SUBSET_50.csv) for one model, validated leaderboard_bbh configuration.

  source scripts/env.sh && HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 $PY scripts/bbh_baseline.py <model_key> <batch_size>

Same call as the passed smoke test (smoke_bbh.py): official 3-shot fixed examples, multiple_choice log-likelihood,
acc_norm; system_instruction "You are a helpful assistant."; chat template; few-shot as multi-turn; FP16.
Overall accuracy = mean acc_norm over the 50 items (micro). 95% CI: item bootstrap, 2,000, seed 42 (descriptive).
Chance = mean over items of 1 / number of choices. Writes work/bbh_baseline_<model>.json and
outputs/bbh_baseline_<model>.jsonl.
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


def main():
    import torch
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    key, bs = sys.argv[1], int(sys.argv[2])
    B = pd.read_csv(EXP / "BBH_SUBSET_50.csv")
    samples = {t: sorted(int(i) for i in g.doc_index) for t, g in B.groupby("task")}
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
                         "choices": conts, "logliks": ll, "acc_norm": float(s["acc_norm"]),
                         "n_choices": len(conts), "rendered_context": ctx})
    out_dir = EXP / "outputs"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / f"bbh_baseline_{key}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    R = pd.DataFrame(recs)
    got = set(zip(R.task, R.doc_index))
    want = set(zip(B.task, B.doc_index))
    acc = R.acc_norm.to_numpy()
    rng = np.random.default_rng(42)
    boot = acc[rng.integers(0, len(acc), (2000, len(acc)))].mean(1)
    checks = {"items_match_subset": got == want and len(R) == 50,
              "all_logliks_finite": all(np.isfinite(x).all() for x in R.logliks),
              "one_loglik_per_choice": bool((R.logliks.map(len) == R.n_choices).all()),
              "system_text_once_at_start": bool(R.rendered_context.map(
                  lambda c: c.startswith("<|im_start|>system\n" + SYSTEM + "\n\n") and c.count(SYSTEM) == 1).all()),
              "no_model_default_system": bool((~R.rendered_context.str.contains("You are Qwen|SmolLM")).all()),
              "peak_reserved_below_10_5_gb": peak_r < 10.5}
    rep = {"model": key, "batch_size": bs, "n_items": len(R),
           "accuracy_acc_norm": float(acc.mean()), "n_correct": int(acc.sum()),
           "ci95_item_bootstrap": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
           "chance_expected": float((1 / R.n_choices).mean()),
           "per_task": R.groupby("task").acc_norm.agg(["sum", "count"]).astype(int).to_dict("index"),
           "harness_per_task_acc_norm": {t: res["results"][t].get("acc_norm,none") for t in sorted(samples)},
           "peak_reserved_gb": round(peak_r, 3), "peak_allocated_gb": round(peak_a, 3),
           "model_load_s": round(load_s, 1), "eval_s": round(eval_s, 1),
           "checks": checks, "passed": all(checks.values()), "lm_eval_version": res.get("lm_eval_version")}
    (EXP / "work" / f"bbh_baseline_{key}.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("per_task", "harness_per_task_acc_norm")}, indent=1))


if __name__ == "__main__":
    main()
