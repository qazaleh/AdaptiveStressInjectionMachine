"""IFEval 50-prompt baseline (fixed subset IFEVAL_SUBSET_50.csv) for one model.

  source scripts/env_ifeval.sh && HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 $PY scripts/ifeval_baseline.py <model_key> <batch_size>

Identical call to the passed smoke test (ifeval_smoke.py): official `ifeval` task unchanged (0-shot, do_sample=False,
temperature 0, max_gen_toks 1280, no stop sequences, official strict/loose scorer), system_instruction
"You are a helpful assistant.", chat template, FP16, fixed batch size, experiment-local langdetect/immutabledict/punkt_tab.
Prompt-level metrics = mean over the 50 prompts; instruction-level = pooled over all instructions (the official
agg_inst_level_acc). 95% CIs: prompt bootstrap, 2,000, seed 42 (descriptive). Token cap = response >= 1280 tokens.
Invalid = empty/whitespace response. Writes work/ifeval_baseline_<model>.json and outputs/ifeval_baseline_<model>.jsonl.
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

METRICS = ["prompt_level_strict_acc", "inst_level_strict_acc", "prompt_level_loose_acc", "inst_level_loose_acc"]
CAP = 1280


def main():
    import datasets
    import langdetect
    import nltk
    import torch
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    key, bs = sys.argv[1], int(sys.argv[2])
    S = pd.read_csv(EXP / "IFEVAL_SUBSET_50.csv")
    ds = datasets.load_dataset("google/IFEval", split="train")
    pos = {k: i for i, k in enumerate(ds["key"])}
    idx = sorted(pos[int(k)] for k in S.key)
    iso = {"langdetect_from_deps": str(EXP / "deps/site") in langdetect.__file__,
           "punkt_tab_from_deps": str(EXP / "deps/nltk_data") in str(nltk.data.find("tokenizers/punkt_tab"))}
    t0 = time.time()
    lm = HFLM(pretrained=str(MODELS[key]), dtype="float16", batch_size=bs)
    load_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    res = simple_evaluate(model=lm, tasks=["ifeval"], samples={"ifeval": idx}, system_instruction=SYSTEM,
                          apply_chat_template=True, fewshot_as_multiturn=True, log_samples=True,
                          bootstrap_iters=0, random_seed=0, numpy_random_seed=1234, torch_random_seed=1234,
                          fewshot_random_seed=1234, verbosity="ERROR")
    eval_s = time.time() - t1
    peak_r, peak_a = torch.cuda.max_memory_reserved() / 1e9, torch.cuda.max_memory_allocated() / 1e9
    tok = lm.tokenizer
    group = dict(zip(S.key.astype(int), S.group))
    recs = []
    for s in sorted(res["samples"]["ifeval"], key=lambda x: x["doc_id"]):
        args = s["arguments"]
        ctx = args[0][0] if isinstance(args, list) else args["gen_args_0"]["arg_0"]
        resp = s["resps"][0][0]
        ntok = len(tok(resp, add_special_tokens=False).input_ids)
        recs.append({"model": key, "doc_index": int(s["doc_id"]), "key": int(s["doc"]["key"]),
                     "group": group[int(s["doc"]["key"])], "instruction_id_list": s["doc"]["instruction_id_list"],
                     "response": resp, "response_tokens": ntok, "hit_token_cap": ntok >= CAP,
                     "invalid_empty": not resp.strip(), **{m: s.get(m) for m in METRICS}, "rendered_context": ctx})
    out_dir = EXP / "outputs"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / f"ifeval_baseline_{key}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    R = pd.DataFrame(recs)
    ps, pl = R.prompt_level_strict_acc.astype(float).to_numpy(), R.prompt_level_loose_acc.astype(float).to_numpy()
    ist, il = [np.array(x, float) for x in R.inst_level_strict_acc], [np.array(x, float) for x in R.inst_level_loose_acc]
    rng = np.random.default_rng(42)
    B = rng.integers(0, len(R), (2000, len(R)))
    ci = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]  # noqa: E731
    inst = lambda L, b: np.concatenate([L[i] for i in b]).mean()                 # noqa: E731
    metrics = {"prompt_level_strict_acc": {"estimate": float(ps.mean()), "n": f"{int(ps.sum())}/{len(ps)}",
                                           "ci95": ci(ps[B].mean(1))},
               "inst_level_strict_acc": {"estimate": float(np.concatenate(ist).mean()),
                                         "n": f"{int(np.concatenate(ist).sum())}/{len(np.concatenate(ist))}",
                                         "ci95": ci([inst(ist, b) for b in B])},
               "prompt_level_loose_acc": {"estimate": float(pl.mean()), "n": f"{int(pl.sum())}/{len(pl)}",
                                          "ci95": ci(pl[B].mean(1))},
               "inst_level_loose_acc": {"estimate": float(np.concatenate(il).mean()),
                                        "n": f"{int(np.concatenate(il).sum())}/{len(np.concatenate(il))}",
                                        "ci95": ci([inst(il, b) for b in B])}}
    harness = {k.split(",")[0]: v for k, v in res["results"]["ifeval"].items() if "acc" in k and "stderr" not in k}
    cap = R[R.hit_token_cap]
    checks = {"prompts_match_subset": sorted(R.key) == sorted(S.key.astype(int)) and len(R) == 50,
              "metrics_match_harness_aggregates": all(abs(metrics[m]["estimate"] - harness[m]) < 1e-12 for m in METRICS),
              "all_four_metrics_scored": bool(R[METRICS].notna().all().all()),
              "system_text_once_at_start": bool(R.rendered_context.map(
                  lambda c: c.startswith("<|im_start|>system\n" + SYSTEM) and c.count(SYSTEM) == 1).all()),
              "no_model_default_system": bool((~R.rendered_context.str.contains("You are Qwen|SmolLM")).all()),
              "peak_reserved_below_10_5_gb": peak_r < 10.5, **iso}
    rep = {"model": key, "batch_size": bs, "n_prompts": len(R), "n_instructions": int(len(np.concatenate(ist))),
           "metrics": metrics, "harness_aggregates": harness,
           "token_cap_hits": int(R.hit_token_cap.sum()),
           "token_cap_hits_prompt_strict_pass": int(cap.prompt_level_strict_acc.astype(bool).sum()),
           "token_cap_hits_prompt_loose_pass": int(cap.prompt_level_loose_acc.astype(bool).sum()),
           "token_cap_keys": cap.key.tolist(),
           "invalid_empty_outputs": int(R.invalid_empty.sum()),
           "response_tokens_min_median_max": [int(R.response_tokens.min()), float(R.response_tokens.median()),
                                              int(R.response_tokens.max())],
           "metrics_excluding_cap_hits": {m: float(R[~R.hit_token_cap][m].astype(float).mean())
                                          for m in ("prompt_level_strict_acc", "prompt_level_loose_acc")},
           "by_group_prompt_strict_loose": R.groupby("group").agg(
               n=("key", "size"), strict=("prompt_level_strict_acc", lambda x: int(x.astype(bool).sum())),
               loose=("prompt_level_loose_acc", lambda x: int(x.astype(bool).sum()))).to_dict("index"),
           "peak_reserved_gb": round(peak_r, 3), "peak_allocated_gb": round(peak_a, 3),
           "model_load_s": round(load_s, 1), "eval_s": round(eval_s, 1),
           "checks": checks, "passed": all(checks.values())}
    (EXP / "work" / f"ifeval_baseline_{key}.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
