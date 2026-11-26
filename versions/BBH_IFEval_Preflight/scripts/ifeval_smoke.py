"""IFEval 3-example smoke test for one model (official ifeval task, official strict/loose scoring).

  source scripts/env_ifeval.sh && HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 $PY scripts/ifeval_smoke.py <model_key> <batch_size>

Examples: numpy default_rng(42).choice(50, 3) rows of IFEVAL_SUBSET_50.csv (fixed before inference); doc indices are
verified against the dataset key. Official task config unchanged (0-shot, greedy do_sample=False / temperature 0,
max_gen_toks 1280, no stop sequences). System message "You are a helpful assistant." via system_instruction; chat
template. The same 3 examples are run twice to check determinism. Writes work/ifeval_smoke_<model>.json and
smoke_outputs/ifeval_<model>.jsonl.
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


def main():
    import datasets
    import langdetect
    import nltk
    import torch
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    key, bs = sys.argv[1], int(sys.argv[2])
    S = pd.read_csv(EXP / "IFEVAL_SUBSET_50.csv")
    rows = S.iloc[sorted(np.random.default_rng(42).choice(len(S), 3, replace=False))]
    ds = datasets.load_dataset("google/IFEval", split="train")
    pos = {k: i for i, k in enumerate(ds["key"])}
    idx = [pos[int(k)] for k in rows.key]                       # harness doc index = dataset order
    iso = {"langdetect_from_deps": str(EXP / "deps/site") in langdetect.__file__,
           "punkt_tab_from_deps": str(EXP / "deps/nltk_data") in str(nltk.data.find("tokenizers/punkt_tab")),
           "home_nltk_data_absent": not (Path.home() / "nltk_data").exists()}
    t0 = time.time()
    lm = HFLM(pretrained=str(MODELS[key]), dtype="float16", batch_size=bs)
    load_s = time.time() - t0
    gen_cfg = lm.model.generation_config.to_dict()
    runs = []
    for rep in range(2):
        torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        res = simple_evaluate(model=lm, tasks=["ifeval"], samples={"ifeval": idx}, system_instruction=SYSTEM,
                              apply_chat_template=True, fewshot_as_multiturn=True, log_samples=True,
                              bootstrap_iters=0, random_seed=0, numpy_random_seed=1234, torch_random_seed=1234,
                              fewshot_random_seed=1234, verbosity="ERROR")
        runs.append({"res": res, "s": time.time() - t1, "peak_r": torch.cuda.max_memory_reserved() / 1e9,
                     "peak_a": torch.cuda.max_memory_allocated() / 1e9})
    tok = lm.tokenizer
    recs = []
    for s in sorted(runs[0]["res"]["samples"]["ifeval"], key=lambda x: x["doc_id"]):
        args = s["arguments"]
        ctx = args[0][0] if isinstance(args, list) else args["gen_args_0"]["arg_0"]
        resp = s["resps"][0][0]
        ntok = len(tok(resp, add_special_tokens=False).input_ids)
        recs.append({"model": key, "doc_index": int(s["doc_id"]), "key": int(s["doc"]["key"]),
                     "instruction_id_list": s["doc"]["instruction_id_list"], "response": resp,
                     "response_tokens": ntok, "possibly_truncated": ntok >= 1280,
                     **{m: s.get(m) for m in METRICS}, "rendered_context": ctx})
    rep2 = {int(s["doc_id"]): s["resps"][0][0] for s in runs[1]["res"]["samples"]["ifeval"]}
    out_dir = EXP / "smoke_outputs"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / f"ifeval_{key}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    checks = {"three_examples_keys_match_subset": sorted(r["key"] for r in recs) == sorted(int(k) for k in rows.key),
              "responses_non_empty": all(r["response"].strip() for r in recs),
              "all_four_metrics_scored": all(r[m] is not None for r in recs for m in METRICS),
              "no_truncation_at_1280": not any(r["possibly_truncated"] for r in recs),
              "system_text_once_at_start": all(r["rendered_context"].startswith("<|im_start|>system\n" + SYSTEM)
                                               and r["rendered_context"].count(SYSTEM) == 1 for r in recs),
              "no_model_default_system": all("You are Qwen" not in r["rendered_context"]
                                             and "SmolLM" not in r["rendered_context"] for r in recs),
              "repeat_run_identical": all(rep2[r["doc_index"]] == r["response"] for r in recs),
              "peak_reserved_below_10_5_gb": max(x["peak_r"] for x in runs) < 10.5,
              **iso}
    out = {"model": key, "batch_size": bs, "examples": rows[["key", "group", "n_instructions"]].to_dict("records"),
           "harness_results": {k: v for k, v in runs[0]["res"]["results"]["ifeval"].items() if "acc" in k and "stderr" not in k},
           "per_example": [{k: r[k] for k in ("key", "instruction_id_list", "response_tokens", *METRICS)} for r in recs],
           "task_generation_kwargs": runs[0]["res"]["configs"]["ifeval"].get("generation_kwargs"),
           "model_generation_config_defaults": {k: gen_cfg.get(k) for k in ("repetition_penalty", "temperature", "top_p",
                                                                           "top_k", "do_sample")},
           "peak_reserved_gb": round(runs[0]["peak_r"], 3), "peak_allocated_gb": round(runs[0]["peak_a"], 3),
           "peak_reserved_gb_repeat": round(runs[1]["peak_r"], 3),
           "model_load_s": round(load_s, 1), "eval_s": round(runs[0]["s"], 1), "eval_s_repeat": round(runs[1]["s"], 1),
           "checks": checks, "passed": all(checks.values())}
    (EXP / "work" / f"ifeval_smoke_{key}.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
