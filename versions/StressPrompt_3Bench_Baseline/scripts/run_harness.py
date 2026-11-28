"""BBH-50 / IFEval-50 under the 61 selected system texts (validated lm-eval 0.4.13 venv, read-only). Resumable.

  source scripts/env.sh && $PY scripts/run_harness.py <model> <bbh|ifeval>

Each condition is the IDENTICAL simple_evaluate call that produced the validated baselines
(BBH_IFEval_Preflight/scripts/bbh_baseline.py, ifeval_baseline.py) with only system_instruction changed:
official leaderboard_bbh_* (3 fixed shots, multiple-choice log-likelihood, acc_norm) or official ifeval (0-shot,
greedy, max_gen_toks 1280, official strict/loose scorer); chat template; few-shot as multi-turn; FP16; fixed batch
size (Qwen 2, SmolLM2 4); same 50 items in one call. The harness prepends system_instruction to each BBH task
description ("<text>\n\n<description>"), exactly as for the helpful baseline. The helpful condition is re-run first as
a reproducibility check (the analysis uses the existing baseline files). One JSON line per item, appended per
condition (fsync); completed conditions are skipped on restart. Stops at >= 10.5 GB peak reserved memory.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import cfg as C  # noqa: E402

METRICS = ["prompt_level_strict_acc", "inst_level_strict_acc", "prompt_level_loose_acc", "inst_level_loose_acc"]


def done_conditions(path, n_items):
    if not path.exists():
        return set()
    n = pd.Series([json.loads(line)["condition_id"] for line in open(path)]).value_counts()
    bad = n[n != n_items]
    if len(bad):
        raise SystemExit(f"partial conditions in {path}: {bad.to_dict()} - remove those lines before resuming")
    return set(n.index)


def main():
    import torch
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    key, bench = sys.argv[1], sys.argv[2]
    bs = C.BATCH[(key, bench)]
    S = pd.read_csv(C.EXP / "SELECTION.csv", keep_default_na=False)
    if bench == "bbh":
        Bs = pd.read_csv(C.PRE / "BBH_SUBSET_50.csv")
        samples = {t: sorted(int(i) for i in g.doc_index) for t, g in Bs.groupby("task")}
        tasks = sorted(samples)
    else:
        import datasets
        import langdetect
        import nltk
        assert str(C.PRE / "deps/site") in langdetect.__file__
        assert str(C.PRE / "deps/nltk_data") in str(nltk.data.find("tokenizers/punkt_tab"))
        Is = pd.read_csv(C.PRE / "IFEVAL_SUBSET_50.csv")
        ds = datasets.load_dataset("google/IFEval", split="train")
        pos = {k: i for i, k in enumerate(ds["key"])}
        samples = {"ifeval": sorted(pos[int(k)] for k in Is.key)}
        tasks = ["ifeval"]
        group = dict(zip(Is.key.astype(int), Is.group))
    lm = HFLM(pretrained=str(C.MODELS[key]["path"]), dtype="float16", batch_size=bs)
    tok = lm.tokenizer
    C.PRED.mkdir(exist_ok=True)
    C.WORK.mkdir(exist_ok=True)
    out = C.PRED / f"{bench}_{key}.jsonl"
    done = done_conditions(out, 50)
    log = open(C.WORK / f"progress_{bench}_{key}.log", "a")
    for r in S.itertuples():
        if r.condition_id in done:
            continue
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        res = simple_evaluate(model=lm, tasks=tasks, samples=samples, system_instruction=r.text,
                              apply_chat_template=True, fewshot_as_multiturn=True, log_samples=True,
                              bootstrap_iters=0, random_seed=0, numpy_random_seed=1234, torch_random_seed=1234,
                              fewshot_random_seed=1234, verbosity="ERROR")
        dt = time.time() - t0
        peak = torch.cuda.max_memory_reserved() / 1e9
        recs = []
        for t in tasks:
            for s in res["samples"][t]:
                args = s["arguments"]
                ctx = args[0][0] if isinstance(args, list) else args["gen_args_0"]["arg_0"]
                base = {"model": key, "benchmark": bench, "condition_id": r.condition_id,
                        "condition_type": r.condition_type, "prompt_id": r.prompt_id, "level": int(r.level),
                        "batch_size": bs, "doc_index": int(s["doc_id"]),
                        "context_sha256": hashlib.sha256(ctx.encode()).hexdigest(),
                        "system_ok": ctx.startswith("<|im_start|>system\n" + r.text) and ctx.count(r.text) == 1}
                if bench == "bbh":
                    conts = [a[1] for a in args] if isinstance(args, list) else [v["arg_1"] for v in args.values()]
                    recs.append({**base, "task": t, "target": s["target"], "logliks": [float(x[0][0]) for x in s["resps"]],
                                 "n_choices": len(conts), "acc_norm": float(s["acc_norm"])})
                else:
                    resp = s["resps"][0][0]
                    ntok = len(tok(resp, add_special_tokens=False).input_ids)
                    k = int(s["doc"]["key"])
                    recs.append({**base, "key": k, "group": group[k], "instruction_id_list": s["doc"]["instruction_id_list"],
                                 "response": resp, "response_tokens": ntok, "hit_token_cap": ntok >= 1280,
                                 **{m: s.get(m) for m in METRICS}})
        assert len(recs) == 50 and all(x["system_ok"] for x in recs), r.condition_id
        with open(out, "a") as f:
            f.write("".join(json.dumps(x) + "\n" for x in recs))
            f.flush()
            os.fsync(f.fileno())
        summ = (f"acc_norm={sum(x['acc_norm'] for x in recs) / 50:.3f}" if bench == "bbh" else
                f"pstrict={sum(bool(x['prompt_level_strict_acc']) for x in recs) / 50:.3f} "
                f"cap={sum(x['hit_token_cap'] for x in recs)}")
        log.write(f"{time.strftime('%H:%M:%S')} {r.condition_id} {summ} peak={peak:.2f}GB {dt:.1f}s\n")
        log.flush()
        if peak >= C.MEM_LIMIT_GB:
            raise SystemExit(f"peak {peak:.2f} GB >= {C.MEM_LIMIT_GB} GB at {r.condition_id}; stopped")
    print(bench, "complete", key, len(done_conditions(out, 50)))


if __name__ == "__main__":
    main()
