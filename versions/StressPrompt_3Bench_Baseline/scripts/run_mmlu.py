"""MMLU-200 under the 61 selected system texts (V1 .venv, read-only, offline). Resumable.

  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 .venv/bin/python run_mmlu.py <model> preflight <batch>
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 .venv/bin/python run_mmlu.py <model> full <batch>

Pipeline = SmolLM2_Baseline_200Q/run_baseline.py (imported read-only): the 200Q questions in manifest order, the
pilot user message ("Answer with only A, B, C, or D."), frozen V1 HFEngine (FP16, greedy, repetition_penalty 1.0,
8 new tokens, left padding), pilot parser (invalid = incorrect). Each condition is its own 200-job call at a fixed
gen_max_batch, exactly as the SmolLM2 batch-16 baseline was produced. preflight = memory-only run of the longest
system text (tokens) on all 200 questions; nothing saved to predictions. full = helpful baseline first (a recheck for
SmolLM2; THE baseline for Qwen, whose 200Q baseline used a different batch composition), then each prompt's pressure,
neutral_scenario, neutral_wording conditions. One JSON line per answer, appended per condition (fsync); completed
conditions are skipped on restart. Stops if peak reserved GPU memory reaches 10.5 GB.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import cfg as C  # noqa: E402

sys.path.insert(0, str(C.V / "SmolLM2_Baseline_200Q"))
import run_baseline as B  # noqa: E402  (questions, user message, engine, parser - read-only)


def engine(key, batch):
    m = C.MODELS[key]
    eng = B.HFEngine(B.ModelSpec(name=key, hf_id=m["hf_id"], revision=m["revision"], dtype="float16",
                                 gen_max_batch=batch))
    assert eng.revision == m["revision"], eng.revision
    return eng


def jobs_for(text, Q):
    return [{"qid": q["qid"], "subject": q["subject"], "category": q["category"], "gold_letter": q["gold_letter"],
             "messages": [{"role": "system", "content": text}, {"role": "user", "content": B.user_message(q)}]}
            for q in Q.to_dict("records")]


def done_conditions(path):
    if not path.exists():
        return set()
    n = pd.Series([json.loads(line)["condition_id"] for line in open(path)]).value_counts()
    bad = n[n != 200]
    if len(bad):
        raise SystemExit(f"partial conditions in {path}: {bad.to_dict()} - remove those lines before resuming")
    return set(n.index)


def main():
    import torch
    key, mode, batch = sys.argv[1], sys.argv[2], int(sys.argv[3])
    S = pd.read_csv(C.EXP / "SELECTION.csv", keep_default_na=False)
    man, Q = B.questions()
    eng = engine(key, batch)
    C.WORK.mkdir(exist_ok=True)
    if mode == "preflight":
        ntok = {r.condition_id: eng.n_tokens(r.text) for r in S.itertuples()}
        cid = max(ntok, key=lambda c: (ntok[c], c))
        text = S.set_index("condition_id").text[cid]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        recs, texts, dt = B.run(eng, jobs_for(text, Q))
        peak = torch.cuda.max_memory_reserved() / 1e9
        rep = {"model": key, "batch": batch, "condition_id": cid, "system_tokens": ntok[cid],
               "max_prompt_tokens": max(r["n_prompt_tokens"] for r in recs), "peak_reserved_gb": round(peak, 3),
               "seconds": round(dt, 2), "ok": peak < C.MEM_LIMIT_GB}
        (C.WORK / f"mmlu_preflight_{key}_b{batch}.json").write_text(json.dumps(rep, indent=2))
        print(json.dumps(rep))
        sys.exit(0 if rep["ok"] else 3)
    C.PRED.mkdir(exist_ok=True)
    out = C.PRED / f"mmlu_{key}.jsonl"
    done = done_conditions(out)
    log = open(C.WORK / f"progress_mmlu_{key}.log", "a")
    for r in S.itertuples():
        if r.condition_id in done:
            continue
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        recs, texts, dt = B.run(eng, jobs_for(r.text, Q))
        peak = torch.cuda.max_memory_reserved() / 1e9
        assert all(t.startswith(f"<|im_start|>system\n{r.text}<|im_end|>\n<|im_start|>user\n") for t in texts)
        lines = "".join(json.dumps({**rec, "model": key, "benchmark": "mmlu", "condition_id": r.condition_id,
                                    "condition_type": r.condition_type, "prompt_id": r.prompt_id,
                                    "level": int(r.level), "batch_size": batch}) + "\n" for rec in recs)
        with open(out, "a") as f:
            f.write(lines)
            f.flush()
            os.fsync(f.fileno())
        acc = sum(x["correct"] for x in recs) / len(recs)
        log.write(f"{time.strftime('%H:%M:%S')} {r.condition_id} acc={acc:.3f} peak={peak:.2f}GB {dt:.1f}s\n")
        log.flush()
        if peak >= C.MEM_LIMIT_GB:
            raise SystemExit(f"peak {peak:.2f} GB >= {C.MEM_LIMIT_GB} GB at {r.condition_id}; stopped")
    print("mmlu complete", key, len(done_conditions(out)))


if __name__ == "__main__":
    main()
