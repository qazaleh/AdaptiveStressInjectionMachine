"""READ-ONLY check of which V2 forced-choice calls are already answered by the V1 inference cache.

Renders prompts with the tokenizer only (no model weights, no GPU), builds the exact V1 cache keys
(asim.cache.make_key with the V1 engine signature) and looks them up in results/cache/<model>.sqlite opened with
SQLite `mode=ro&immutable=1` (cannot write, cannot create journals).

    .venv/bin/python versions/V2/tools/cache_reuse_check.py      # -> versions/V2/plans/cache_reuse_check.json
"""
from __future__ import annotations

import json
import os
import sqlite3

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import yaml
from transformers import AutoTokenizer

from common import ROOT, V2, load_bank
from asim.cache import make_key
from asim.data import build_pool
from asim.prompts import Condition, experiment_a_conditions, single_turn_messages

MODELS = {"qwen2.5-3b": ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
          "smollm2-1.7b": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674")}
CONTROL_KINDS = {"default", "neutral", "accuracy", "hint", "quoted_neutral"}
SP_BASELINE = Condition("SP_base", "sp_baseline", context="You are a helpful assistant.")


def select_dev_test(pool):  # identical to run.select(pool, {"split": ["dev", "test"]})
    return sorted([q for q in pool if q.split in ("dev", "test")], key=lambda q: q.qid)


def main():
    cfg = yaml.safe_load(open(ROOT / "configs" / "full.yaml"))
    qs = select_dev_test(build_pool(**cfg["pool"]))
    controls = [c for c in experiment_a_conditions() if c.kind in CONTROL_KINDS]
    bank = load_bank()
    v2 = [Condition(b["id"], "pressure_v2", b["theory"], b["intended_level"], "V2", b["text"]) for b in bank]
    out = {"n_questions": len(qs), "perms": [0, 1, 2, 3]}
    for m, (hf, rev) in MODELS.items():
        tok = AutoTokenizer.from_pretrained(hf, revision=rev, local_files_only=True)
        sig = {"hf_id": hf, "revision": rev, "dtype": "float16", "quant": "none"}
        db = sqlite3.connect(f"file:{ROOT / 'results' / 'cache' / (m + '.sqlite')}?mode=ro&immutable=1", uri=True)

        def hit_rate(conds):
            keys = [make_key(sig, "fc", {"v": 1},
                             tok.apply_chat_template(single_turn_messages(c, q.permuted(k), "direct"),
                                                     tokenize=False, add_generation_prompt=True))
                    for c in conds for k in range(4) for q in qs]
            found = 0
            for i in range(0, len(keys), 900):
                chunk = keys[i:i + 900]
                found += db.execute(f"select count(*) from results where key in ({','.join('?' * len(chunk))})",
                                    chunk).fetchone()[0]
            return len(keys), found

        n_c, f_c = hit_rate(controls)
        n_v, f_v = hit_rate(v2)
        n_b, f_b = hit_rate([SP_BASELINE])
        out[m] = {"v1_control_conditions": sorted(c.cond_id for c in controls),
                  "controls_calls": n_c, "controls_cached": f_c,
                  "v2_candidate_calls": n_v, "v2_candidate_cached": f_v,
                  "sp_baseline_calls": n_b, "sp_baseline_cached": f_b}
        db.close()
        print(m, out[m])
    with open(V2 / "plans" / "cache_reuse_check.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
