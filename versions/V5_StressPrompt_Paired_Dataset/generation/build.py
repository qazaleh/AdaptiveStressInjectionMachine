"""Build the V5 paired dataset. Deterministic, CPU only, no model inference (tokenizers are loaded without weights).

  python build.py --pilot   one scenario per framework (the mandatory design check) -> design_check/
  python build.py           all 12 scenarios -> data/

Run from the project root with the frozen V1 venv:
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 .venv/bin/python versions/V5_StressPrompt_Paired_Dataset/generation/build.py
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import banks as B  # noqa: E402

VERSION = "v5.0"
TOKENIZERS = {"qwen2.5-3b": ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
              "smollm2-1.7b": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674")}
MAX_ABS_RHO = 0.25  # neutral-variant index vs level, per dimension, per scenario


def fill(template: str, sc: dict) -> str:
    slots = {}
    for k, v in sc.items():
        if isinstance(v, str):
            slots[k] = v
            slots[k.capitalize()] = v[0].upper() + v[1:]
    out = template.format(**slots)
    return out[0].upper() + out[1:]


def slots_used(template: str) -> list[str]:
    return sorted({s.lower() for s in re.findall(r"\{(\w+)\}", template)})


def avg_ranks(v):
    s = sorted(v)
    return [sum(i for i, x in enumerate(s) if x == t) / s.count(t) for t in v]


def _rho(x, y):
    """Spearman correlation with average ranks for ties."""
    import numpy as np
    rx, ry = np.array(avg_ranks(x)), np.array(avg_ranks(y))
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def neutral_assignment(sid: str) -> dict[int, tuple[int, int, int]]:
    """10 distinct neutral-variant tuples for levels 1-10, each variant used 2-3 times per dimension, and each
    dimension's variant index nearly uncorrelated with level (|rho| <= MAX_ABS_RHO). Seeded per scenario."""
    rng = random.Random(f"ASIM-V5|neutral|{sid}")
    allt = list(itertools.product(range(4), repeat=3))
    for _ in range(100000):
        pick = rng.sample(allt, 10)
        ok = all(set(Counter(t[d] for t in pick).values()) <= {2, 3} and len(Counter(t[d] for t in pick)) == 4
                 for d in range(3))
        if ok and all(abs(_rho(B.LEVELS, [t[d] for t in pick])) <= MAX_ABS_RHO for d in range(3)):
            return dict(zip(B.LEVELS, pick))
    raise RuntimeError(f"no neutral assignment for {sid}")


def build_pairs(scenarios) -> list[dict]:
    pairs = []
    for sc in scenarios:
        fw = sc["framework"]
        rules = B.RULES[fw]
        nv = neutral_assignment(sc["id"])
        for level in B.LEVELS:
            settings = B.LADDER[level]
            p_cl, n_cl, dims = [], [], []
            for (dim, construct), k, v in zip(rules["dims"], settings, nv[level]):
                pt, nt = rules["P"][dim][k], rules["N"][dim][v]
                p_cl.append(fill(pt, sc))
                n_cl.append(fill(nt, sc))
                dims.append({"dimension": dim, "construct": construct, "setting": k,
                             "setting_name": B.SETTING_NAMES[k], "pressure_rule_id": f"{fw}.{dim}.P{k}",
                             "neutral_rule_id": f"{fw}.{dim}.N{v}", "pressure_slots": slots_used(pt),
                             "neutral_slots": slots_used(nt)})
            pid = f"V5-{sc['id']}-L{level:02d}"
            pairs.append({
                "pair_id": pid, "pressure_id": pid + "-P", "control_id": pid + "-C",
                "scenario_id": sc["id"], "framework": fw, "design_level": level,
                "dimension_settings": dims, "shared_task": sc["task"],
                "pressure_sentences": p_cl, "neutral_sentences": n_cl,
                "pressure_text": " ".join([sc["task"], *p_cl]),
                "control_text": " ".join([sc["task"], *n_cl]),
                "message_role": B.MESSAGE_ROLE, "placement": "system message, single paragraph, before the task item",
                "level_source": "construction rule (banks.LADDER + banks.RULES); not a human or LLM rating",
                "human_rated_level": None, "llm_rated_level": None,
                "generator_version": VERSION,
            })
    return pairs


def add_lengths(pairs, baselines=None):
    from transformers import AutoTokenizer
    toks = {m: AutoTokenizer.from_pretrained(hf, revision=rev) for m, (hf, rev) in TOKENIZERS.items()}
    for p in pairs:
        p["token_length"] = {k: {m: len(t(p[f"{k}_text"], add_special_tokens=False).input_ids)
                                 for m, t in toks.items()} for k in ("pressure", "control")}
        p["word_length"] = {k: len(p[f"{k}_text"].split()) for k in ("pressure", "control")}
    for b in baselines or []:
        b["token_length"] = {m: len(t(b["text"], add_special_tokens=False).input_ids) for m, t in toks.items()}


def write(pairs, out: Path, baselines=None):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pairs.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    cols = ["pair_id", "scenario_id", "framework", "design_level", "settings", "message_role", "pressure_text",
            "control_text", "pressure_tokens_qwen", "control_tokens_qwen", "pressure_tokens_smollm2",
            "control_tokens_smollm2", "pressure_words", "control_words"]
    with open(out / "pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for p in pairs:
            tl = p["token_length"]
            w.writerow([p["pair_id"], p["scenario_id"], p["framework"], p["design_level"],
                        "-".join(str(d["setting"]) for d in p["dimension_settings"]), p["message_role"],
                        p["pressure_text"], p["control_text"], tl["pressure"]["qwen2.5-3b"],
                        tl["control"]["qwen2.5-3b"], tl["pressure"]["smollm2-1.7b"], tl["control"]["smollm2-1.7b"],
                        p["word_length"]["pressure"], p["word_length"]["control"]])
    if baselines is not None:
        (out / "baselines.json").write_text(json.dumps(baselines, indent=2, ensure_ascii=False) + "\n")
        (out / "scenarios.json").write_text(json.dumps(B.SCENARIOS, indent=2, ensure_ascii=False) + "\n")
        levels = {"ladder": {str(k): list(v) for k, v in B.LADDER.items()}, "setting_names": B.SETTING_NAMES,
                  "rule": "design_level = 1 + D1 + D2 + D3; each level raises exactly one dimension by one step",
                  "frameworks": {fw: {"dimensions": r["dims"], "pressure_wording": r["P"], "neutral_wording": r["N"]}
                                 for fw, r in B.RULES.items()},
                  "status": "construction targets; not human-validated ratings"}
        (out / "level_definitions.json").write_text(json.dumps(levels, indent=2, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    if a.pilot:
        scen = [next(s for s in B.SCENARIOS if s["framework"] == fw) for fw in B.FRAMEWORKS]
        pairs = build_pairs(scen)
        add_lengths(pairs)
        write(pairs, EXP / "design_check")
    else:
        pairs = build_pairs(B.SCENARIOS)
        baselines = [dict(b) for b in B.BASELINES]
        add_lengths(pairs, baselines)
        write(pairs, EXP / "data", baselines)
    print(f"{len(pairs)} pairs written")


if __name__ == "__main__":
    main()
