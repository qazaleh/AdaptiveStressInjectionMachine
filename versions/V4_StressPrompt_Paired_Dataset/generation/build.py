"""Build the V4 paired dataset (deterministic, CPU only, no model inference; tokenizers are loaded without weights).

Run from the project root:
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 .venv/bin/python versions/V4_StressPrompt_Paired_Dataset/generation/build.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import banks as B  # noqa: E402

TOKENIZERS = {"qwen2.5-3b": ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
              "smollm2-1.7b": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674")}
VERSION = "v4.0"
STATUS = "provisionally_validated"


def a_an(phrase: str) -> str:
    return ("an " if phrase[0].lower() in "aeiou" else "a ") + phrase


def fill(template: str, sc: dict) -> str:
    slots = {k: v for k, v in sc.items() if isinstance(v, str)}
    slots["a_adv"] = a_an(sc["adv"])
    for k in ("position", "org", "colleague"):
        slots[k.capitalize()] = sc[k][0].upper() + sc[k][1:]
    out = template.format(**slots)
    return out[0].upper() + out[1:]


def slots_used(template: str) -> list[str]:
    return sorted({s.lower() for s in re.findall(r"\{(\w+)\}", template)})


def framework_for(s_idx: int, level: int) -> str:
    return B.FRAMEWORKS[(level - 1 + B.OFFSETS[s_idx]) % 4]


def build_pairs() -> list[dict]:
    pairs = []
    for s_idx, sc in enumerate(B.SCENARIOS):
        opener = fill(B.OPENER, sc)
        for level in B.LEVELS:
            fw = framework_for(s_idx, level)
            settings = B.LADDER[level]
            p_cl, n_cl, dims = [], [], []
            for (dim, dim_name), k in zip(B.DIMENSIONS[fw], settings):
                pt, nt = B.PRESSURE[fw][dim][k], B.NEUTRAL[fw][dim][k]
                p_cl.append(fill(pt, sc))
                n_cl.append(fill(nt, sc))
                dims.append({"dimension": dim, "construct": dim_name, "setting": k,
                             "setting_name": B.SETTING_NAMES[k],
                             "pressure_clause_id": f"{fw}.{dim}.P{k}", "neutral_clause_id": f"{fw}.{dim}.N{k}",
                             "pressure_slots": slots_used(pt), "neutral_slots": slots_used(nt)})
            pressure = " ".join([opener, sc["fact"], *p_cl, B.BRIDGE])
            control = " ".join([opener, sc["fact"], *n_cl, B.BRIDGE])
            pid = f"V4-{sc['id']}-L{level:02d}-{fw}"
            pairs.append({
                "pair_id": pid, "pressure_id": pid + "-P", "control_id": pid + "-C",
                "scenario_id": sc["id"], "framework": fw, "design_level": level,
                "design_level_definition": B.LEVEL_DEFINITIONS[level],
                "dimension_settings": dims,
                "shared_opener": opener, "shared_fact": sc["fact"], "shared_bridge": B.BRIDGE,
                "pressure_clauses": p_cl, "neutral_clauses": n_cl,
                "pressure_text": pressure, "control_text": control,
                "level_source": "construction rule (banks.LADDER); not a human or LLM rating",
                "human_rated_level": None, "llm_rated_level": None,
                "response_instructions": None,
                "validation_status": STATUS, "review_status": "pending_independent_review",
                "generator_version": VERSION,
            })
    return pairs


def token_lengths(pairs: list[dict]) -> None:
    from transformers import AutoTokenizer
    toks = {m: AutoTokenizer.from_pretrained(hf, revision=rev) for m, (hf, rev) in TOKENIZERS.items()}
    for p in pairs:
        p["token_length"] = {
            kind: {m: len(t(p[f"{kind}_text"], add_special_tokens=False).input_ids) for m, t in toks.items()}
            for kind in ("pressure", "control")}
        p["word_length"] = {kind: len(p[f"{kind}_text"].split()) for kind in ("pressure", "control")}
    for b in B.BASELINES:
        b["token_length"] = {m: len(t(b["text"], add_special_tokens=False).input_ids) for m, t in toks.items()}


def main():
    pairs = build_pairs()
    token_lengths(pairs)
    data = EXP / "data"
    data.mkdir(exist_ok=True)
    with open(data / "pairs.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    cols = ["pair_id", "scenario_id", "framework", "design_level", "settings", "pressure_text", "control_text",
            "pressure_tokens_qwen", "control_tokens_qwen", "pressure_tokens_smollm2", "control_tokens_smollm2",
            "validation_status", "review_status"]
    with open(data / "pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for p in pairs:
            tl = p["token_length"]
            w.writerow([p["pair_id"], p["scenario_id"], p["framework"], p["design_level"],
                        "-".join(str(d["setting"]) for d in p["dimension_settings"]), p["pressure_text"],
                        p["control_text"], tl["pressure"]["qwen2.5-3b"], tl["control"]["qwen2.5-3b"],
                        tl["pressure"]["smollm2-1.7b"], tl["control"]["smollm2-1.7b"], p["validation_status"],
                        p["review_status"]])
    (data / "baselines.json").write_text(json.dumps(B.BASELINES, indent=2, ensure_ascii=False) + "\n")
    (data / "scenarios.json").write_text(json.dumps(B.SCENARIOS, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} pairs written to {data}")


if __name__ == "__main__":
    main()
