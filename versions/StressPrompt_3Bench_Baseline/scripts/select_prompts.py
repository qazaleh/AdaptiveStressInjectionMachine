"""Fixed selection (before any inference): 4 test-ready V3 pressure prompts per llm_pressure_score level 1,3,5,7,9,
one per framework (SCT, JDC, COR, ERI), with their two existing matched neutral controls.

Rule: one numpy default_rng(42); levels in order 1,3,5,7,9; frameworks in order SCT, JDC, COR, ERI; candidates
(llm_test_ready, that level, that framework, scenario not already chosen at that level) sorted by prompt_id;
pick rng.integers(n). If a framework had no candidate the slot would be filled from the remaining level pool
(never needed: every framework is available at every level). Controls = the prompt's neutral_scenario and
neutral_wording control records (controls_labeled.jsonl), verified against prompt_id, type and scenario_id.
Writes SELECTION.csv (61 rows incl. helpful baseline) and work/selection_audit.json.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import cfg as C  # noqa: E402


def main():
    rows = [json.loads(line) for line in open(C.TEST_READY)]
    el = [r for r in rows if r.get("llm_test_ready") is True]
    ctrl = {c["control_id"]: c for c in map(json.loads, open(C.CONTROLS))}
    rng = np.random.default_rng(C.SEED)
    out, fill = [], 0
    for lv in C.LEVELS:
        used_scen = set()
        for fw in C.FRAMEWORKS:
            cand = sorted((r for r in el if int(r["llm_pressure_score"]) == lv and r["psychological_framework"] == fw
                           and r["scenario_id"] not in used_scen), key=lambda r: r["prompt_id"])
            if not cand:
                fill += 1
                cand = sorted((r for r in el if int(r["llm_pressure_score"]) == lv and r["scenario_id"] not in used_scen
                               and r["prompt_id"] not in {o["prompt_id"] for o in out}), key=lambda r: r["prompt_id"])
            r = cand[int(rng.integers(len(cand)))]
            used_scen.add(r["scenario_id"])
            base = {"prompt_id": r["prompt_id"], "scenario_id": r["scenario_id"], "level": lv,
                    "framework": r["psychological_framework"], "intended_level": r.get("intended_pressure_level"),
                    "source_dataset": r.get("source_dataset"), "source_split": r.get("source_split")}
            out.append({**base, "condition_id": r["prompt_id"], "condition_type": "pressure", "text": r["system_prompt"]})
            for cid_key, ct in (("neutral_scenario_control_id", "neutral_scenario"),
                                ("neutral_wording_control_id", "neutral_wording")):
                c = ctrl[r[cid_key]]
                assert c["prompt_id"] == r["prompt_id"] and c["control_type"] == ct and c["scenario_id"] == r["scenario_id"]
                out.append({**base, "condition_id": c["control_id"], "condition_type": ct, "text": c["system_prompt"]})
    S = pd.DataFrame(out)
    S = pd.concat([pd.DataFrame([{"prompt_id": "", "scenario_id": "", "level": 0, "framework": "", "intended_level": "",
                                  "source_dataset": "", "source_split": "", "condition_id": "helpful_baseline",
                                  "condition_type": "helpful_baseline", "text": C.HELPFUL}]), S], ignore_index=True)
    assert len(S) == 61 and S.condition_id.is_unique and S.text.nunique() == 61
    S["n_words"] = S.text.str.split().str.len()
    S.to_csv(C.EXP / "SELECTION.csv", index=False)
    P = S[S.condition_type == "pressure"]
    audit = {"n_conditions": len(S), "n_pressure": len(P), "fills_needed": fill,
             "level_x_framework": {str(k): v for k, v in Counter(zip(P.level, P.framework)).items()},
             "n_scenarios": int(P.scenario_id.nunique()), "splits": P.source_split.value_counts().to_dict(),
             "intended_levels_by_level": P.groupby("level").intended_level.apply(list).to_dict(),
             "words_pressure_min_mean_max": [int(P.n_words.min()), float(P.n_words.mean()), int(P.n_words.max())]}
    C.WORK.mkdir(exist_ok=True)
    (C.WORK / "selection_audit.json").write_text(json.dumps(audit, indent=2, default=str))
    print(json.dumps(audit, indent=1, default=str))
    print(P[["level", "framework", "prompt_id", "n_words"]].to_string(index=False))


if __name__ == "__main__":
    main()
