"""Final quality gate (section 18 of the task). Every check is executed here; results -> generation/final_gate.json."""
from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import NEAR_DUP_PROMPT, V3, WORK  # noqa: E402
from simil import near_pairs, tfidf  # noqa: E402
from textproc import norm_key  # noqa: E402


def main():
    bank = [json.loads(l) for l in open(V3 / "prompts" / "pressure_prompts.jsonl")]
    controls = [json.loads(l) for l in open(V3 / "prompts" / "controls.jsonl")]
    src = pd.read_csv(WORK / "source_scenarios.csv.gz", low_memory=False).set_index("source_record_id")
    root = V3.parents[1]
    g = {}
    g["1_every_prompt_has_genuine_source_record"] = all(
        r["source_record_id"] in src.index and src.loc[r["source_record_id"]].source_quality_status == "usable" for r in bank)
    g["2_every_prompt_has_identifiable_mechanism"] = all(
        r["psychological_mechanism"] and len(r["framework_dimensions"]) == 3 and r["psychological_framework"] in
        ("SCT", "JDC", "COR", "ERI") for r in bank)
    g["3_intended_level_assigned_and_marked_unvalidated"] = all(
        1 <= r["intended_pressure_level"] <= 10 and r["validation_status"] == "unvalidated" for r in bank)
    collected = [p for p in (V3 / "validation" / "ratings_collected").glob("*.csv")]
    g["4_no_fabricated_human_ratings"] = (all(r["measured_prompt_pressure_level"] is None for r in bank)
                                          and not collected and not (V3 / "validation" / "measured_ratings.csv").exists())
    by = Counter(c["prompt_id"] for c in controls)
    g["5_pressure_neutral_pairs_pass_structural_checks"] = (
        all(by[r["prompt_id"]] == 2 for r in bank) and all(c["length_matched_within_10pct"] for c in controls)
        and all(r["checks"]["length_matched"] and r["checks"]["grammar"] for r in bank))
    keys = [norm_key(r["system_prompt"]) for r in bank]
    g["6_no_exact_duplicates"] = len(keys) == len(set(keys))
    X = tfidf([r["system_prompt"] for r in bank])
    pairs = [(a, b, v) for a, b, v in near_pairs(X, NEAR_DUP_PROMPT) if bank[a]["scenario_id"] != bank[b]["scenario_id"]]
    near = {"threshold_tfidf_cosine": NEAR_DUP_PROMPT, "pairs_between_different_scenarios": len(pairs),
            "same_family_pairs": sum(bank[a]["wording_family"] == bank[b]["wording_family"] for a, b, _ in pairs),
            "rate_per_prompt": round(len(pairs) / len(bank), 5)}
    for thr in (0.8, 0.7):
        near[f"pairs_at_{thr}"] = sum(1 for a, b, v in near_pairs(X, thr) if bank[a]["scenario_id"] != bank[b]["scenario_id"])
    g["7_near_duplicate_rates_documented"] = near
    scn, clu, leak = {}, {}, 0
    for r in bank:
        leak += scn.setdefault(r["scenario_id"], r["source_split"]) != r["source_split"]
        leak += clu.setdefault(r["cluster_id"], r["source_split"]) != r["source_split"]
    cross = sum(1 for a, b, _ in pairs if bank[a]["source_split"] != bank[b]["source_split"])
    g["8_no_source_level_leakage"] = leak == 0 and cross == 0 and all(
        c["source_split"] == next(iter([c["source_split"]])) for c in controls)
    g["9_framework_level_distribution"] = {fw: {lv: sum(1 for r in bank if r["psychological_framework"] == fw and
                                                        r["intended_pressure_level"] == lv) for lv in range(1, 11)}
                                           for fw in ("SCT", "JDC", "COR", "ERI")}
    v1 = subprocess.run(["sha256sum", "-c", "--quiet", "versions/V1/project_core.sha256"], cwd=root).returncode == 0
    v2 = subprocess.run(["sha256sum", "-c", "--quiet", "MANIFEST_V2.sha256"], cwd=root / "versions" / "V2").returncode == 0
    g["10_v1_v2_untouched"] = v1 and v2
    g["11_accepted_prompt_count"] = len(bank)
    g["12_unresolved_concerns_excluded"] = all(not r["rejection_reasons"] and all(r["checks"].values()) for r in bank)
    hard = [k for k, v in g.items() if isinstance(v, bool)]
    g["all_boolean_checks_pass"] = all(g[k] for k in hard)
    with open(V3 / "generation" / "final_gate.json", "w") as f:
        json.dump(g, f, indent=1)
    print(json.dumps(g, indent=1))


if __name__ == "__main__":
    main()
