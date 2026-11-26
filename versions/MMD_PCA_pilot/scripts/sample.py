"""Select 200 matched scenarios (1 pressure prompt + its 2 neutral controls each = 600 texts).

- Only test-ready prompts (labeled VALID, usable controls).
- Each scenario keeps its existing V3 split; a scenario contributes exactly one prompt (all three texts of a
  triplet are in the same split, and no scenario appears twice).
- Within each split, scenarios are drawn round-robin across llm_pressure_score bins (1-3, 4-6, 7-10) so held-out
  intensity has spread; the prompt per scenario and the order are seeded.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import defaultdict

import pconfig as P


def load(p):
    with open(p) as f:
        return [json.loads(line) for line in f]


def bin_of(score):
    for i, (lo, hi) in enumerate(P.INTENSITY_BINS):
        if lo <= score <= hi:
            return i
    raise ValueError(score)


def select():
    tr = load(P.TEST_READY)
    ctl = {c["control_id"]: c for c in load(P.CONTROLS)}
    rows = []
    for split, n in P.SCENARIOS_PER_SPLIT.items():
        rng = random.Random(f"{P.SEED}|{split}")
        by_scn = defaultdict(list)
        for r in tr:
            if r["source_split"] == split:
                by_scn[r["scenario_id"]].append(r)
        chosen = {}
        for scn in sorted(by_scn):
            cands = sorted(by_scn[scn], key=lambda r: r["prompt_id"])
            chosen[scn] = rng.choice(cands)
        bins = defaultdict(list)
        for scn in sorted(chosen):
            bins[bin_of(chosen[scn]["llm_pressure_score"])].append(chosen[scn])
        for b in bins.values():
            rng.shuffle(b)
        picked, i = [], 0
        while len(picked) < n and any(bins.values()):
            b = i % len(P.INTENSITY_BINS)
            if bins[b]:
                picked.append(bins[b].pop())
            i += 1
        if len(picked) < n:
            sys.exit(f"not enough scenarios in {split}: {len(picked)} < {n}")
        for r in picked:
            base = {"scenario_id": r["scenario_id"], "cluster_id": r["cluster_id"], "split": split,
                    "prompt_id": r["prompt_id"], "framework": r["psychological_framework"],
                    "intended_level": r["intended_pressure_level"], "family": r["wording_family"],
                    "source_dataset": r["source_dataset"]}
            rows.append({**base, "kind": "pressure", "text_id": r["prompt_id"], "label": 1,
                         "llm_score": r["llm_pressure_score"], "text": r["system_prompt"]})
            for cid, kind in ((r["neutral_scenario_control_id"], "neutral_scenario"),
                              (r["neutral_wording_control_id"], "neutral_wording")):
                c = ctl[cid]
                assert c["prompt_id"] == r["prompt_id"] and c["control_type"] == kind
                rows.append({**base, "kind": kind, "text_id": cid, "label": 0,
                             "llm_score": c["llm_pressure_score"], "text": c["system_prompt"]})
    for i, r in enumerate(rows):
        r["item_idx"] = i
    return rows


def main():
    rows = select()
    P.RES.mkdir(parents=True, exist_ok=True)
    cols = ["item_idx", "text_id", "kind", "label", "split", "scenario_id", "cluster_id", "prompt_id", "framework",
            "intended_level", "llm_score", "family", "source_dataset", "text"]
    with open(P.SAMPLE_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} texts to {P.SAMPLE_CSV}")


if __name__ == "__main__":
    main()
