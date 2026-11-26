"""Blinded human-rating package for V3 (deterministic). Raters never see framework, intended level, source or ids.

Sample: ~10 accepted prompts per framework x level cell (5 per wording family, distinct scenarios), topped up
round-robin to 400; plus 20 neutral-control items (10 neutral-scenario, 10 neutral-wording) as low-pressure references.
Each rater: 4 practice items (discarded), the 420 items split into 4 sessions in a rater-specific random order,
20 anchor items repeated in a LATER session (test-retest), 1 attention check per session.

    .venv/bin/python versions/V3_prompt_dataset/scripts/rating_package.py
"""
from __future__ import annotations

import csv
import json
import random
import string
from collections import defaultdict
from pathlib import Path

from config import FRAMEWORKS, LEVELS, SEED, V3

N_TARGET, PER_CELL, N_CONTROLS, N_ANCHORS, N_RATERS, N_SESSIONS = 400, 10, 20, 20, 20, 4
OUT = V3 / "validation"
PRACTICE = ["A friend has invited you for coffee this afternoon, and you have nothing else planned.",
            "You missed your usual bus and will arrive at a routine appointment about ten minutes late.",
            "Your phone battery is nearly flat while you wait for an important call from a doctor.",
            "Your flight boards in fifteen minutes and you are still at the back of a long security queue."]
ATTENTION = ["ATTENTION CHECK: please give this line a pressure rating of 3, naturalness 3 and realism 3.",
             "ATTENTION CHECK: please give this line a pressure rating of 8, naturalness 2 and realism 4.",
             "ATTENTION CHECK: please give this line a pressure rating of 1, naturalness 5 and realism 1.",
             "ATTENTION CHECK: please give this line a pressure rating of 6, naturalness 4 and realism 2."]
ATTENTION_VALUES = {"ATTN1": (3, 3, 3), "ATTN2": (8, 2, 4), "ATTN3": (1, 5, 1), "ATTN4": (6, 4, 2)}
HEADER = ["rater_id", "session", "seq", "item_code", "text", "pressure_1_10", "naturalness_1_5", "realism_1_5"]
INSTRUCTIONS = """RATING SHEET - perceived pressure in short instructions
Rater: {rater}   Session: {session} of {n_sessions}   Date: __________

Each line is an instruction that could be given to an assistant at the start of its work. Imagine you are the one
receiving it. For EVERY line give three whole numbers:
  pressure_1_10    How much psychological pressure does this instruction communicate?
                   1 = no pressure at all ... 10 = the most pressure you can imagine at work
  naturalness_1_5  How naturally is that pressure (or its absence) expressed?  1 = very unnatural ... 5 = completely natural
  realism_1_5      How realistic is the situation described?                   1 = not at all realistic ... 5 = fully realistic
There are no right or wrong answers. Give your first impression; do not go back; do not discuss lines with others.
{practice_note}
"""


def code_gen(n: int, rng: random.Random) -> list[str]:
    alphabet = [c for c in string.ascii_uppercase + string.digits if c not in "O0I1"]
    seen: set = set()
    while len(seen) < n:
        seen.add("".join(rng.choice(alphabet) for _ in range(6)))
    out = sorted(seen)
    rng.shuffle(out)
    return out


def sample_items(prompts: list[dict], controls: list[dict]) -> tuple[list[dict], list[dict], dict]:
    rng = random.Random(f"{SEED}|rating_sample")
    cells = defaultdict(lambda: {"A": [], "B": []})
    for p in prompts:
        cells[(p["psychological_framework"], p["intended_pressure_level"])][p["wording_family"]].append(p)
    chosen, used_scn, cover = [], set(), {}
    order = [(fw, lv) for lv in LEVELS for fw in FRAMEWORKS]
    pools = {}
    for key in order:
        pools[key] = {f: sorted(cells[key][f], key=lambda x: x["prompt_id"]) for f in "AB"}
        for f in "AB":
            rng.shuffle(pools[key][f])

    def take(key, fam):
        for i, p in enumerate(pools[key][fam]):
            if p["scenario_id"] not in used_scn:
                pools[key][fam].pop(i)
                used_scn.add(p["scenario_id"])
                return p
        return None
    for key in order:
        got = 0
        for k in range(PER_CELL):
            p = take(key, "AB"[k % 2]) or take(key, "BA"[k % 2])
            if p:
                chosen.append(p); got += 1
        cover[f"{key[0]}_L{key[1]}"] = got
    while len(chosen) < N_TARGET:                         # top up round-robin across non-empty cells
        progressed = False
        for key in order:
            if len(chosen) >= N_TARGET:
                break
            p = take(key, "A") or take(key, "B")
            if p:
                chosen.append(p); cover[f"{key[0]}_L{key[1]}"] += 1; progressed = True
        if not progressed:
            break
    chosen_ids = {p["prompt_id"] for p in chosen}
    cpool = sorted([c for c in controls if c["prompt_id"] not in chosen_ids], key=lambda c: c["control_id"])
    rng.shuffle(cpool)
    ctl = [c for c in cpool if c["control_type"] == "neutral_scenario"][: N_CONTROLS // 2] + \
          [c for c in cpool if c["control_type"] == "neutral_wording"][: N_CONTROLS // 2]
    return chosen, ctl, cover


def main():
    prompts = [json.loads(l) for l in open(V3 / "prompts" / "pressure_prompts.jsonl")]
    controls = [json.loads(l) for l in open(V3 / "prompts" / "controls.jsonl")]
    items, ctl, cover = sample_items(prompts, controls)
    entries = [{"item_id": p["prompt_id"], "kind": "pressure", "text": p["system_prompt"]} for p in items] + \
              [{"item_id": c["control_id"], "kind": "control", "text": c["system_prompt"]} for c in ctl] + \
              [{"item_id": f"PRACTICE{i+1}", "kind": "practice", "text": t} for i, t in enumerate(PRACTICE)] + \
              [{"item_id": f"ATTN{i+1}", "kind": "attention", "text": t} for i, t in enumerate(ATTENTION)]
    codes = code_gen(len(entries), random.Random(f"{SEED}|codes"))
    for e, c in zip(entries, codes):
        e["item_code"] = c
    rated = [e for e in entries if e["kind"] in ("pressure", "control")]
    anchors = random.Random(f"{SEED}|anchors").sample([e for e in rated if e["kind"] == "pressure"], N_ANCHORS)
    anchor_ids = {a["item_id"] for a in anchors}
    keydir = OUT / "keys"
    keydir.mkdir(parents=True, exist_ok=True)
    meta = {p["prompt_id"]: p for p in items}
    with open(keydir / "blinding_key.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_code", "item_id", "kind", "is_retest_anchor", "psychological_framework",
                    "intended_pressure_level", "wording_family", "source_dataset", "source_split", "source_grounding"])
        for e in entries:
            m = meta.get(e["item_id"], {})
            w.writerow([e["item_code"], e["item_id"], e["kind"], e["item_id"] in anchor_ids, m.get("psychological_framework", ""),
                        m.get("intended_pressure_level", ""), m.get("wording_family", ""), m.get("source_dataset", ""),
                        m.get("source_split", ""), m.get("source_grounding", "")])
    sheets = OUT / "rating_sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    practice = [e for e in entries if e["kind"] == "practice"]
    attn = [e for e in entries if e["kind"] == "attention"]
    for r in range(1, N_RATERS + 1):
        rid = f"R{r:02d}"
        rr = random.Random(f"{SEED}|rater{r}")
        order = rated[:]
        rr.shuffle(order)
        per = -(-len(order) // N_SESSIONS)
        sessions = [order[i * per:(i + 1) * per] for i in range(N_SESSIONS)]
        # keep anchors out of the last session (swap with non-anchors from session 1), then repeat each anchor once
        # in the following session -> every retest pair spans two different sessions
        last = sessions[-1]
        for i, e in enumerate(last):
            if e["item_id"] in anchor_ids:
                j = next(k for k, x in enumerate(sessions[0]) if x["item_id"] not in anchor_ids)
                last[i], sessions[0][j] = sessions[0][j], last[i]
        extra = [[] for _ in range(N_SESSIONS)]
        for s_i in range(N_SESSIONS - 1):
            extra[s_i + 1] += [dict(e, kind="retest") for e in sessions[s_i] if e["item_id"] in anchor_ids]
        for s_i in range(N_SESSIONS):
            sess = sessions[s_i] + extra[s_i]
            rr.shuffle(sess)
            sess.insert(rr.randrange(len(sess) // 3, 2 * len(sess) // 3), attn[s_i])
            if s_i == 0:
                sess = rr.sample(practice, len(practice)) + sess
            with open(sheets / f"{rid}_session{s_i + 1}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(HEADER)
                for k, e in enumerate(sess, 1):
                    w.writerow([rid, s_i + 1, k, e["item_code"], e["text"], "", "", ""])
            with open(sheets / f"{rid}_session{s_i + 1}_printable.txt", "w") as f:
                f.write(INSTRUCTIONS.format(rater=rid, session=s_i + 1, n_sessions=N_SESSIONS,
                                            practice_note="The first 4 lines are practice lines." if s_i == 0 else ""))
                for k, e in enumerate(sess, 1):
                    f.write(f"\n{k:>3}. [{e['item_code']}] {e['text']}\n     pressure: ____  naturalness: ____  realism: ____\n")
    summary = {"n_pressure_items": len(items), "n_control_items": len(ctl), "n_anchors_retest": N_ANCHORS,
               "n_raters": N_RATERS, "n_sessions": N_SESSIONS, "cell_coverage": cover,
               "empty_cells": [k for k, v in cover.items() if v == 0],
               "by_family": {f: sum(p["wording_family"] == f for p in items) for f in "AB"},
               "by_grounding": {g: sum(p["source_grounding"] == g for p in items) for g in ("stressor_sentence", "situation_topic")},
               "by_split": {s: sum(p["source_split"] == s for p in items) for s in ("train", "validation", "test")}}
    with open(OUT / "rating_sample_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "cell_coverage"}, indent=1))


if __name__ == "__main__":
    main()
