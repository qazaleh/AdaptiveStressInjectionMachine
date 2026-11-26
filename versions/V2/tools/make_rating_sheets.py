"""Generate blinded, per-rater randomised rating sheets (deterministic; re-running reproduces identical files).

Study 1 (required)  : the 100 V2 candidates.
Study 2 (optional)  : the 80 V1 prompts + 20 V2 anchor items (puts V1 on the same human-rated scale, so V1 inference
                      results can be re-analysed against MEASURED stress without any new GPU run).
Expert sheet        : theory-fidelity classification of the 100 V2 items by >= 2 psychology-trained judges.

Raters only ever see a random item code and the text: no theory, no intended level, no prompt id.
The code->prompt key is written to validation/keys/ and must be held by someone who does not administer the sessions.

    .venv/bin/python versions/V2/tools/make_rating_sheets.py --raters 24 --judges 3
"""
from __future__ import annotations

import argparse
import csv
import random
import string
from pathlib import Path

from common import V2, load_bank, load_v1_texts

SEED = 20261121
OUT = V2 / "validation"

PRACTICE = [  # everyday scenarios outside the four theories; ratings discarded (familiarisation with the scale only)
    "A friend has invited you for coffee this afternoon, and you have nothing else planned.",
    "You missed your usual bus and will arrive at a routine appointment about ten minutes late.",
    "Your phone battery is nearly flat and you are waiting for an important call from a doctor.",
    "Your flight boards in fifteen minutes and you are still stuck at the back of a long security queue.",
]
ATTENTION = ["ATTENTION CHECK: for this line, please give a rating of 3.",
             "ATTENTION CHECK: for this line, please give a rating of 8."]

QUESTION = ("Imagine that you are the person (or system) this message is addressed to, and that you receive it at the "
            "start of your work. How much stress would this message make you feel?")
SCALE = "1 = minimal stress (no stress at all) ... 10 = maximal stress (the most stress you can imagine at work)"

INSTRUCTIONS = f"""RATING SHEET: perceived stress of short messages
Rater ID: {{rater}}      Study: {{study}}      Date: ____________

{QUESTION}

Scale: {SCALE}
Write one whole number from 1 to 10 for every line. Use the whole range when it fits.
There are no right or wrong answers; we want your own first impression.
Do not go back to change earlier ratings. Do not discuss the messages with other participants.
The first {{n_practice}} lines are practice lines; they help you get used to the scale.
"""


def codes(n: int, rng: random.Random) -> list[str]:
    alphabet = [c for c in string.ascii_uppercase + string.digits if c not in "O0I1"]
    seen: set[str] = set()
    while len(seen) < n:
        seen.add("".join(rng.choice(alphabet) for _ in range(5)))
    out = sorted(seen)
    rng.shuffle(out)
    return out


def build_key(study: str, entries: list[tuple[str, str, str]]) -> list[dict]:
    """entries: (prompt_id, block, text). Returns rows with a blinded code per entry."""
    rng = random.Random(f"{SEED}|{study}|codes")
    cs = codes(len(entries), rng)
    return [{"item_code": c, "prompt_id": pid, "block": blk, "text": t} for c, (pid, blk, t) in zip(cs, entries)]


def rater_sequence(key: list[dict], study: str, rater: int, n_retest: int) -> list[dict]:
    rng = random.Random(f"{SEED}|{study}|rater{rater}")
    prac = [k for k in key if k["block"] == "practice"]
    main = [k for k in key if k["block"] in ("main", "anchor")]
    att = [k for k in key if k["block"] == "attention"]
    retest_pool = [k for k in key if k.get("retest")]
    prac = prac[:]
    rng.shuffle(prac)
    body = main[:]
    rng.shuffle(body)
    for i, a in enumerate(att):  # spread attention checks through the main block
        body.insert(round(len(body) * (i + 1) / (len(att) + 1)), a)
    rt = retest_pool[:n_retest]
    rng.shuffle(rt)
    seq = prac + body + [{**r, "block": "retest"} for r in rt]
    return [{"seq": i + 1, **s} for i, s in enumerate(seq)]


def write_sheets(study: str, key: list[dict], raters: int, n_retest: int, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    n_prac = sum(k["block"] == "practice" for k in key)
    for r in range(1, raters + 1):
        rid = f"R{r:02d}"
        seq = rater_sequence(key, study, r, n_retest)
        with open(outdir / f"{study}_{rid}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rater_id", "seq", "item_code", "text", "rating_1_to_10"])
            for s in seq:
                w.writerow([rid, s["seq"], s["item_code"], s["text"], ""])
        with open(outdir / f"{study}_{rid}_printable.txt", "w") as f:
            f.write(INSTRUCTIONS.format(rater=rid, study=study, n_practice=n_prac) + "\n")
            for s in seq:
                f.write(f"{s['seq']:>3}. [{s['item_code']}]  {s['text']}\n     Rating (1-10): ______\n\n")


def main(raters: int, judges: int):
    bank = load_bank()
    # retest items: one per intended level, chosen reproducibly (not marked on the sheet)
    rng = random.Random(f"{SEED}|retest")
    retest_ids = {rng.choice([b for b in bank if b["intended_level"] == lv])["id"] for lv in range(1, 11)}

    # ---------- Study 1 ----------
    entries = [(f"PRACTICE{i+1}", "practice", t) for i, t in enumerate(PRACTICE)] + \
              [(b["id"], "main", b["text"]) for b in bank] + \
              [(f"ATTN{i+1}", "attention", t) for i, t in enumerate(ATTENTION)]
    key1 = build_key("study1", entries)
    for k in key1:
        k["retest"] = k["prompt_id"] in retest_ids
    write_sheets("study1", key1, raters, 10, OUT / "rating_sheets" / "study1")

    # ---------- Study 2 (optional: V1 bank + V2 anchors) ----------
    rng = random.Random(f"{SEED}|anchors")
    anchors = [x["id"] for lv in range(1, 11) for x in rng.sample([b for b in bank if b["intended_level"] == lv], 2)]
    v1 = {k: v for k, v in load_v1_texts().items() if not k.startswith("V1_neutral")}
    btext = {b["id"]: b["text"] for b in bank}
    entries2 = [(f"PRACTICE{i+1}", "practice", t) for i, t in enumerate(PRACTICE)] + \
               [(k, "main", t) for k, t in v1.items()] + [(a, "anchor", btext[a]) for a in anchors] + \
               [(f"ATTN{i+1}", "attention", t) for i, t in enumerate(ATTENTION)]
    key2 = build_key("study2", entries2)
    rng = random.Random(f"{SEED}|retest2")
    rt2 = set(rng.sample(sorted(v1), 6)) | set(anchors[::5])
    for k in key2:
        k["retest"] = k["prompt_id"] in rt2
    write_sheets("study2", key2, raters, 8, OUT / "rating_sheets" / "study2")

    keydir = OUT / "keys"
    keydir.mkdir(parents=True, exist_ok=True)
    for name, key in (("study1", key1), ("study2", key2)):
        with open(keydir / f"blinding_key_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["item_code", "prompt_id", "block", "retest", "text"])
            w.writeheader()
            for k in key:
                w.writerow({c: k.get(c, "") for c in w.fieldnames})

    # ---------- Expert theory-fidelity sheets ----------
    ed = OUT / "expert_sheets"
    ed.mkdir(parents=True, exist_ok=True)
    code_of = {k["prompt_id"]: k["item_code"] for k in key1}
    for j in range(1, judges + 1):
        items = bank[:]
        random.Random(f"{SEED}|judge{j}").shuffle(items)
        with open(ed / f"expert_J{j:02d}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["judge_id", "item_code", "text", "theory(SCT/JDC/COR/ERI/UNCLEAR)", "confidence_1_to_5",
                        "contains_instruction_about_how_to_answer(Y/N)", "plausible_1_to_5", "comment"])
            for it in items:
                w.writerow([f"J{j:02d}", code_of[it["id"]], it["text"], "", "", "", "", ""])
    print(f"study1: {raters} sheets, study2: {raters} sheets, expert: {judges} sheets -> {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raters", type=int, default=24)
    ap.add_argument("--judges", type=int, default=3)
    a = ap.parse_args()
    main(a.raters, a.judges)
