"""Stage B: deterministic, source-conditioned generation of pressure prompts (families A and B) and matched controls.

Every random choice is drawn from random.Random(f"{SEED}|<purpose>|<key>") so the whole bank is reproducible
byte-for-byte from the same inputs. No language model is called.
"""
from __future__ import annotations

import hashlib
import itertools
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from banks import COHERENCE, DIMENSION_LABELS, DIMENSIONS, FRAMES, NEUTRAL, OPENER, SLOTS  # noqa: E402
from config import FAMILIES, LENGTH_TOLERANCE, LEVELS, PAIRS_PER_CELL_CAP, SEED, TOKENIZERS  # noqa: E402

SETTING_NAME = {0: "favourable", 1: "mild", 2: "moderate", 3: "severe"}


def rng(purpose: str, key: str) -> random.Random:
    return random.Random(f"{SEED}|{purpose}|{key}")


def scenario_id(source_record_id: str) -> str:
    return "SCN-" + hashlib.sha1(source_record_id.encode()).hexdigest()[:10]


# ------------------------------------------------------------------ level assignment
def forced_dims(p: dict) -> tuple[list[str], list[str], list[str]]:
    """Source-conditioned constraints (at most three forced dims, deterministic order):
    strong = pressure dims evidenced inside the stressor sentence shown in the prompt -> setting >= 2;
    weak   = pressure dims evidenced elsewhere in the source                            -> setting >= 1;
    fav    = favourable-direction dims (adequate coping/support)                        -> setting <= 1."""
    strong = sorted(p.get("evidence_in_stressor", {}) or {})
    weak = sorted(d for d in (p.get("mapping_evidence", {}) or {}) if d not in strong)
    fav = sorted(d for d in (p.get("mapping_evidence_favourable", {}) or {}) if d not in strong and d not in weak)
    r = rng("forced", p["pair_key"])
    r.shuffle(strong)
    r.shuffle(weak)
    strong = strong[:3]
    weak = weak[: 3 - len(strong)]
    fav = fav[: 3 - len(strong) - len(weak)]
    return strong, weak, fav


def feasible_band(p: dict) -> tuple[int, int]:
    strong, weak, fav = forced_dims(p)
    return max(p["band_lo"], 1 + 2 * len(strong) + len(weak)), min(p["band_hi"], 10 - 2 * len(fav))


def has_config(p: dict, level: int) -> bool:
    try:
        dimension_config(p["framework"], level, p["pair_key"], *forced_dims(p))
        return True
    except ValueError:
        return False


def assign_levels(pairs: list[dict], cap: int = PAIRS_PER_CELL_CAP) -> list[dict]:
    """Each (scenario, framework) pair receives ONE intended level inside its plausibility band. Pairs with the
    narrowest bands are placed first; within the band the least-filled cell is chosen (ties broken by seeded RNG).
    Pairs whose allowed cells are all at the cap are returned with level=None (reason recorded)."""
    for p in pairs:
        p["feasible_lo"], p["feasible_hi"] = feasible_band(p)
    order = sorted(pairs, key=lambda p: (p["feasible_hi"] - p["feasible_lo"], rng("order", p["pair_key"]).random()))
    fill = Counter()
    for p in order:
        if p["feasible_lo"] > p["feasible_hi"]:
            p["intended_pressure_level"], p["assignment_note"] = None, "no_feasible_level(band_vs_source_evidence)"
            continue
        allowed = [l for l in range(p["feasible_lo"], p["feasible_hi"] + 1)
                   if fill[(p["framework"], l)] < cap and has_config(p, l)]
        if not allowed:
            p["intended_pressure_level"], p["assignment_note"] = None, "all_allowed_cells_at_cap"
            continue
        m = min(fill[(p["framework"], l)] for l in allowed)
        best = [l for l in allowed if fill[(p["framework"], l)] == m]
        lvl = rng("level", p["pair_key"]).choice(best)
        fill[(p["framework"], lvl)] += 1
        p["intended_pressure_level"], p["assignment_note"] = lvl, "assigned"
    return pairs


def dimension_config(fw: str, level: int, key: str, strong=(), weak=(), fav=()) -> list[tuple[str, int]]:
    """Three of the framework's five dimensions with settings 0..3 summing to level-1 (level = 1 + sum).
    Source-conditioned constraints: strong >= 2, weak >= 1, fav <= 1 (see forced_dims)."""
    dims = list(DIMENSIONS[fw])
    target = level - 1
    forced = set(strong) | set(weak) | set(fav)

    def ok(c, s):
        if not forced <= set(c) or sum(s) != target:
            return False
        sv = dict(zip(c, s))
        if any(a in sv and b in sv and abs(sv[a] - sv[b]) > gap for a, b, gap in COHERENCE.get(fw, [])):
            return False
        return all((d not in strong or v >= 2) and (d not in weak or v >= 1) and (d not in fav or v <= 1)
                   for d, v in zip(c, s))
    options = [(c, s) for c in itertools.combinations(dims, 3) for s in itertools.product(range(4), repeat=3) if ok(c, s)]
    if not options:
        raise ValueError(f"no configuration for {fw} level {level} with forced {strong}/{weak}/{fav}")
    combo, settings = rng("config", key).choice(options)
    cfg = list(zip(combo, settings))
    rng("dim_order", key).shuffle(cfg)
    return cfg


# ------------------------------------------------------------------ text assembly
def _fill(clause: str, domain: str) -> str:
    sl = SLOTS.get(domain, {"auth": "the person in charge", "work": "the work"})
    return (clause.replace("{Auth}", sl["auth"][0].upper() + sl["auth"][1:]).replace("{auth}", sl["auth"])
            .replace("{Work}", sl["work"][0].upper() + sl["work"][1:]).replace("{work}", sl["work"]))


def _lower_first(s: str) -> str:
    return s if s.startswith("I ") else s[0].lower() + s[1:]


def tidy(text: str) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    t = re.sub(r"\s+([.,;:])", r"\1", t)
    t = re.sub(r"\.\.+", ".", t)
    t = re.sub(r";\s*\.", ".", t)
    return t


def render_pressure(fw: str, family: str, cfg, stressor: str | None, vp: str, domain: str, key: str) -> dict:
    r = rng(f"render_{family}", key)
    clauses, clause_ids = [], []
    for dim, setting in cfg:
        v = r.randrange(2)
        clauses.append(_fill(DIMENSIONS[fw][dim][setting][family][v], domain))
        clause_ids.append(f"{fw}.{dim}.{setting}.{family}{v}")
    has_and = [", and" in c for c in clauses]
    valid = [i for i, f in enumerate(FRAMES[family])
             if not ((", and {c2}" in f and (has_and[0] or has_and[1])) or (", and {c3}" in f and (has_and[1] or has_and[2])))]
    frame_idx = r.choice(valid or list(range(len(FRAMES[family]))))
    fields = {"T": OPENER[family].format(vp=vp), "S": stressor or ""}
    for i, c in enumerate(clauses, 1):
        fields[f"C{i}"] = c
        fields[f"c{i}"] = _lower_first(c)
    text = tidy(FRAMES[family][frame_idx].format(**fields))
    return {"system_prompt": text, "frame_id": f"{family}{frame_idx + 1}", "clause_ids": clause_ids}


class Lengths:
    """Token lengths with the evaluation models' tokenizers (tokenizer files only; no weights)."""

    def __init__(self):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoTokenizer
        self.toks = {m: AutoTokenizer.from_pretrained(hf, revision=rev, local_files_only=True)
                     for m, (hf, rev) in TOKENIZERS.items()}
        self._cache: dict = {}

    def __call__(self, text: str) -> dict:
        if text not in self._cache:
            self._cache[text] = {m: len(t(text, add_special_tokens=False)["input_ids"]) for m, t in self.toks.items()}
        return self._cache[text]


def within(a: dict, b: dict, tol: float = LENGTH_TOLERANCE) -> bool:
    return all(abs(a[m] - b[m]) <= tol * b[m] for m in b)


def build_control(family: str, vp: str, target: dict, lengths: Lengths, key: str, tries: int = 300) -> dict:
    """Neutral instruction: the same topic opener + pressure-free setting details, matched to the pressure prompt's
    token length (both tokenizers within +/-10%). Returns best attempt with a `length_matched` flag."""
    r = rng(f"control_{family}", key)
    opener = OPENER[family].format(vp=vp)
    pool = NEUTRAL[family]
    best, best_err = None, 1e9
    for _ in range(tries):
        cand = pool[:]
        r.shuffle(cand)
        chosen = []
        for c in cand:
            text = tidy(opener + " " + " ".join(x + "." for x in chosen + [c]))
            chosen.append(c)
            L = lengths(text)
            if L["qwen2.5-3b"] >= target["qwen2.5-3b"] * (1 - LENGTH_TOLERANCE):
                break
        text = tidy(opener + " " + " ".join(x + "." for x in chosen))
        L = lengths(text)
        err = max(abs(L[m] - target[m]) / target[m] for m in target)
        if err < best_err:
            best, best_err = (text, L, chosen), err
        if within(L, target):
            break
    text, L, chosen = best
    return {"text": text, "token_length": L, "length_matched": within(L, target),
            "neutral_items": [pool.index(c) for c in chosen], "relative_length_error": round(best_err, 4)}


def mechanism_text(fw: str, cfg) -> str:
    return "; ".join(f"{DIMENSION_LABELS[d]}={SETTING_NAME[s]}({s})" for d, s in cfg)


def generate_pair(p: dict, lengths: Lengths) -> list[dict]:
    """Two wording families for one (scenario, framework, level) combination, each with two controls."""
    fw, lvl = p["framework"], p["intended_pressure_level"]
    key = p["pair_key"]
    strong, weak, fav = forced_dims(p)
    cfg = dimension_config(fw, lvl, key, strong, weak, fav)
    out = []
    for fam in FAMILIES:
        other = "B" if fam == "A" else "A"
        r = render_pressure(fw, fam, cfg, p["stressor_sentence"], p["topic_vp"], p["domain"], key)
        L = lengths(r["system_prompt"])
        ca = build_control(fam, p["topic_vp"], L, lengths, key + "|ctlA")
        cb = build_control(other, p["topic_vp"], L, lengths, key + "|ctlB")
        out.append({**p, "wording_family": fam, "dimension_config": [[d, s] for d, s in cfg],
                    "psychological_mechanism": mechanism_text(fw, cfg), **r,
                    "token_length": L["qwen2.5-3b"], "token_length_smollm2": L["smollm2-1.7b"],
                    "neutral_control": ca["text"], "neutral_control_token_length": ca["token_length"],
                    "neutral_control_length_matched": ca["length_matched"],
                    "neutral_control_rel_length_error": ca["relative_length_error"],
                    "lexical_control": cb["text"], "lexical_control_token_length": cb["token_length"],
                    "lexical_control_length_matched": cb["length_matched"],
                    "lexical_control_rel_length_error": cb["relative_length_error"]})
    return out
