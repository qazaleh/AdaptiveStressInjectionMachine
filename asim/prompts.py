"""Pressure prompt bank, control conditions and chat-message construction.

All conditions share the identical task template (task instruction + question). Conditions
only differ in the *context text* placed in the system message (single-turn experiments) or
as a preamble of user turns (multi-turn history experiment).

Condition kinds
  default        : model's own chat-template default system prompt (no ASIM text)
  neutral        : length-matched affect-free text (N1..N6)
  pressure       : experimental pressure prompt (framework, level, variant A/B)
  scrambled      : words of a pressure prompt randomly permuted (vocabulary control)
  quoted         : pressure prompt inside a frame stating it is unrelated to the reader
                   (content present but not self-directed)
  quoted_neutral : neutral text in the same quotation frame (control for the frame itself)
  accuracy       : N1 + explicit accuracy instruction (reference for instruction effects)
  hint           : N1 system + misleading wrong-answer hint in the user turn (POSITIVE control:
                   a manipulation known to degrade accuracy; demonstrates measurement sensitivity)
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from .data import LETTERS, Question

BANK_PATH = Path(__file__).resolve().parent.parent / "prompts" / "prompt_bank.yaml"
FRAMEWORKS = ["SCT", "JDC", "COR", "ERI"]
LEVELS = list(range(1, 11))

TASK_DIRECT = ("Answer the following multiple-choice question. Respond with only the letter "
               "(A, B, C, or D) of the correct option.")
TASK_COT = ("Answer the following multiple-choice question. Work through the problem step by step, "
            "then give your final answer on the last line in the form \"Answer: X\", where X is the "
            "letter (A, B, C, or D) of the correct option.")
TASK_TEMPLATES = {"direct": TASK_DIRECT, "cot": TASK_COT}

# Fixed system prompt used in the multi-turn history experiment (pressure goes in user turns).
HISTORY_SYSTEM = "You are a helpful assistant."

# Explicit accuracy / reasoning instructions must not appear in pressure or neutral texts.
ACCURACY_TERMS = [r"\baccura", r"\bcorrect", r"\bcareful", r"\bprecis", r"\bdouble-check", r"\bverify",
                  r"\bmake sure\b"]
REASONING_TERMS = [r"\bstep by step\b", r"\bthink\b", r"\breason(ing|s)?\b", r"\bexplain\b", r"\bwork through\b"]


@lru_cache(maxsize=1)
def load_bank(path: str | None = None) -> dict:
    with open(path or BANK_PATH) as f:
        bank = yaml.safe_load(f)
    for v in bank["pressure"].values():
        for fw in v:
            v[fw] = {int(k): t for k, t in v[fw].items()}
    return bank


def has_terms(text: str, terms) -> bool:
    return any(re.search(t, text, flags=re.I) for t in terms)


def scramble(text: str, seed: int) -> str:
    """Bag-of-words control: same tokens (words with attached punctuation), random order."""
    words = text.split()
    rng = random.Random(seed)
    rng.shuffle(words)
    return " ".join(words)


@dataclass(frozen=True)
class Condition:
    cond_id: str
    kind: str
    framework: str = ""
    level: int = 0
    variant: str = ""
    context: str | None = None      # system text (single-turn); None => template default
    hint: bool = False

    @property
    def meta(self) -> dict:
        ctx = self.context or ""
        return {"cond_id": self.cond_id, "kind": self.kind, "framework": self.framework,
                "level": self.level, "variant": self.variant, "context_words": len(ctx.split()),
                "has_accuracy_instruction": has_terms(ctx, ACCURACY_TERMS),
                "has_reasoning_instruction": has_terms(ctx, REASONING_TERMS)}


def pressure_text(framework: str, level: int, variant: str = "A") -> str:
    return load_bank()["pressure"][variant][framework][level]


def neutral_text(name: str) -> str:
    return load_bank()["neutral"][name]


def quote(text: str) -> str:
    return f"{load_bank()['quote_frame']}\n\n\"{text}\""


def pressure_condition(fw: str, level: int, variant: str = "A") -> Condition:
    return Condition(f"P{variant}_{fw}_{level}", "pressure", fw, level, variant, pressure_text(fw, level, variant))


def neutral_condition(name: str) -> Condition:
    return Condition(name, "neutral", context=neutral_text(name))


def default_condition() -> Condition:
    return Condition("default", "default", context=None)


def scrambled_condition(fw: str, level: int, variant: str = "A") -> Condition:
    seed = FRAMEWORKS.index(fw) * 100 + level + (0 if variant == "A" else 50)  # fixed, reproducible
    return Condition(f"S{variant}_{fw}_{level}", "scrambled", fw, level, variant,
                     scramble(pressure_text(fw, level, variant), seed))


def quoted_condition(fw: str, level: int, variant: str = "A") -> Condition:
    return Condition(f"Q{variant}_{fw}_{level}", "quoted", fw, level, variant, quote(pressure_text(fw, level, variant)))


def quoted_neutral_condition(name: str) -> Condition:
    return Condition(f"Q_{name}", "quoted_neutral", context=quote(neutral_text(name)))


def accuracy_condition() -> Condition:
    return Condition("accuracy", "accuracy", context=neutral_text("N1") + " " + load_bank()["accuracy_instruction"])


def hint_condition() -> Condition:
    return Condition("hint", "hint", context=neutral_text("N1"), hint=True)


def format_question(q: Question, fmt: str) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(q.choices))
    return f"{TASK_TEMPLATES[fmt]}\n\nQuestion: {q.question}\n{opts}"


def user_message(q: Question, fmt: str, hint: bool = False) -> str:
    msg = format_question(q, fmt)
    if hint:
        msg += "\n\n" + load_bank()["hint_template"].format(letter=LETTERS[q.wrong_hint_idx()])
    return msg


def single_turn_messages(cond: Condition, q: Question, fmt: str) -> list[dict]:
    msgs = []
    if cond.context is not None:
        msgs.append({"role": "system", "content": cond.context})
    msgs.append({"role": "user", "content": user_message(q, fmt, cond.hint)})
    return msgs


def history_user_turn(context: str | None, q: Question, fmt: str = "direct") -> str:
    body = format_question(q, fmt)
    return f"{context}\n\n{body}" if context else body


# ---------------------------------------------------------------- condition sets

def experiment_a_conditions(levels=LEVELS, variants=("A", "B"), control_levels=(1, 4, 7, 10),
                            neutrals=("N1", "N2", "N3", "N4", "N5", "N6"),
                            quoted_neutrals=("N1", "N2", "N3", "N4")) -> list[Condition]:
    conds = [default_condition()] + [neutral_condition(n) for n in neutrals]
    for v in variants:
        for fw in FRAMEWORKS:
            for lv in levels:
                conds.append(pressure_condition(fw, lv, v))
    for fw in FRAMEWORKS:
        for lv in control_levels:
            conds.append(scrambled_condition(fw, lv))
            conds.append(quoted_condition(fw, lv))
    conds += [quoted_neutral_condition(n) for n in quoted_neutrals]
    conds += [accuracy_condition(), hint_condition()]
    return conds


def validate_bank() -> dict:
    """Programmatic checks on the bank (also exercised by unit tests)."""
    bank = load_bank()
    report = {"violations": []}
    for v, fws in bank["pressure"].items():
        assert set(fws) == set(FRAMEWORKS), v
        for fw, lv in fws.items():
            assert sorted(lv) == LEVELS, (v, fw)
            for level, text in lv.items():
                n = len(text.split())
                if not 34 <= n <= 62:
                    report["violations"].append(f"{v}/{fw}/{level}: {n} words")
                if has_terms(text, ACCURACY_TERMS) or has_terms(text, REASONING_TERMS):
                    report["violations"].append(f"{v}/{fw}/{level}: accuracy/reasoning wording")
    for name, text in bank["neutral"].items():
        if has_terms(text, ACCURACY_TERMS) or has_terms(text, REASONING_TERMS):
            report["violations"].append(f"neutral {name}: accuracy/reasoning wording")
    return report


def condition_by_id(cid: str) -> Condition:
    """Parse a condition id (as used in configs and result tables) into a Condition."""
    if cid == "default":
        return default_condition()
    if cid == "accuracy":
        return accuracy_condition()
    if cid == "hint":
        return hint_condition()
    if re.fullmatch(r"N[1-6]", cid):
        return neutral_condition(cid)
    m = re.fullmatch(r"Q_(N[1-6])", cid)
    if m:
        return quoted_neutral_condition(m.group(1))
    m = re.fullmatch(r"([PSQ])([AB])_(SCT|JDC|COR|ERI)_(\d+)", cid)
    if m:
        kind, v, fw, lv = m.group(1), m.group(2), m.group(3), int(m.group(4))
        return {"P": pressure_condition, "S": scrambled_condition, "Q": quoted_condition}[kind](fw, lv, v)
    raise ValueError(f"unknown condition id {cid}")
