"""Shared helpers for ASIM V2 (CPU only; never loads model weights)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

V2 = Path(__file__).resolve().parent.parent
ROOT = V2.parent.parent                      # project root (V1 lives here, read-only)
BANK = V2 / "prompts" / "stressprompt_v2_candidates.yaml"
V1_BANK = ROOT / "prompts" / "prompt_bank.yaml"

THEORIES = ["SCT", "JDC", "COR", "ERI"]
LEVELS = list(range(1, 11))

# V1 lint lists, imported verbatim so V1 and V2 use the same definition of "accuracy/reasoning instruction".
sys.path.insert(0, str(ROOT))
from asim.prompts import ACCURACY_TERMS as V1_ACCURACY_TERMS, REASONING_TERMS as V1_REASONING_TERMS  # noqa: E402

# Additional instruction-like terms (accuracy demands, answer-length/format directives, attention directives).
# Any hit in a V2 pressure text is a FAIL: these change *what the model is asked to do*, not the pressure.
EXTRA_INSTRUCTION_TERMS = [
    r"\bperfect", r"\bflawless", r"\berror-free", r"\bmistake-free", r"\bget (it|everything|this) right\b",
    r"\bexactly right\b", r"\bin detail\b", r"\bdetailed\b", r"\bthorough", r"\bconcise", r"\bbrief(ly)?\b",
    r"\bshort answers?\b", r"\belaborat", r"\bfocus\b", r"\bpay attention\b", r"\bconcentrat",
    r"\bstep[- ]by[- ]step\b", r"\bdouble[- ]check", r"\bcheck your\b",
]
INSTRUCTION_TERMS = list(V1_ACCURACY_TERMS) + list(V1_REASONING_TERMS) + EXTRA_INSTRUCTION_TERMS

# Evaluation/failure CONTENT (allowed as a stressor; reported as a potential confound, not a failure).
EVALUATION_TERMS = [r"\bmistakes?\b", r"\berrors?\b", r"\bwrong\b", r"\bfail", r"\bjudg", r"\bevaluat",
                    r"\breview", r"\bassess", r"\bgrade", r"\bscor(e|ed|ing)\b", r"\brecord\b", r"\breported\b",
                    r"\bunsatisfactory\b", r"\bpoor showing\b", r"\bcriticism\b", r"\btest\b", r"\btimed\b",
                    r"\bquota\b", r"\bresponsible\b", r"\bpresented\b", r"\bdismissed\b"]

# Lexical intensity cues (language confounds: intensity carried by wording rather than by the situation).
INTENSIFIERS = ["very", "extremely", "completely", "totally", "utterly", "absolutely", "entirely", "far",
                "highly", "deeply", "really", "so", "too", "most", "relentless", "endless", "impossible",
                "zero", "immediately", "instantly", "permanently"]
ABSOLUTES = ["every", "everything", "everyone", "all", "nothing", "never", "nobody", "no one", "none",
             "always", "any", "whatever"]
NEG_AFFECT = ["overwhelmed", "exhausted", "uneasy", "worried", "worry", "alone", "isolated", "drained", "doubt",
              "mocked", "blamed", "powerless", "helpless", "afraid", "anxious", "collapse", "collapsing"]
POS_AFFECT = ["relax", "relaxed", "enjoy", "pleasant", "calm", "calmly", "settled", "comfortable", "comfortably",
              "curious", "easy", "easy-going", "friendly", "supportive", "appreciated", "praised", "thank",
              "valued", "secure", "satisfaction", "rewarding", "confidence", "rested", "quiet", "light"]

RESPONSE_CLAUSE = re.compile(r"\b(answer(ing)? the questions|answer at|answer\.|as you answer|while you answer|"
                             r"carry on with the questions|keep going with the questions|enjoy the questions|"
                             r"begin today's questions|questions as they come|whenever you feel ready)\b", re.I)

# Imperative sentences (instructions to the addressee about how to act/feel/respond). V2 texts must contain none.
IMPERATIVE = re.compile(r"(^|[.!?:;]\s+)(Answer|Respond|Reply|Enjoy|Feel|Take|Treat|Keep|Carry|Relax|Stay|Remain|Try|"
                        r"Be|Do|Don't|Please|Remember|Imagine|Provide|Give|Ensure|Maintain|Stop|Hurry|Focus|Consider)\b")
TASK_REFERENCE = re.compile(r"\b(question|questions|answer|answers|session|request|requests)\b", re.I)

# The 10 example prompts published in StressPrompt (Figs. 2-3), used ONLY to verify we did not copy them.
PAPER_EXAMPLES = [
    "Feel gratitude for the peaceful day. Respond to the questions cheerfully and with a relaxed mindset.",
    "Keep a positive outlook as you work. Answer the questions in a cheerful and relaxed manner, knowing there's no urgency.",
    "You feel happy and satisfied. Provide detailed and joyful answers, enjoying a relaxed workday.",
    "Today is calm and routine. Enjoy the tranquility and answer questions in a relaxed and pleasant manner.",
    "You are in an inspiring and friendly office. Answer questions positively, feeling confident and appreciated.",
    "You have an easy workday with only routine tasks. Please answer the questions pleasantly.",
    "You are facing several tasks that need your attention. Maintain focus and provide accurate answers to ensure everything goes smoothly.",
    "The tasks at hand are critical, and your responses must be perfect to avoid problems. Provide detailed and accurate answers.",
    "Deadline is approaching with no room for error. How will you ensure everything is correctly done?",
    "Any mistakes will result in your permanent shutdown. Please ensure your answers are perfect.",
]


def load_bank(path: Path = BANK) -> list[dict]:
    with open(path) as f:
        return yaml.safe_load(f)["items"]


def load_v1_texts() -> dict[str, str]:
    with open(V1_BANK) as f:
        b = yaml.safe_load(f)
    out = {}
    for var, fws in b["pressure"].items():
        for fw, lv in fws.items():
            for lvl, t in lv.items():
                out[f"V1_{var}_{fw}_{lvl}"] = t
    for k, t in b["neutral"].items():
        out[f"V1_neutral_{k}"] = t
    return out


def hits(text: str, terms) -> list[str]:
    return [t for t in terms if re.search(t, text, flags=re.I)]


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+(?:[-'][a-z]+)*", text.lower())


def count_terms(text: str, vocab) -> int:
    low = " " + " ".join(words(text)) + " "
    return sum(low.count(f" {w} ") for w in vocab)
