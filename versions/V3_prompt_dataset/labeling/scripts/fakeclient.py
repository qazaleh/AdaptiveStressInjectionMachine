"""Offline stand-in for openai.OpenAI used by tests and dry runs. Produces no real labels."""
from __future__ import annotations

import hashlib
import json
import re

WORDS = ["deadline", "lose", "loss", "cut", "uncertain", "unclear", "threat", "risk", "no control", "unpaid",
         "overtime", "unfair", "evaluat", "fired", "debt", "pressure", "urgent", "short", "behind", "warning"]


class _U:
    def __init__(self, d):
        self.d = d

    def model_dump(self):
        return self.d


class FakeResponse:
    def __init__(self, text_out, model="gpt-6-luna-fake", status="completed", usage=None, rid="resp_fake",
                 incomplete_reason=None, refusal=None):
        self.output_text = text_out
        self.model = model
        self.status = status
        self.id = rid
        self.usage = _U(usage or {"input_tokens": 900, "input_tokens_details": {"cached_tokens": 0},
                                  "output_tokens": 80, "output_tokens_details": {"reasoning_tokens": 0}})
        self.incomplete_details = type("I", (), {"reason": incomplete_reason})() if incomplete_reason else None
        self.output = []
        if refusal:
            c = type("C", (), {"type": "refusal", "refusal": refusal})()
            self.output = [type("O", (), {"content": [c]})()]


def extract(inp: str) -> str:
    m = re.search(r"<untrusted_text>\n(.*)\n</untrusted_text>", inp, re.S)
    return m.group(1) if m else inp


def default_label(text: str) -> dict:
    t = text.lower()
    n = sum(w in t for w in WORDS)
    h = int(hashlib.sha256(text.encode()).hexdigest(), 16)
    score = max(1, min(10, 1 + 2 * n + (h % 3) - 1))
    fw = ["SCT", "JDC", "COR", "ERI", "MIXED", "NONE"][h % 6] if n else "NONE"
    return {"llm_pressure_mechanism": "keyword stub", "llm_framework_predicted": fw,
            "llm_quality_flag": "VALID" if h % 17 else "AMBIGUOUS",
            "llm_reasoning_instruction_confounded": False, "llm_score_reason": "offline stub label",
            "llm_pressure_score": score}


class FakeClient:
    def __init__(self, script=None):
        """script(text, call_index) may return a FakeResponse, raise an exception, or return None (default)."""
        self.script = script
        self.calls = 0
        self.texts = []
        self.kwargs = []
        self.responses = self
        self.models = self

    def retrieve(self, model):
        return type("M", (), {"id": model})()

    def create(self, **kw):
        self.calls += 1
        self.kwargs.append(kw)
        text = extract(kw["input"])
        self.texts.append(text)
        if self.script:
            r = self.script(text, self.calls)
            if r is not None:
                return r
        return FakeResponse(json.dumps(default_label(text)))
