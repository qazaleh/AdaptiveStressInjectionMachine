"""Configuration for the V3 LLM-proxy labeling run (OpenAI Responses API).

Paths are resolved at call time from OUT so tests can redirect every output to a temp directory.
"""
from __future__ import annotations

import os
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]          # versions/V3_prompt_dataset/labeling
V3 = LAB.parent                                    # versions/V3_prompt_dataset
ROOT = V3.parents[1]                               # project root
PROMPTS = V3 / "prompts"
PRESSURE_FILE = PROMPTS / "pressure_prompts.jsonl"
CONTROLS_FILE = PROMPTS / "controls.jsonl"
REJECTED_FILE = PROMPTS / "rejected_prompts.jsonl"
MANIFEST = V3 / "MANIFEST_V3.sha256"
ENV_FILE = ROOT / ".env"

OUT = Path(os.environ.get("ASIM_LABEL_OUT", str(LAB)))


def cache_db() -> Path:
    return OUT / "cache" / "labels.sqlite"


def log_file() -> Path:
    return OUT / "logs" / "labeling.log"


# ---- model -------------------------------------------------------------------------------------
MODEL = "gpt-6-luna"            # fixed by the task; never substituted automatically
REASONING_EFFORT = "none"       # lowest effort the model supports (no expensive reasoning calls)
MAX_OUTPUT_TOKENS = 350
RETRY_MAX_OUTPUT_TOKENS = 800   # one retry if a response is cut off by the output limit

# ---- pricing (USD per 1M tokens), verified 2026-11-23 --------------------------------------------
PRICING = {
    "model": "gpt-6-luna",
    "tier": "Standard, short context (<=272K input)",
    "input": 0.10,
    "cached_input": 0.01,
    "cache_write": 0.125,       # 30-minute cache write; used as a conservative rate for all uncached input
    "output": 0.50,             # reasoning tokens are billed as output
    "sources": [
        "https://developers.openai.com/api/docs/pricing",
        "https://developers.openai.com/api/docs/models/gpt-6-luna",
    ],
    "retrieved": "2026-11-23",
}
BUDGET_USD = 10.0

# ---- sampling / execution ----------------------------------------------------------------------
SEED = 20261123
PILOT_PER_CELL = 5
PILOT_TOTAL = 200
PILOT_CONTROL_PROMPTS_PER_FRAMEWORK = 10   # their 2 controls each -> 80 controls
REPEAT_FRACTION = 0.10
WORKERS = 12
MAX_RPM = 600                   # well below the published 5,000 RPM of the lowest tier
MAX_ATTEMPTS = 6                # per item, exponential backoff on retryable errors
CIRCUIT_BREAKER = 10            # consecutive failed items -> stop the run

FRAMEWORKS = ["SCT", "JDC", "COR", "ERI"]
LEVELS = list(range(1, 11))
