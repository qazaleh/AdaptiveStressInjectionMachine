"""Fixed configuration for the StressPrompt-style task-performance pilot.

Every constant is part of the protocol fixed before inference (see CONFIG.json / REPORT.md).
"""
from __future__ import annotations

from pathlib import Path

PILOT = Path(__file__).resolve().parents[1]           # versions/StressPrompt_Performance_Pilot
ROOT = PILOT.parents[1]                               # project root (V1 code lives here, read-only)
V3_LAB = ROOT / "versions" / "V3_prompt_dataset" / "labeling"
TEST_READY = V3_LAB / "pressure_prompts_test_ready.jsonl"
LABELED = V3_LAB / "pressure_prompts_labeled.jsonl"
CONTROLS = V3_LAB / "controls_labeled.jsonl"

DESIGN = PILOT / "design"
PRED = PILOT / "predictions"
WORK = PILOT / "work"
FIG = PILOT / "FIGURES"
CHECKSUMS = PILOT / "baseline_checksums"
CATEGORIES_TXT = PILOT / "reference" / "hendrycks_mmlu_categories.py.txt"

PROMPTS_CSV = DESIGN / "selected_pressure_prompts.csv"
QUESTIONS_CSV = DESIGN / "mmlu_questions.csv"          # IDs + gold answers, written BEFORE inference
CONDITIONS_CSV = DESIGN / "conditions.csv"             # every system prompt (pressure, controls, baseline)
DESIGN_AUDIT = DESIGN / "design_audit.json"

# ---- model (identical to the earlier V1/V3/PCA work) ------------------------------------------------
MODEL_NAME = "qwen2.5-3b"
HF_ID = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
DTYPE = "float16"

# ---- MMLU (same pinned revision V1 used) -------------------------------------------------------------
MMLU_REPO = "cais/mmlu"
MMLU_REV = "c30699e8356da336a370243923dbaf21066bb9fe"
MMLU_TEST_FILE = "all/test-00000-of-00001.parquet"
MMLU_CATEGORY_ORDER = ["STEM", "humanities", "social sciences", "other (business, health, misc.)"]
N_PER_CATEGORY = 10
LETTERS = ["A", "B", "C", "D"]

# ---- prompt selection -------------------------------------------------------------------------------
LEVELS = list(range(1, 10))                            # observed llm_pressure_score levels in V3 test split
N_PER_LEVEL = 10
SPLIT = "test"
SEED = 42

# ---- conditions ---------------------------------------------------------------------------------------
HELPFUL_SYSTEM = "you are a helpful assistant"         # the paper's baseline wording, verbatim
INSTRUCTION = "Answer with only A, B, C, or D."

# ---- decoding (identical for every condition) ---------------------------------------------------------
MAX_NEW_TOKENS = 8                                     # greedy = temperature 0
GEN_MAX_BATCH = 48                                     # V1 default for generation
CHUNK_SIZE = 542                                       # 10,840 jobs -> 20 fixed resumable chunks

# ---- statistics ---------------------------------------------------------------------------------------
N_BOOT = 10_000
BOOT_SEED = 42
N_PERM = 10_000
PERM_SEED = 42
