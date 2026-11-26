"""Fixed configuration for the 200-question continuation of the StressPrompt performance pilot.

Everything about the model, prompts, chat template, decoding and parsing is imported from the pilot's own
configuration (versions/StressPrompt_Performance_Pilot/scripts/pconfig.py, read-only). Only the question
expansion, the output locations and the statistics settings fixed by the 200Q protocol are defined here.
"""
from __future__ import annotations

import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]               # versions/StressPrompt_Performance_200Q
ROOT = EXP.parents[1]
PILOT = ROOT / "versions" / "StressPrompt_Performance_Pilot"
PILOT_SCRIPTS = PILOT / "scripts"
sys.path.insert(0, str(PILOT_SCRIPTS))
import pconfig as PC  # noqa: E402  (pilot configuration, read-only)

# ---- pilot artifacts (read-only) ---------------------------------------------------------------------
PILOT_PROMPTS = PC.PROMPTS_CSV
PILOT_CONDITIONS = PC.CONDITIONS_CSV
PILOT_QUESTIONS = PC.QUESTIONS_CSV
PILOT_PREDICTIONS = PILOT / "PREDICTIONS.csv"
PILOT_PRED_CHUNKS = PILOT / "predictions"
PILOT_LEVELS = PILOT / "ACCURACY_BY_LEVEL.csv"
PILOT_QRESULTS = PILOT / "QUESTION_RESULTS.csv"
PILOT_SUMMARY = PILOT / "SUMMARY_STATS.json"

# ---- this experiment ---------------------------------------------------------------------------------
DESIGN = EXP / "design"
PRED = EXP / "predictions"
WORK = EXP / "work"
FIG = EXP / "FIGURES"
CHECKSUMS = EXP / "baseline_checksums"
NEW_QUESTIONS_CSV = DESIGN / "new_questions_160.csv"    # full text + gold, written BEFORE inference
QUESTION_MANIFEST = EXP / "QUESTION_MANIFEST.csv"       # all 200 IDs + gold answers, written BEFORE inference
DESIGN_AUDIT = DESIGN / "design_audit.json"

N_ORIGINAL = 40
N_NEW_PER_CATEGORY = 40
N_TOTAL_PER_CATEGORY = 50
N_NEW = 160
N_TOTAL_Q = 200
SEED = 42                                               # one default_rng(42), shared across groups as in the pilot

N_CONDITIONS = 271                                      # 90 pressure + 180 controls + helpful baseline
N_NEW_JOBS = N_CONDITIONS * N_NEW                       # 43,360
N_PILOT_JOBS = 10_840
N_COMBINED = N_PILOT_JOBS + N_NEW_JOBS                  # 54,200
CHUNK_SIZE = PC.CHUNK_SIZE                              # 542, as in the pilot -> 80 fixed resumable chunks
N_CHUNKS = N_NEW_JOBS // CHUNK_SIZE

N_SMOKE = 32
MEM_LIMIT_GB = 10.5
RUNTIME_LIMIT_MIN = 45

# ---- statistics (200Q protocol) ----------------------------------------------------------------------
N_BOOT = 2_000
BOOT_SEED = 42
N_PERM = 5_000
PERM_SEED = 42
PILOT_TOP3 = ["mmlu:test:3116", "mmlu:test:11305", "mmlu:test:13612"]   # identified in the pilot report
FRAMEWORKS = ["SCT", "COR", "JDC", "ERI"]
