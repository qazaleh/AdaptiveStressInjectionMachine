"""Configuration for the invalid-response repair of the 200Q experiment.

Everything except the generation limit and batch size is imported from the 200Q configuration (and through it from
the pilot), read-only.
"""
from __future__ import annotations

import sys
from pathlib import Path

FIX = Path(__file__).resolve().parents[1]                 # versions/StressPrompt_Performance_200Q_Fixed
ROOT = FIX.parents[1]
Q200 = ROOT / "versions" / "StressPrompt_Performance_200Q"
sys.path.insert(0, str(Q200 / "scripts"))
import qconfig as QC  # noqa: E402  (200Q configuration, read-only; also puts the pilot scripts on sys.path)

PC = QC.PC
ORIG_COMBINED = Q200 / "PREDICTIONS_COMBINED.csv"
ORIG_LEVELS = Q200 / "LEVEL_RESULTS.csv"
ORIG_QANALYSIS = Q200 / "QUESTION_ANALYSIS.csv"
ORIG_FRAMEWORK = Q200 / "FRAMEWORK_RESULTS.csv"
ORIG_SUMMARY = Q200 / "work" / "analysis_summary.json"

RERUN = FIX / "rerun"
WORK = FIX / "work"
ANALYSIS = FIX / "analysis"                               # outputs of the unchanged 200Q analysis code
FIG = FIX / "FIGURES"
CHECKSUMS = FIX / "baseline_checksums"
AUDIT_CSV = WORK / "invalid_responses.csv"
AFFECTED_JSON = WORK / "affected_questions.json"
SMOKE_JSON = WORK / "smoke_report.json"
SMOKE_PRED = WORK / "smoke_predictions.jsonl"
RERUN_SUMMARY = WORK / "rerun_summary.json"
PREFIX_REPORT = WORK / "prefix_check.csv"
CORRECTED = FIX / "CORRECTED_PREDICTIONS.csv"

MAX_NEW_TOKENS = 64                                       # repair setting (original: 8)
BATCH_SIZE = 8                                            # repair setting (original: 48)
N_SMOKE = 32
MEM_LIMIT_GB = 10.5
N_CONDITIONS = 271
