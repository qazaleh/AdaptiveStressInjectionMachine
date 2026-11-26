"""Fixed configuration: frozen StressPrompt PCA scanner applied to question-conditioned hidden states.

Everything here references existing artifacts; nothing is re-fitted, re-sampled or re-generated.
"""
from __future__ import annotations

from pathlib import Path

TEST = Path(__file__).resolve().parents[1]           # versions/StressPrompt_Answering_Representation_Test
ROOT = TEST.parents[1]
BENCH = ROOT / "versions" / "StressPrompt_PCA_Full_Benchmark"
PERF = ROOT / "versions" / "StressPrompt_Performance_Pilot"
BENCH_SCRIPTS = BENCH / "scripts"
PERF_SCRIPTS = PERF / "scripts"

# ---- frozen scanner (Experiment A) ---------------------------------------------------------------------
PCA_NPZ = BENCH / "PCA_DIRECTIONS" / "trackB_train3290.npz"     # fitted on the 3,290 training pressure prompts
PCA_JSON = BENCH / "PCA_DIRECTIONS" / "trackB_train3290.json"
LAYER_SELECTION = BENCH / "work" / "layer_selection.json"
BENCH_SCORES = BENCH / "SCORES.csv"                              # pressure-only (Condition A) scores
BENCH_MANIFEST = BENCH / "ACTIVATION_MANIFEST.csv"
BENCH_MODEL = "trackB_train3290"
PRIMARY_LAYER = 28                                               # predefined; fixed before any new analysis
LAYERS = list(range(1, 37))                                      # transformer layers = hidden-state index 1..36

# ---- performance pilot (Experiment B) ------------------------------------------------------------------
PERF_PROMPTS = PERF / "design" / "selected_pressure_prompts.csv"
PERF_CONDITIONS = PERF / "design" / "conditions.csv"
PERF_QUESTIONS = PERF / "design" / "mmlu_questions.csv"
PERF_PREDICTIONS = PERF / "PREDICTIONS.csv"
PERF_QUESTION_RESULTS = PERF / "QUESTION_RESULTS.csv"
PERF_SUMMARY = PERF / "SUMMARY_STATS.json"

# ---- model -----------------------------------------------------------------------------------------------
HF_ID = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
DTYPE = "float16"
N_LAYERS, HIDDEN = 36, 2048

# ---- extraction ------------------------------------------------------------------------------------------
BATCH_SIZE = 8
SHARD_SIZE = 1080                                                # 10,800 inputs -> 10 fixed resumable shards
N_SMOKE = 32
MEM_LIMIT_GB = 10.5
ACT = TEST / "activations"
WORK = TEST / "work"
FIG = TEST / "FIGURES"
CHECKSUMS = TEST / "baseline_checksums"
JOBS_CSV = WORK / "jobs.csv"
SMOKE_JSON = WORK / "smoke_report.json"
EXTRACT_SUMMARY = WORK / "extraction_summary.json"

# ---- statistics ------------------------------------------------------------------------------------------
N_BOOT = 2000
BOOT_SEED = 42
