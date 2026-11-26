"""Configuration for the 200-scenario (600-text) MMD-vs-PCA pilot."""
from __future__ import annotations

from pathlib import Path

PILOT = Path(__file__).resolve().parents[1]            # versions/MMD_PCA_pilot
ROOT = PILOT.parents[1]                                # project root
LABELING = ROOT / "versions" / "V3_prompt_dataset" / "labeling"
LABELED = LABELING / "pressure_prompts_labeled.jsonl"
CONTROLS = LABELING / "controls_labeled.jsonl"
TEST_READY = LABELING / "pressure_prompts_test_ready.jsonl"

ACT = PILOT / "activations"
RES = PILOT / "results"
SAMPLE_CSV = RES / "sample_600.csv"
SMOKE_NPY = ACT / "smoke32_final_token.npy"
SMOKE_JSON = RES / "smoke_metrics.json"
FULL_NPY = ACT / "pilot600_final_token.npy"
EXTRACT_JSON = RES / "extraction_manifest.json"

MODEL_NAME = "qwen2.5-3b"
HF_ID = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"   # local snapshot, pinned
N_LAYERS = 36
LAYERS = list(range(0, N_LAYERS + 1))                  # hidden_states[0] = embeddings ... [36] = final
# Layer 0 at the final position is the embedding of the same template token for every text (constant), so the
# analysis uses layers 1-36; layer 0 is still stored.
ANALYSIS_LAYERS = list(range(1, N_LAYERS + 1))
BATCH_TOKENS = 8000
MAX_BATCH = 32

SEED = 20261124
SCENARIOS_PER_SPLIT = {"train": 120, "validation": 40, "test": 40}   # 200 scenarios = 600 texts
INTENSITY_BINS = [(1, 3), (4, 6), (7, 10)]                          # stratify on llm_pressure_score
SMOKE_N = 32

# Smoke gate before the remaining texts are processed
SMOKE_MAX_MEM_GB = 10.0
SMOKE_MAX_PROJECTED_REST_SEC = 600

# Hyperparameter grids (selected on validation only)
WITNESS_DIMS = [32, 128, None]          # None = all 2048 standardised features
WITNESS_BW_MULT = [0.5, 1.0, 2.0]       # x median heuristic
LOGREG_LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
RIDGE_LAMBDAS = [1e-2, 1e-1, 1.0, 10.0]
TPR_TARGET = 0.95
N_BOOT = 2000
N_PERM = 1000
