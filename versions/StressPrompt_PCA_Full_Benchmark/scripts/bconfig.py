"""Fixed configuration for the full StressPrompt PCA scanner baseline benchmark.

Every constant here is part of the pre-specified protocol (see CONFIG.json / PAPER_REPRODUCTION.md).
"""
from __future__ import annotations

from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]           # versions/StressPrompt_PCA_Full_Benchmark
ROOT = BENCH.parents[1]                               # project root
V3 = ROOT / "versions" / "V3_prompt_dataset"
LABELING = V3 / "labeling"
LABELED = LABELING / "pressure_prompts_labeled.jsonl"
TEST_READY = LABELING / "pressure_prompts_test_ready.jsonl"
CONTROLS = LABELING / "controls_labeled.jsonl"

PILOT = ROOT / "versions" / "MMD_PCA_pilot"
PILOT_NPY = PILOT / "activations" / "pilot600_final_token.npy"
PILOT_SAMPLE = PILOT / "results" / "sample_600.csv"
PILOT_MANIFEST = PILOT / "results" / "extraction_manifest.json"

WORK = BENCH / "work"
ITEMS_CSV = WORK / "items.csv"                         # canonical item index (before activation refs)
ACT = BENCH / "activations"
SMOKE_NPY = ACT / "shard_smoke.npy"
SMOKE_META = ACT / "shard_smoke.json"
SMOKE_REPORT = WORK / "smoke_report.json"
EXTRACT_SUMMARY = WORK / "extraction_summary.json"
PCA_DIR = BENCH / "PCA_DIRECTIONS"
FIG = BENCH / "FIGURES"
CHECKSUMS = BENCH / "baseline_checksums"

# ---- model / extraction (identical to the MMD/PCA pilot) ----------------------------------------
MODEL_NAME = "qwen2.5-3b"
HF_ID = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
DTYPE = "float16"
N_LAYERS = 36
HIDDEN = 2048
HIDDEN_STATE_INDICES = list(range(0, N_LAYERS + 1))   # tuple index 0 = embedding output, 1..36 = blocks
TRANSFORMER_LAYERS = list(range(1, N_LAYERS + 1))
BATCH_SIZE = 32
SHARD_BATCHES = 16                                     # 16 batches x 32 texts = 512 texts per shard file

# ---- dataset expectations (stop if they do not match) -------------------------------------------
EXPECTED = {"pressure_total_labeled": 5948, "test_ready": 4621,
            "split": {"train": 3290, "validation": 639, "test": 692},
            "controls_eligible": 9242, "texts_total": 13863}
RECORD_TYPES = ["pressure", "neutral_scenario", "neutral_wording"]
FRAMEWORKS = ["SCT", "COR", "JDC", "ERI"]

# ---- PCA (fixed for every layer and every training size) ----------------------------------------
PCA_KW = dict(n_components=1, svd_solver="arpack", tol=1e-6, random_state=42)
ZERO_VARIANCE_TOL = 1e-12          # total variance below this (relative to mean squared norm) = undefined

# ---- evaluation --------------------------------------------------------------------------------
N_BOOT = 2000
BOOT_SEED = 42
SCALING_SIZES = [100, 500, 1000, 3290]
SCALING_SEED = 42
SUBGROUP_MIN_N = 20                # subgroup correlation reported as unavailable below this ...
SUBGROUP_MIN_LEVELS = 3            # ... or with fewer distinct observed intensity levels
