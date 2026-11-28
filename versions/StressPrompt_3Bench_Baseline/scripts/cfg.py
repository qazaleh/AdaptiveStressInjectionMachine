"""Fixed configuration: ASIM StressPrompt-style baseline on MMLU-200, BBH-50 and IFEval-50 (V3 prompt design)."""
from __future__ import annotations

from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
V = ROOT / "versions"
V3_LAB = V / "V3_prompt_dataset/labeling"
TEST_READY = V3_LAB / "pressure_prompts_test_ready.jsonl"
CONTROLS = V3_LAB / "controls_labeled.jsonl"
PRE = V / "BBH_IFEval_Preflight"                       # validated BBH/IFEval subsets, baselines, isolated deps
SMOL_MMLU_BASELINE = V / "SmolLM2_Baseline_200Q/PREDICTIONS_b16.csv"
QWEN_200Q_PREDICTIONS = V / "StressPrompt_Performance_200Q/PREDICTIONS_COMBINED.csv"   # consistency check only
PRED = EXP / "predictions"
WORK = EXP / "work"
FIG = EXP / "FIGURES"

LEVELS = [1, 3, 5, 7, 9]
FRAMEWORKS = ["SCT", "JDC", "COR", "ERI"]
SEED = 42
HELPFUL = "You are a helpful assistant."
MEM_LIMIT_GB = 10.5

MODELS = {
    "qwen2.5-3b-instruct": {
        "hf_id": "Qwen/Qwen2.5-3B-Instruct", "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
        "path": Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/"
                              "aa8e72537993ba99e69dfaafa59ed015b17504d1"},
    "smollm2-1.7b-instruct": {
        "hf_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "revision": "31b70e2e869a7173562077fd711b654946d38674",
        "path": Path.home() / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-1.7B-Instruct/snapshots/"
                              "31b70e2e869a7173562077fd711b654946d38674"},
}
# validated fixed batch sizes (MMLU: V1 HFEngine gen_max_batch; BBH/IFEval: lm-eval HFLM batch_size)
BATCH = {
    ("qwen2.5-3b-instruct", "mmlu"): 48,       # 200Q setting; used only if the memory preflight stays < 10.5 GB
    ("smollm2-1.7b-instruct", "mmlu"): 16,     # SmolLM2_Baseline_200Q diag_batch16
    ("qwen2.5-3b-instruct", "bbh"): 2, ("smollm2-1.7b-instruct", "bbh"): 4,
    ("qwen2.5-3b-instruct", "ifeval"): 2, ("smollm2-1.7b-instruct", "ifeval"): 4,
}
QWEN_MMLU_FALLBACK_BATCH = 16
N_BOOT = 2000
BOOT_SEED = 42
