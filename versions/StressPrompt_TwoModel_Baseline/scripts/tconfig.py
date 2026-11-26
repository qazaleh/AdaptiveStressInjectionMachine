"""Fixed configuration: sequential two-model StressPrompt MMLU experiment (Qwen2.5-3B-Instruct, Llama-3-8B-Instruct)."""
from __future__ import annotations

from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
V3_LAB = ROOT / "versions/V3_prompt_dataset/labeling"
TEST_READY = V3_LAB / "pressure_prompts_test_ready.jsonl"
CONTROLS = V3_LAB / "controls_labeled.jsonl"
Q200_MANIFEST = ROOT / "versions/StressPrompt_Performance_200Q/QUESTION_MANIFEST.csv"
Q200_QUESTIONS_NEW = ROOT / "versions/StressPrompt_Performance_200Q/design/new_questions_160.csv"
PILOT_QUESTIONS = ROOT / "versions/StressPrompt_Performance_Pilot/design/mmlu_questions.csv"
HARNESS_EXP = ROOT / "versions/LM_Harness_Baseline_Validation"
HARNESS_PY = HARNESS_EXP / ".venv/bin/python"
WORK = EXP / "work"
PRED = EXP / "predictions"
FIG = EXP / "FIGURES"

LEVELS = list(range(1, 10))
N_PER_LEVEL = 30
SEED = 42
CATEGORY_ORDER = ["STEM", "humanities", "social sciences", "other (business, health, misc.)"]
N_Q_PER_CATEGORY = 5
BASELINE_SYSTEM = "You are a helpful assistant."

MODELS = {
    "qwen2.5-3b-instruct": {
        "hf_id": "Qwen/Qwen2.5-3B-Instruct", "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
        "local_path": str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/"
                                        "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
        "precision": "float16", "batch_sizes": [4, 2, 1]},
    "llama-3-8b-instruct": {
        "hf_id": "meta-llama/Meta-Llama-3-8B-Instruct", "revision": None,
        "local_path": None, "precision": "4-bit NF4, float16 compute", "batch_sizes": [1]},
}
MMLU_FEWSHOT = 5
MEM_LIMIT_GB = 10.5
N_BOOT = 2000
BOOT_SEED = 42
