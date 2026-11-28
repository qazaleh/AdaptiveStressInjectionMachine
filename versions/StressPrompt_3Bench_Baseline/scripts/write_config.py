"""CONFIG.json: the fixed protocol and environment, written from the configuration and run artefacts."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cfg as C  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    qb = (C.WORK / "mmlu_batch_qwen.txt").read_text().strip() if (C.WORK / "mmlu_batch_qwen.txt").exists() else None
    pre = {p.name: json.loads(p.read_text()) for p in C.WORK.glob("mmlu_preflight_*.json")}
    cfg = {
        "experiment": "ASIM StressPrompt-style baseline, V3 prompt design (not an exact replication of the paper)",
        "models": {k: {"hf_id": v["hf_id"], "revision": v["revision"], "precision": "float16"} for k, v in C.MODELS.items()},
        "system_texts": {"selection": "SELECTION.csv (fixed before inference; scripts/select_prompts.py)",
                         "pressure": "20 test-ready V3 prompts: llm_pressure_score 1,3,5,7,9 x framework SCT,JDC,COR,ERI, "
                                     "seed 42, distinct scenarios",
                         "controls": "each prompt's existing neutral_scenario and neutral_wording controls (40)",
                         "helpful_baseline": C.HELPFUL,
                         "selection_sha256": sha(C.EXP / "SELECTION.csv")},
        "benchmarks": {
            "mmlu": {"items": "200 questions, StressPrompt_Performance_200Q/QUESTION_MANIFEST.csv order",
                     "method": "0-shot generated letter; user message ends 'Answer with only A, B, C, or D.'; "
                               "frozen V1 HFEngine; greedy (do_sample=False, repetition_penalty=1.0); 8 new tokens; "
                               "pilot parser (invalid = incorrect); one 200-job call per condition",
                     "batch": {"smollm2-1.7b-instruct": 16, "qwen2.5-3b-instruct": int(qb) if qb else None},
                     "qwen_batch_preflight": pre,
                     "baseline": {"smollm2-1.7b-instruct": "SmolLM2_Baseline_200Q/PREDICTIONS_b16.csv (identical setting)",
                                  "qwen2.5-3b-instruct": "helpful condition run here (identical setting); the 200Q "
                                                         "baseline differs in batch composition and wording "
                                                         "('you are a helpful assistant') and is a consistency check"},
                     "venv": "project .venv (V1, read-only), PYTHONDONTWRITEBYTECODE=1, HF_HUB_OFFLINE=1"},
            "bbh": {"items": "BBH_IFEval_Preflight/BBH_SUBSET_50.csv (24 leaderboard_bbh subtasks, 2-3 each, seed 42)",
                    "dataset": "SaylorTwift/bbh @ b5306be6f827cfafbb545ff5a51f96916029b0fd",
                    "method": "lm-eval 0.4.13 leaderboard_bbh_*: 3 fixed shots as multi-turn chat, multiple-choice "
                              "log-likelihood, acc_norm; system_instruction prepended to task description",
                    "batch": {"qwen2.5-3b-instruct": 2, "smollm2-1.7b-instruct": 4},
                    "baseline": "BBH_IFEval_Preflight/outputs/bbh_baseline_<model>.jsonl (identical call)"},
            "ifeval": {"items": "BBH_IFEval_Preflight/IFEVAL_SUBSET_50.csv (50 prompts, 74 instructions, stratified, seed 42)",
                       "dataset": "google/IFEval @ 966cd89545d6b6acfd7638bc708b98261ca58e84",
                       "method": "lm-eval 0.4.13 ifeval: 0-shot, do_sample=False, temperature 0, max_gen_toks 1280, "
                                 "official strict/loose scorer (prompt and instruction level)",
                       "batch": {"qwen2.5-3b-instruct": 2, "smollm2-1.7b-instruct": 4},
                       "dependencies": "BBH_IFEval_Preflight/deps (langdetect 1.0.9, immutabledict 4.3.1, NLTK punkt_tab), "
                                       "read-only via PYTHONPATH/NLTK_DATA",
                       "baseline": "BBH_IFEval_Preflight/outputs/ifeval_baseline_<model>.jsonl (identical call)",
                       "note": "Qwen's generation_config adds repetition_penalty 1.05 under greedy decoding; SmolLM2 1.0 "
                               "(each model's official default, unchanged)"},
        },
        "lm_eval": "0.4.13 in versions/LM_Harness_Baseline_Validation/.venv (read-only); dataset cache copied to ./.hf_home",
        "gpu_memory_limit_gb": C.MEM_LIMIT_GB,
        "statistics": {"bootstrap": "two-way cluster: 20 scenarios x item clusters (MMLU question, BBH subtask, IFEval prompt)",
                       "replicates": C.N_BOOT, "seed": C.BOOT_SEED},
    }
    (C.EXP / "CONFIG.json").write_text(json.dumps(cfg, indent=2))
    print("CONFIG.json written")


if __name__ == "__main__":
    main()
