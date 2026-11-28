"""Entry point for the GPU run (NOT executed during implementation). Usage:
  .venv/bin/python versions/MMLU200_Generative_Eval_V5.1.1/scripts/run_eval.py <model_key>
model_key: qwen2.5-3b-instruct | smollm2-1.7b-instruct
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asim_eval import config as C  # noqa: E402
from asim_eval import runner  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in C.MODELS:
        raise SystemExit(f"usage: run_eval.py <{'|'.join(C.MODELS)}>")
    runner.run(sys.argv[1])
