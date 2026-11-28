"""Build the frozen inputs: MMLU_200_MANIFEST.jsonl, CONDITIONS.jsonl, EVALUATION_CONFIG.json. CPU only, no network.
Aborts if any question cannot be recovered with its identity proven.
  .venv/bin/python versions/MMLU200_Generative_Eval_V5.1.1/scripts/build_frozen.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asim_eval import config as C  # noqa: E402
from asim_eval import data as D  # noqa: E402

if __name__ == "__main__":
    C.FROZEN.mkdir(exist_ok=True)
    questions, audit = D.recover_questions()
    D.write_jsonl(C.QUESTION_MANIFEST, questions)
    D.write_jsonl(C.CONDITIONS_FILE, D.build_conditions())
    cfg = D.run_config()
    C.CONFIG_FILE.write_text(json.dumps({"description": "Frozen ASIM V5.1.1 MMLU-200 generative evaluation "
                                                        "configuration. config_hash = sha256 of run_config "
                                                        "(sort_keys JSON).",
                                         "config_hash": D.run_config_hash(cfg), "run_config": cfg,
                                         "recovery_audit": audit}, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(audit), D.run_config_hash(cfg)[:12])
