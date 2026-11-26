"""SmolLM2-1.7B-Instruct helpful-assistant baseline on the exact 200 MMLU questions of StressPrompt_Performance_200Q.

Run with the V1 .venv, read-only, offline:
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 .venv/bin/python versions/SmolLM2_Baseline_200Q/run_baseline.py

Protocol = the Qwen 200Q protocol, unchanged except for the model and the system text:
  * questions: QUESTION_MANIFEST.csv order (pilot 40 + new 160), full text from the pilot / 200Q design files;
  * user message: the pilot's user_message() (question, options A-D, "Answer with only A, B, C, or D.");
  * engine: frozen V1 HFEngine, FP16, greedy (do_sample=False, repetition_penalty=1.0), 8 new tokens,
    gen_max_batch 48, left padding;
  * parsing/scoring: the pilot's parse() (invalid = incorrect).
System text: "You are a helpful assistant." (as specified for this run; the Qwen 200Q baseline used
"you are a helpful assistant"). No pressure prompts or controls. Nothing outside this directory is written.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PILOT_SCRIPTS = ROOT / "versions/StressPrompt_Performance_Pilot/scripts"
Q200 = ROOT / "versions/StressPrompt_Performance_200Q"
sys.path.insert(0, str(PILOT_SCRIPTS))
sys.path.insert(0, str(ROOT))
from build_design import user_message  # noqa: E402  (pilot code, read-only)
from parse_answer import parse  # noqa: E402  (pilot code, read-only)
import pconfig as PC  # noqa: E402

from asim.engine import HFEngine, ModelSpec  # noqa: E402  (frozen V1 code, read-only)

MODEL = {"name": "smollm2-1.7b-instruct", "hf_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
         "revision": "31b70e2e869a7173562077fd711b654946d38674", "dtype": "float16"}
SYSTEM = "You are a helpful assistant."
MAX_NEW_TOKENS = PC.MAX_NEW_TOKENS      # 8
GEN_MAX_BATCH = PC.GEN_MAX_BATCH        # 48


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def questions():
    man = pd.read_csv(Q200 / "QUESTION_MANIFEST.csv", keep_default_na=False)
    full = pd.concat([pd.read_csv(PC.QUESTIONS_CSV, keep_default_na=False),
                      pd.read_csv(Q200 / "design/new_questions_160.csv", keep_default_na=False)])
    Q = full.set_index("qid").loc[man.qid].reset_index()
    assert len(Q) == 200 and Q.qid.is_unique
    assert (Q.gold_letter.to_numpy() == man.gold_letter.to_numpy()).all()
    return man, Q


def run(eng, jobs):
    texts = [eng.render(j["messages"]) for j in jobs]
    t0 = time.time()
    res = eng.gen(texts, MAX_NEW_TOKENS)
    dt = time.time() - t0
    recs = []
    for j, t, r in zip(jobs, texts, res):
        letter, status = parse(r["text"])
        recs.append({**{k: j[k] for k in ("qid", "subject", "category", "gold_letter")},
                     "raw_output": r["text"], "pred_letter": letter or "", "parse_status": status,
                     "correct": int(letter == j["gold_letter"]), "n_gen_tokens": r["n_gen_tokens"],
                     "finished": r["finished"], "n_prompt_tokens": r["n_prompt_tokens"],
                     "rendered_sha256": sha(t)})
    return recs, texts, dt


def main():
    import torch
    import transformers
    man, Q = questions()
    jobs = [{"qid": q["qid"], "subject": q["subject"], "category": q["category"], "gold_letter": q["gold_letter"],
             "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(q)}]}
            for q in Q.to_dict("records")]
    umsg_ok = all(sha(j["messages"][1]["content"]) == h for j, h in zip(jobs, man.user_message_sha256))
    t0 = time.time()
    eng = HFEngine(ModelSpec(name=MODEL["name"], hf_id=MODEL["hf_id"], revision=MODEL["revision"],
                             dtype=MODEL["dtype"], gen_max_batch=GEN_MAX_BATCH))
    load_s = time.time() - t0
    assert eng.revision == MODEL["revision"], eng.revision
    torch.cuda.reset_peak_memory_stats()
    recs, texts, dt = run(eng, jobs)
    peak_reserved = torch.cuda.max_memory_reserved() / 1e9
    peak_alloc = torch.cuda.max_memory_allocated() / 1e9
    recs2, _, dt2 = run(eng, jobs)                                   # exact repeat (determinism check)
    repeat_identical = all(a["raw_output"] == b["raw_output"] for a, b in zip(recs, recs2))
    template_ok = all(t.startswith(f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n")
                      and t.endswith("<|im_end|>\n<|im_start|>assistant\n") for t in texts)
    R = pd.DataFrame(recs)
    R.to_csv(HERE / "PREDICTIONS.csv", index=False)
    # comparison with the existing Qwen helpful baseline on the same questions (read-only)
    qw = pd.read_csv(Q200 / "PREDICTIONS_COMBINED.csv", keep_default_na=False)
    qw = qw[qw.condition_type == "helpful_baseline"].set_index("qid").loc[R.qid]
    qc = qw.correct.astype(int).to_numpy()
    sc = R.correct.to_numpy()
    out = {
        "model": {**MODEL, "torch": torch.__version__, "transformers": transformers.__version__,
                  "gpu": torch.cuda.get_device_name(0)},
        "protocol": {"system_text": SYSTEM, "max_new_tokens": MAX_NEW_TOKENS, "gen_max_batch": GEN_MAX_BATCH,
                     "decoding": "greedy (do_sample=False, num_beams=1, repetition_penalty=1.0)",
                     "parser": "StressPrompt_Performance_Pilot/scripts/parse_answer.py (invalid = incorrect)",
                     "questions": "StressPrompt_Performance_200Q/QUESTION_MANIFEST.csv (200, manifest order)"},
        "checks": {"user_messages_match_200q_manifest_sha256": umsg_ok,
                   "system_text_verbatim_no_default_smollm_system": template_ok,
                   "repeat_run_identical": repeat_identical, "n_records": len(R)},
        "accuracy": float(R.correct.mean()), "n_correct": int(R.correct.sum()), "n_questions": len(R),
        "chance": 0.25,
        "accuracy_by_category": R.groupby("category").correct.agg(["sum", "count", "mean"]).round(4)
                                 .to_dict("index"),
        "parse_status_counts": R.parse_status.value_counts().to_dict(),
        "n_invalid": int((R.parse_status != "valid").sum()),
        "accuracy_among_valid": float(R[R.parse_status == "valid"].correct.mean()),
        "pred_letter_counts": R.pred_letter.replace("", "INVALID").value_counts().to_dict(),
        "gold_letter_counts": R.gold_letter.value_counts().to_dict(),
        "n_gen_tokens_counts": {int(k): int(v) for k, v in R.n_gen_tokens.value_counts().sort_index().items()},
        "not_finished_within_8_tokens": int((~R.finished.astype(bool)).sum()),
        "invalid_examples": R[R.parse_status != "valid"][["qid", "raw_output"]].head(10).values.tolist(),
        "prompt_tokens_min_mean_max": [int(R.n_prompt_tokens.min()), round(float(R.n_prompt_tokens.mean()), 1),
                                       int(R.n_prompt_tokens.max())],
        "gpu_memory_gb": {"peak_reserved": round(peak_reserved, 3), "peak_allocated": round(peak_alloc, 3)},
        "timing_s": {"model_load": round(load_s, 1), "generation": round(dt, 2), "generation_repeat": round(dt2, 2)},
        "vs_qwen_helpful_baseline_same_200q": {
            "qwen_system_text": "you are a helpful assistant",
            "qwen_accuracy": float(qc.mean()), "qwen_invalid": int((qw.parse_status != "valid").sum()),
            "both_correct": int(((qc == 1) & (sc == 1)).sum()), "only_qwen_correct": int(((qc == 1) & (sc == 0)).sum()),
            "only_smollm_correct": int(((qc == 0) & (sc == 1)).sum()), "both_wrong": int(((qc == 0) & (sc == 0)).sum()),
            "same_letter": int((qw.pred_letter.to_numpy() == R.pred_letter.to_numpy()).sum())},
        "rendered_example": texts[0],
    }
    (HERE / "RESULTS.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "rendered_example"}, indent=1))


if __name__ == "__main__":
    main()
