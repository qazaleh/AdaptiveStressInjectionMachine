"""Build the MMLU pilot configuration for ASIM V5.1 (build v5.1.1). No model inference; no network.

Outputs (in the pilot folder):
  conditions.jsonl        134 conditions: 2 paper baselines + 12 controls + 120 pressure prompts (system_instruction text)
  question_map.csv        the fixed MMLU-200 questions mapped to lm-eval task names and per-subject document indices
  harness_samples.json    lm-eval `samples` argument: {task: [doc indices]}
  PILOT_CONFIG.json       the single evaluation-settings object shared by every condition, with the source of each setting

Run (harness venv, offline):
  versions/LM_Harness_Baseline_Validation/.venv/bin/python versions/StressPrompt_MMLU_Pilot_V5.1/scripts/build_pilot_config.py
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
ROOT = PILOT.parents[1]
DS = ROOT / "versions/V5.1_StressPrompt_Paired_Dataset"
MANIFEST_200Q = ROOT / "versions/StressPrompt_Performance_200Q/QUESTION_MANIFEST.csv"
TWOMODEL_SEL = ROOT / "versions/StressPrompt_TwoModel_Baseline/SELECTION_MANIFEST.csv"
MMLU_REV = "c30699e8356da336a370243923dbaf21066bb9fe"
MMLU_ALL_TEST = Path.home() / f".cache/huggingface/hub/datasets--cais--mmlu/snapshots/{MMLU_REV}/all/test-00000-of-00001.parquet"
MMLU_ALL_TEST_SHA = "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7"


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def conditions() -> list[dict]:
    pairs = [json.loads(l) for l in open(DS / "data/pairs.jsonl")]
    controls = json.loads((DS / "data/controls.json").read_text())
    baselines = json.loads((DS / "data/baselines.json").read_text())
    assert [b["text"] for b in baselines] == ["you are a helpful assistant", "let's think step by step"]
    out = [{"condition_id": "BASE-HELPFUL", "condition_type": "baseline_helpful", "scenario_id": None, "framework": None,
            "design_level": None, "condition_class": "baseline", "system_instruction": baselines[0]["text"]},
           {"condition_id": "BASE-STEP", "condition_type": "baseline_step", "scenario_id": None, "framework": None,
            "design_level": None, "condition_class": "baseline", "system_instruction": baselines[1]["text"]}]
    for c in controls:
        out.append({"condition_id": c["control_id"], "condition_type": "control", "scenario_id": c["scenario_id"],
                    "framework": c["framework"], "design_level": None, "condition_class": "control",
                    "system_instruction": c["text"]})
    for p in pairs:
        out.append({"condition_id": p["pressure_id"], "condition_type": "pressure", "scenario_id": p["scenario_id"],
                    "framework": p["framework"], "design_level": p["design_level"],
                    "condition_class": p["condition_class"], "paired_control_id": p["control_id"],
                    "system_instruction": p["pressure_text"]})
    for i, c in enumerate(out):
        c["order"] = i
        c["system_instruction_sha256"] = sha_text(c["system_instruction"])
    assert len(out) == 134 and len({c["system_instruction"] for c in out}) == 134
    return out


def question_map() -> pd.DataFrame:
    assert sha_file(MMLU_ALL_TEST) == MMLU_ALL_TEST_SHA, "MMLU 'all' test parquet changed"
    allt = pd.read_parquet(MMLU_ALL_TEST)
    man = pd.read_csv(MANIFEST_200Q)
    assert len(man) == 200 and man.qid.is_unique
    rows = []
    for r in man.itertuples():
        rec = allt.iloc[int(r.row_index)]
        assert rec["subject"] == r.subject and int(rec["answer"]) == int(r.gold_idx)
        subj_rows = allt.index[allt["subject"] == r.subject].tolist()
        assert subj_rows == list(range(subj_rows[0], subj_rows[-1] + 1)), "subject rows not contiguous"
        doc = subj_rows.index(int(r.row_index))  # lm-eval per-subject test split keeps the 'all' order (verified below)
        rows.append({"order": int(r.order), "qid": r.qid, "subject": r.subject, "category": r.category,
                     "harness_task": f"mmlu_{r.subject}", "harness_doc_index": doc, "row_index_all": int(r.row_index),
                     "gold_idx": int(r.gold_idx), "gold_letter": r.gold_letter,
                     "question_sha256": sha_text(str(rec["question"]).strip())})
    qm = pd.DataFrame(rows)
    # cross-check against the 20 questions the TwoModel run mapped by exact text match on the per-subject datasets
    tm = pd.read_csv(TWOMODEL_SEL)
    tm = tm[tm.item_type == "question"][["qid", "harness_task", "harness_doc_index"]]
    m = tm.merge(qm, on="qid", suffixes=("_twomodel", ""))
    assert len(m) == 20 and (m.harness_task_twomodel == m.harness_task).all() \
        and (m.harness_doc_index_twomodel.astype(int) == m.harness_doc_index).all(), "doc-index rule disagrees"
    return qm


SETTINGS = {
    "harness": {"package": "lm-eval", "version": "0.4.13", "commit": "ddd67220430a2470529f25fd5c05a576ca1057a0",
                "venv": "versions/LM_Harness_Baseline_Validation/.venv (read-only)",
                "source": "ASIM choice (paper: 'lm_eval framework with default settings', version not stated)"},
    "task": {"tasks": "the 52 lm-eval `mmlu_<subject>` tasks that contain MMLU-200 items; YAML unchanged",
             "dataset": f"cais/mmlu @ {MMLU_REV}", "test_split": "test",
             "items": "MMLU-200 via `samples=harness_samples.json` (200 documents)",
             "prompt": "{question}\\nA. ..\\nB. ..\\nC. ..\\nD. ..\\nAnswer:  (lm-eval default doc_to_text)",
             "description": "The following are multiple choice questions (with answers) about <subject>. (lm-eval default)",
             "source": "lm-eval defaults"},
    "num_fewshot": {"value": None, "effective": 0,
                    "source": "lm-eval default for `mmlu` (no num_fewshot in the YAML -> 0). Paper: not stated. "
                              "Differs from the TwoModel run (5-shot)."},
    "output_type": {"value": "multiple_choice", "scoring": "log-likelihood of each continuation ' A',' B',' C',' D' "
                    "(target_delimiter ' ') after the context; prediction = argmax",
                    "metric": "acc (lm-eval default metric_list for mmlu)", "answer_extraction": "none (no generation)",
                    "source": "lm-eval defaults; paper: metric 'specific to the task', extraction not stated"},
    "generation": {"gen_kwargs": None, "temperature": "not applicable: no tokens are generated under multiple_choice "
                   "scoring, so the paper's 'temperature was set to 0' is satisfied trivially (deterministic scoring)",
                   "source": "lm-eval default"},
    "chat_template": {"apply_chat_template": True, "fewshot_as_multiturn": True,
                      "rendering": "lm-eval HFLM.apply_chat_template -> tokenizer.apply_chat_template(tokenize=False, "
                                   "add_generation_prompt=True) with the model's own template",
                      "source": "ASIM choice. lm-eval CLI default is False; the paper says only 'specific dialogue "
                                "tokens were used to ensure consistency' (template not named). fewshot_as_multiturn "
                                "is inert at 0-shot (simple_evaluate default True)."},
    "system_message": {"system_instruction": "the condition's text, verbatim (identical slot for pressure, control and "
                                             "both baselines)",
                       "resulting_system_message": "<system_instruction>\\n\\n<subject description> (lm-eval "
                                                   "maybe_delimit with fewshot_delimiter)",
                       "user_message": "lm-eval doc_to_text (question, options, 'Answer:')",
                       "source": "paper: stress prompts 'via system prompts' / 'as a system instruction'; baseline "
                                 "placement not stated -> ASIM choice: same system slot"},
    "model_args": {"backend": "hf (HFLM)", "dtype": "float16", "batch_size": 1, "device": "cuda:0",
                   "trust_remote_code": False, "max_length": "model default",
                   "source": "ASIM choice (paper: A100, precision and batch size not stated). batch_size=1 for every "
                             "condition and both models removes batch-composition effects on FP16 log-likelihoods"},
    "seeds": {"random_seed": 0, "numpy_random_seed": 1234, "torch_random_seed": 1234, "fewshot_random_seed": 1234,
              "source": "lm-eval simple_evaluate defaults (inert for 0-shot log-likelihood scoring)"},
    "other": {"bootstrap_iters": 0, "log_samples": True, "limit": None, "cache_requests": False,
              "gpu_memory_limit_gb": 10.5, "offline": "HF_HUB_OFFLINE=1, HF_DATASETS_OFFLINE=1, TRANSFORMERS_OFFLINE=1",
              "HF_HOME": "versions/StressPrompt_MMLU_Pilot_V5.1/.hf_home"},
}
MODELS = {
    "qwen2.5-3b-instruct": {"hf_id": "Qwen/Qwen2.5-3B-Instruct", "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1"},
    "smollm2-1.7b-instruct": {"hf_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
                              "revision": "31b70e2e869a7173562077fd711b654946d38674"},
}


def main():
    cond = conditions()
    with open(PILOT / "conditions.jsonl", "w") as f:
        for c in cond:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    qm = question_map()
    qm.to_csv(PILOT / "question_map.csv", index=False)
    samples = {t: sorted(g.harness_doc_index.astype(int).tolist()) for t, g in qm.groupby("harness_task")}
    (PILOT / "harness_samples.json").write_text(json.dumps(samples, indent=1, sort_keys=True) + "\n")
    settings_sha = sha_text(json.dumps(SETTINGS, sort_keys=True))
    cfg = {
        "pilot": "ASIM V5.1 MMLU pilot (NOT RUN)",
        "dataset": {"path": "versions/V5.1_StressPrompt_Paired_Dataset", "build": "v5.1.1",
                    "pairs_sha256": sha_file(DS / "data/pairs.jsonl"),
                    "controls_sha256": sha_file(DS / "data/controls.json"),
                    "baselines_sha256": sha_file(DS / "data/baselines.json")},
        "conditions": {"file": "conditions.jsonl", "n": len(cond),
                       "by_type": {t: sum(c["condition_type"] == t for c in cond)
                                   for t in ("baseline_helpful", "baseline_step", "control", "pressure")},
                       "sha256": sha_file(PILOT / "conditions.jsonl"),
                       "only_varying_field": "system_instruction"},
        "questions": {"file": "question_map.csv", "n": len(qm), "n_tasks": len(samples),
                      "source": "versions/StressPrompt_Performance_200Q/QUESTION_MANIFEST.csv (unchanged)",
                      "samples_file": "harness_samples.json", "samples_sha256": sha_file(PILOT / "harness_samples.json"),
                      "doc_index_rule": "position of the row within its subject in cais/mmlu 'all' test (rows are "
                                        "contiguous per subject); confirmed for the 20 TwoModel questions mapped by "
                                        "exact text match; full confirmation pending the subject datasets"},
        "models": MODELS,
        "settings": SETTINGS, "settings_sha256": settings_sha,
        "call": "for each model: HFLM loaded once; for each of the 134 conditions in `order`: lm_eval.simple_evaluate("
                "model=<HFLM>, tasks=<52 mmlu_<subject> tasks>, samples=<harness_samples>, num_fewshot=None, "
                "system_instruction=<condition text>, apply_chat_template=True, fewshot_as_multiturn=True, "
                "gen_kwargs=None, bootstrap_iters=0, log_samples=True, random_seed=0, numpy_random_seed=1234, "
                "torch_random_seed=1234, fewshot_random_seed=1234); one result file per model, appended per condition",
        "scale": {"conditions_per_model": len(cond), "items_per_condition": len(qm),
                  "loglikelihood_requests_per_model": len(cond) * len(qm) * 4},
    }
    (PILOT / "PILOT_CONFIG.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(cond)} conditions; {len(qm)} questions in {len(samples)} tasks; settings sha {settings_sha[:12]}")


if __name__ == "__main__":
    main()
