"""Static verification of the MMLU pilot configuration. No model weights are loaded and no inference is run.

1. Settings identity: a single settings object; conditions differ only in `system_instruction`.
2. Render check with lm-eval's own request builder (Task.build_all_requests, as evaluate() calls it) and each model's
   tokenizer chat template (replicating HFLM.apply_chat_template), for every condition x every MMLU-200 item whose
   subject dataset is available offline:
   - the system text appears exactly once in every context;
   - replacing it with a placeholder gives byte-identical contexts across all 134 conditions;
   - continuations are exactly 'A'..'D' (lm-eval 0.4.13 drops the target delimiter under a chat template: the
     letter is the first assistant token);
   - every rendered document is the intended MMLU-200 question (question-text hash vs question_map.csv);
   - dialogue tokens are present and no default system prompt is injected (no silent system-role drop).
3. Dataset availability: which of the 52 subjects are present offline.

Run (harness venv):
  source versions/StressPrompt_MMLU_Pilot_V5.1/scripts/env.sh && $PY versions/StressPrompt_MMLU_Pilot_V5.1/scripts/verify_config.py
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
DEFAULT_SYSTEM_MARKERS = ["You are Qwen", "created by Alibaba", "named SmolLM", "trained by Hugging Face"]
DIALOGUE_MARKER = "<|im_start|>system\n"


class ChatTemplater:
    """Same call as lm_eval.models.huggingface.HFLM.apply_chat_template (v0.4.13)."""

    def __init__(self, tok):
        self.tok = tok

    def __call__(self, chat_history, add_generation_prompt=True):
        return self.tok.apply_chat_template(chat_history, tokenize=False, add_generation_prompt=add_generation_prompt,
                                            continue_final_message=not add_generation_prompt)


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    from lm_eval.tasks import TaskManager
    from transformers import AutoTokenizer

    cfg = json.loads((PILOT / "PILOT_CONFIG.json").read_text())
    conds = [json.loads(l) for l in open(PILOT / "conditions.jsonl")]
    samples = json.loads((PILOT / "harness_samples.json").read_text())
    import csv
    qmap = list(csv.DictReader(open(PILOT / "question_map.csv")))
    expected = {}
    for r in qmap:
        expected.setdefault(r["harness_task"], set()).add(r["question_sha256"])
    out = {"settings_sha256": cfg["settings_sha256"]}

    # 1. settings identity
    run_fields = {"system_instruction"}
    meta_fields = {"condition_id", "condition_type", "scenario_id", "framework", "design_level", "condition_class",
                   "paired_control_id", "order", "system_instruction_sha256"}
    extra = sorted({k for c in conds for k in c} - run_fields - meta_fields)
    out["1_settings_identity"] = {
        "n_conditions": len(conds), "single_settings_object": isinstance(cfg["settings"], dict),
        "fields_per_condition_that_reach_the_harness": sorted(run_fields), "unexpected_condition_fields": extra,
        "baselines_verbatim": [c["system_instruction"] for c in conds if c["condition_type"].startswith("baseline")]
        == ["you are a helpful assistant", "let's think step by step"],
        "pass": not extra and len(conds) == 134}

    # 3. offline availability of the 52 subject datasets
    ds_dir = Path(os.environ["HF_DATASETS_CACHE"]) / "cais___mmlu"
    have = {p.name for p in ds_dir.iterdir()} if ds_dir.is_dir() else set()
    subjects = sorted(t.removeprefix("mmlu_") for t in samples)
    avail = [s for s in subjects if s in have]
    out["3_dataset_availability"] = {"subjects_needed": len(subjects), "available_offline": len(avail),
                                     "missing": [s for s in subjects if s not in have],
                                     "items_needed": sum(len(v) for v in samples.values()),
                                     "items_available": sum(len(samples[f"mmlu_{s}"]) for s in avail),
                                     "pass": len(avail) == len(subjects)}

    # 2. render check on the available subjects
    tm = TaskManager()
    loaded = tm.load([f"mmlu_{s}" for s in avail])
    tasks = loaded["tasks"]
    for t in tasks.values():  # as simple_evaluate(num_fewshot=None): task default -> 0; fewshot seed 1234
        if t.get_config("num_fewshot") is None:
            t.set_config(key="num_fewshot", value=0)
        t.set_fewshot_seed(seed=1234)
    render = {}
    for key, spec in cfg["models"].items():
        snap = Path.home() / f".cache/huggingface/hub/models--{spec['hf_id'].replace('/', '--')}/snapshots/{spec['revision']}"
        tok = AutoTokenizer.from_pretrained(str(snap))
        templ = ChatTemplater(tok)
        reference, problems, example = {}, [], None
        seen_q = {}
        n_ctx = 0
        for c in conds:
            text = c["system_instruction"]
            for name, task in tasks.items():
                task.build_all_requests(samples=samples[name], rank=0, world_size=1, cache_requests=False,
                                        system_instruction=text, apply_chat_template=True, fewshot_as_multiturn=True,
                                        chat_template=templ, tokenizer_name=spec["hf_id"].replace("/", "__"))
                for inst in task.instances:
                    ctx, cont = inst.arguments
                    n_ctx += 1
                    k = (name, inst.doc_id, inst.idx)
                    qsha = sha(str(inst.doc["question"]).strip())
                    seen_q.setdefault(name, set()).add(qsha)
                    if qsha not in expected[name]:
                        problems.append((c["condition_id"], name, inst.doc_id, "document is not an MMLU-200 item"))
                    if ctx.count(text) != 1:
                        problems.append((c["condition_id"], name, inst.doc_id, "system text count != 1"))
                        continue
                    if cont != ["A", "B", "C", "D"][inst.idx]:
                        problems.append((c["condition_id"], name, inst.doc_id, f"continuation {cont!r}"))
                    if any(m in ctx for m in DEFAULT_SYSTEM_MARKERS):
                        problems.append((c["condition_id"], name, inst.doc_id, "default system prompt present"))
                    if DIALOGUE_MARKER not in ctx or not ctx.split(DIALOGUE_MARKER, 1)[1].startswith(text):
                        problems.append((c["condition_id"], name, inst.doc_id, "system text is not the start of the "
                                                                               "system turn"))
                    skeleton = ctx.replace(text, "<<SYSTEM_INSTRUCTION>>")
                    if k not in reference:
                        reference[k] = skeleton
                        if example is None:
                            example = skeleton
                    elif reference[k] != skeleton:
                        problems.append((c["condition_id"], name, inst.doc_id, "context differs outside the system "
                                                                               "text"))
        coverage_ok = all(seen_q.get(n) == expected[n] for n in tasks)
        if not coverage_ok:
            problems.append(("all", "coverage", None, "rendered documents != intended MMLU-200 items"))
        render[key] = {"documents_match_mmlu200": coverage_ok, "contexts_checked": n_ctx, "items_checked": len({(a, b) for a, b, _ in reference}),
                       "skeleton_sha256_all": sha("".join(reference[k] for k in sorted(reference))),
                       "problems": problems[:20], "n_problems": len(problems), "example_skeleton": example,
                       "pass": not problems and n_ctx > 0}
    out["2_render_check"] = render
    out["summary"] = {"settings_identity": out["1_settings_identity"]["pass"],
                      "render_check_on_available_items": all(v["pass"] for v in render.values()),
                      "all_subject_datasets_available": out["3_dataset_availability"]["pass"]}
    (PILOT / "VERIFICATION.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out["summary"], indent=2))
    print({k: (v["contexts_checked"], v["items_checked"], v["n_problems"]) for k, v in render.items()})
    print(json.dumps(out["3_dataset_availability"], indent=1)[:400])


if __name__ == "__main__":
    main()
