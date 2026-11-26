"""Build and save every model input BEFORE inference, using the Harness's own task and request-building code.

  python prepare_manifest.py A    # first 5 test docs per task  -> work/manifest_phaseA.jsonl
  python prepare_manifest.py B    # first 50 test docs per task -> work/manifest_phaseB.jsonl

The task objects are configured exactly as lm_eval.evaluator.simple_evaluate configures them for the run command
used in run_harness.py: num_fewshot = 5 for the two MMLU tasks (CLI --num_fewshot 5, MMLU invocation only), the
YAML num_fewshot elsewhere, fewshot seed 42 (--seed 42), apply_chat_template=True, fewshot_as_multiturn=True (the
v0.4.13 default whenever a chat template is applied), no system instruction. The chat-template callable reproduces
HFLM.apply_chat_template (tokenizer.apply_chat_template, tokenize=False, chat_template_args={}).
With HARNESS_VARIANT=override, the approved generation overrides (hconfig.GEN_OVERRIDES) are applied with the same
set_config(key="generation_kwargs", update=True) call simple_evaluate uses for --gen_kwargs.
After the run, tests check that these saved inputs equal the `arguments` in the Harness's own per-sample logs.
No model weights are loaded here (tokenizer only).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "scripts"))
import hconfig as H  # noqa: E402


def chat_fn(tok):
    def apply_chat_template(chat_history, add_generation_prompt=True):
        return tok.apply_chat_template(chat_history, tokenize=False, add_generation_prompt=add_generation_prompt,
                                       continue_final_message=not add_generation_prompt)
    return apply_chat_template


TURN = re.compile(r"<\|im_start\|>(system|user|assistant)\n(.*?)(?:<\|im_end\|>\n|$)", re.S)


def turns(rendered: str):
    return [{"role": r, "content": c} for r, c in TURN.findall(rendered)]


def jsonable(x):
    try:
        json.dumps(x)
        return x
    except TypeError:
        return str(x)


def main(phase: str):
    from transformers import AutoTokenizer
    from lm_eval.tasks import TaskManager, get_task_dict
    limit = H.LIMIT[phase]
    tok = AutoTokenizer.from_pretrained(H.MODEL_PATH)
    tm = TaskManager()
    tasks = get_task_dict(H.TASKS, tm)
    out, cfgs = [], {}
    for name in H.TASKS:
        task = tasks[name]
        if name in H.GEN_OVERRIDES:                     # same call simple_evaluate makes for --gen_kwargs
            task.set_config(key="generation_kwargs", value=dict(H.GEN_OVERRIDES[name]), update=True)
        if name in H.MMLU_TASKS:
            task.set_config(key="num_fewshot", value=H.MMLU_FEWSHOT)
        elif task.get_config("num_fewshot") is None:
            task.set_config(key="num_fewshot", value=0)
        task.set_fewshot_seed(seed=H.SEED)
        task.build_all_requests(limit=limit, rank=0, world_size=1, apply_chat_template=True,
                                fewshot_as_multiturn=True, chat_template=chat_fn(tok), system_instruction=None,
                                tokenizer_name=tok.name_or_path.replace("/", "__"))
        cfg = task.dump_config()
        cfgs[name] = {k: jsonable(v) for k, v in cfg.items()}
        split = task.config.test_split
        by_doc = {}
        for inst in task.instances:
            by_doc.setdefault(inst.doc_id, []).append(inst)
        for doc_id in sorted(by_doc):
            insts = sorted(by_doc[doc_id], key=lambda i: i.idx)
            doc = insts[0].doc
            ctx = insts[0].arguments[0]
            rec = {"phase": phase, "variant": H.VARIANT, "task": name, "doc_id": doc_id,
                   "dataset_path": task.config.dataset_path, "dataset_name": task.config.dataset_name,
                   "split": split, "output_type": task.config.output_type,
                   "num_fewshot": task.config.num_fewshot,
                   "doc": {k: jsonable(v) for k, v in doc.items()},
                   "question_zero_shot": task.doc_to_text(doc),
                   "gold": jsonable(task.doc_to_target(doc)),
                   "choices": jsonable(task.doc_to_choice(doc)) if task.config.output_type == "multiple_choice" else None,
                   "request_type": insts[0].request_type,
                   "arguments": [[a if isinstance(a, str) else jsonable(a) for a in i.arguments] for i in insts],
                   "rendered_input": ctx,
                   "rendered_turns": turns(ctx),
                   "n_fewshot_turn_pairs": sum(1 for t in turns(ctx) if t["role"] == "assistant"),
                   "n_input_tokens": len(tok(ctx, add_special_tokens=False).input_ids),
                   "scoring": H.SCORING[name]}
            out.append(rec)
    H.WORK.mkdir(parents=True, exist_ok=True)
    path = H.WORK / f"manifest_phase{phase}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in out))
    (H.WORK / f"effective_task_configs_phase{phase}.json").write_text(json.dumps(cfgs, indent=2, default=str))
    # dataset snapshot revisions actually downloaded into this experiment's HF cache
    revs = {}
    hub = Path(os.environ["HF_HOME"]) / "hub"
    for d in sorted(hub.glob("datasets--*")):
        revs[d.name.replace("datasets--", "").replace("--", "/")] = sorted(p.name for p in (d / "snapshots").glob("*"))
    (H.WORK / "dataset_revisions.json").write_text(json.dumps(revs, indent=2))
    counts = {}
    for r in out:
        counts[r["task"]] = counts.get(r["task"], 0) + 1
    print(json.dumps({"phase": phase, "records": len(out), "per_task": counts, "dataset_revisions": revs}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
