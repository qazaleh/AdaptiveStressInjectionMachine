"""Step 1: validation of BBH and IFEval in the validated lm-eval 0.4.13 venv (no model weights loaded).

  source scripts/env.sh && HF_HUB_OFFLINE=0 $PY scripts/step1_validate.py

- task availability and exact configurations (BBH: leaderboard_bbh_* and bbh_* variants; IFEval: ifeval and
  leaderboard_ifeval, read from YAML because loading the IFEval task imports langdetect/immutabledict);
- IFEval dependency check (langdetect, immutabledict, nltk punkt_tab) WITHOUT importing the IFEval task code
  (its import would try to download punkt_tab into ~/nltk_data);
- datasets: SaylorTwift/bbh (24 leaderboard subtasks) and google/IFEval downloaded into this directory's HF_HOME;
- reproducible 50-item subsets (BBH: 2 per subtask + 1 extra in 2 seeded subtasks; IFEval: stratified by the
  group of the first instruction, proportional allocation), seed 42;
- chat-template rendering for both models (tokenizers only), with and without a common system message;
- token-length estimates for batch-size planning and current GPU memory.
Writes work/step1_validation.json, BBH_SUBSET_50.csv, IFEVAL_SUBSET_50.csv, work/rendered_examples.json.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

EXP = Path(os.environ["EXP"])
WORK = EXP / "work"
WORK.mkdir(exist_ok=True)
SEED = 42
SYSTEM = "You are a helpful assistant."
MODELS = {
    "qwen2.5-3b-instruct": Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/"
                                         "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "smollm2-1.7b-instruct": Path.home() / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-1.7B-Instruct/"
                                           "snapshots/31b70e2e869a7173562077fd711b654946d38674",
}


def yload(p):
    class L(yaml.SafeLoader):
        pass
    L.add_multi_constructor("!", lambda loader, suffix, node: f"!{suffix} {loader.construct_scalar(node)}")
    return yaml.load(open(p), Loader=L)


def main():
    import datasets
    import lm_eval
    from huggingface_hub import HfApi
    from lm_eval.tasks import TaskManager
    from transformers import AutoTokenizer
    tasks_dir = Path(lm_eval.__file__).parent / "tasks"
    out = {"lm_eval_version": lm_eval.__version__, "datasets_version": version("datasets"),
           "transformers_version": version("transformers")}
    # ---- availability ------------------------------------------------------------------------------------
    tm = TaskManager()
    allt = set(tm.all_tasks)
    lb_bbh = sorted(t for t in allt if t.startswith("leaderboard_bbh_"))
    out["available"] = {"leaderboard_bbh_subtasks": len(lb_bbh), "leaderboard_bbh_group": "leaderboard_bbh" in allt,
                        "bbh_cot_fewshot": "bbh_cot_fewshot" in allt, "bbh_fewshot": "bbh_fewshot" in allt,
                        "bbh_zeroshot": "bbh_zeroshot" in allt, "bbh_cot_zeroshot": "bbh_cot_zeroshot" in allt,
                        "ifeval": "ifeval" in allt, "leaderboard_ifeval": "leaderboard_ifeval" in allt}
    # ---- IFEval dependencies (no import of the IFEval task code) ----------------------------------------------
    nltk_ok = False
    try:
        import nltk
        nltk.data.find("tokenizers/punkt_tab")
        nltk_ok = True
    except Exception:
        pass
    out["ifeval_dependencies"] = {"langdetect": importlib.util.find_spec("langdetect") is not None,
                                  "immutabledict": importlib.util.find_spec("immutabledict") is not None,
                                  "nltk": version("nltk"), "nltk_punkt_tab_present": nltk_ok,
                                  "note": "lm_eval/tasks/ifeval/instructions_util.py calls nltk.download('punkt_tab') "
                                          "at import time if punkt_tab is missing (writes to ~/nltk_data)."}
    # ---- configurations ------------------------------------------------------------------------------------
    loaded = tm.load(lb_bbh)["tasks"]
    cfgs = {}
    for name, task in sorted(loaded.items()):
        c = task.config
        cfgs[name] = {"dataset_path": c.dataset_path, "dataset_name": c.dataset_name, "test_split": c.test_split,
                      "output_type": c.output_type, "num_fewshot": c.num_fewshot,
                      "fewshot_sampler": getattr(c.fewshot_config, "sampler", None),
                      "n_fixed_fewshot_samples": len(getattr(c.fewshot_config, "samples", None) or []),
                      "description": c.description, "doc_to_text": c.doc_to_text,
                      "doc_to_choice": c.doc_to_choice, "target_delimiter": c.target_delimiter,
                      "metrics": [m["metric"] for m in c.metric_list], "n_test_docs": len(task.test_docs())}
    out["leaderboard_bbh_config"] = cfgs
    out["bbh_generative_templates"] = {k: yload(tasks_dir / f"bbh/{k}/_{k}_template_yaml")
                                       for k in ("fewshot", "cot_fewshot", "zeroshot", "cot_zeroshot")}
    out["ifeval_yaml"] = yload(tasks_dir / "ifeval/ifeval.yaml")
    out["leaderboard_ifeval_yaml"] = yload(tasks_dir / "leaderboard/ifeval/ifeval.yaml")
    same = subprocess.run(["cmp", "-s", tasks_dir / "ifeval/utils.py", tasks_dir / "leaderboard/ifeval/utils.py"]).returncode == 0
    out["ifeval_scoring_code_identical_to_leaderboard"] = same
    # ---- dataset revisions ------------------------------------------------------------------------------
    api = HfApi()
    out["dataset_revisions"] = {d: api.dataset_info(d).sha for d in ("SaylorTwift/bbh", "google/IFEval")}
    # ---- BBH subset: 2 per subtask + 1 extra in 2 seeded subtasks -----------------------------------------------
    rng = np.random.default_rng(SEED)
    rows = []
    picks = {}
    for t in lb_bbh:
        n = cfgs[t]["n_test_docs"]
        picks[t] = list(rng.choice(n, 2, replace=False))
    extra = sorted(rng.choice(len(lb_bbh), 2, replace=False))
    for i in extra:
        t = lb_bbh[i]
        n = cfgs[t]["n_test_docs"]
        rest = [j for j in range(n) if j not in picks[t]]
        picks[t].append(int(rest[rng.integers(len(rest))]))
    for t in lb_bbh:
        docs = loaded[t].test_docs()
        for j in sorted(int(x) for x in picks[t]):
            rows.append({"task": t, "doc_index": j, "target": docs[j]["target"], "input_preview": docs[j]["input"][:120]})
    B = pd.DataFrame(rows)
    assert len(B) == 50 and not B.duplicated(["task", "doc_index"]).any()
    B.to_csv(EXP / "BBH_SUBSET_50.csv", index=False)
    # ---- IFEval subset: stratified by first-instruction group, proportional (largest remainder) -------------
    ds = datasets.load_dataset("google/IFEval", split="train")
    I = ds.to_pandas()
    I["group"] = I.instruction_id_list.map(lambda x: x[0].split(":")[0])
    I["n_instructions"] = I.instruction_id_list.map(len)
    I = I.sort_values("key").reset_index(drop=True)
    cnt = I.group.value_counts().sort_index()
    quota = cnt / cnt.sum() * 50
    alloc = np.floor(quota).astype(int)
    for g in (quota - alloc).sort_values(ascending=False, kind="stable").index[: 50 - alloc.sum()]:
        alloc[g] += 1
    rng2 = np.random.default_rng(SEED)
    sel = []
    for g in cnt.index:
        idx = I.index[I.group == g].to_numpy()
        sel += sorted(int(i) for i in rng2.choice(idx, alloc[g], replace=False))
    S = I.loc[sel, ["key", "group", "n_instructions", "instruction_id_list"]].copy()
    S["instruction_id_list"] = S.instruction_id_list.map(lambda x: "|".join(x))
    S["dataset_row"] = sel
    S.to_csv(EXP / "IFEVAL_SUBSET_50.csv", index=False)
    out["ifeval_dataset"] = {"n_prompts": len(I), "n_instructions_total": int(I.n_instructions.sum()),
                             "first_instruction_groups": cnt.to_dict(), "subset_allocation": alloc.to_dict(),
                             "subset_n_instructions": int(S.n_instructions.sum())}
    # ---- chat templates and token lengths ---------------------------------------------------------------
    rend, lengths = {}, {}
    smoke_pool = B.copy()
    for m, path in MODELS.items():
        tok = AutoTokenizer.from_pretrained(path)
        chat = lambda msgs, add_generation_prompt=True: tok.apply_chat_template(  # noqa: E731
            msgs, tokenize=False, add_generation_prompt=add_generation_prompt)
        L = []
        for r in B.itertuples():
            task = loaded[r.task]
            doc = task.test_docs()[r.doc_index]
            ctx = task.fewshot_context(doc, task.config.num_fewshot, system_instruction=SYSTEM,
                                       apply_chat_template=True, fewshot_as_multiturn=True, chat_template=chat)
            ch = task.doc_to_choice(doc)
            L.append(len(tok(ctx, add_special_tokens=False).input_ids)
                     + max(len(tok(" " + c, add_special_tokens=False).input_ids) for c in ch))
            if r.Index == 0:
                ctx0 = task.fewshot_context(doc, task.config.num_fewshot, system_instruction=None,
                                            apply_chat_template=True, fewshot_as_multiturn=True, chat_template=chat)
                rend[m] = {"bbh_with_system": ctx, "bbh_without_system_first_400": ctx0[:400],
                           "system_text_count": ctx.count(SYSTEM),
                           "bbh_description_is_system_message_without_instruction":
                               ctx0.startswith("<|im_start|>system\n" + (task.config.description or "")[:20])}
        smoke_pool[f"tokens_{m}"] = L
        ifl = [len(tok(chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}]),
                       add_special_tokens=False).input_ids) for p in I.loc[sel, "prompt"]]
        lengths[m] = {"bbh_subset_ctx_plus_longest_choice_tokens_min_mean_max": [min(L), round(float(np.mean(L)), 1), max(L)],
                      "ifeval_subset_prompt_tokens_min_mean_max": [min(ifl), round(float(np.mean(ifl)), 1), max(ifl)],
                      "ifeval_max_total_tokens_with_1280_generation": max(ifl) + 1280,
                      "chat_template_default_system_when_none": ("You are Qwen" in chat([{"role": "user", "content": "x"}]))
                      or ("SmolLM" in chat([{"role": "user", "content": "x"}])),
                      "system_instruction_replaces_default": not any(s in chat([{"role": "system", "content": SYSTEM},
                                                                              {"role": "user", "content": "x"}])
                                                                     for s in ("You are Qwen", "SmolLM"))}
    smoke_pool.to_csv(WORK / "bbh_subset_token_lengths.csv", index=False)
    out["token_lengths"] = lengths
    (WORK / "rendered_examples.json").write_text(json.dumps(rend, indent=2))
    out["rendering_checks"] = {m: {"system_text_count": v["system_text_count"]} for m, v in rend.items()}
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip()
    out["gpu"] = q
    (WORK / "step1_validation.json").write_text(json.dumps(out, indent=2, default=str))
    show = {k: out[k] for k in ("lm_eval_version", "available", "ifeval_dependencies", "dataset_revisions",
                                "ifeval_scoring_code_identical_to_leaderboard", "ifeval_dataset", "token_lengths",
                                "rendering_checks", "gpu")}
    print(json.dumps(show, indent=1, default=str))
    print(B.groupby("task").size().to_dict())


if __name__ == "__main__":
    main()
