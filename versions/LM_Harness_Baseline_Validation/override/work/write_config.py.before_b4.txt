"""Write CONFIG.json from recorded artifacts (Harness results files, run records, manifest, environment)."""
from __future__ import annotations

import glob
import importlib.metadata as md
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "scripts"))
import hconfig as H  # noqa: E402


def main():
    res = {}
    for f in sorted(glob.glob(str(H.LOGS / "phaseA" / "*" / "*" / "results_*.json"))):
        j = json.load(open(f))
        res[Path(f).parts[-3]] = j
    runs = {g: json.loads((H.WORK / f"run_phaseA_{g}.json").read_text()) for g in H.GROUPS}
    gen_cfg = json.loads((Path(H.MODEL_PATH) / "generation_config.json").read_text())
    any_res = next(iter(res.values()))
    cfg = {
        "experiment": "LM Evaluation Harness baseline validation of Qwen2.5-3B-Instruct (no pressure prompts)",
        "variant": H.VARIANT,
        "status": ("Phase A run; Phase B NOT run (Phase A technical validation failed - see RESULTS.txt)"
                   if H.VARIANT == "official" else
                   "Phase A (overrides) passed; Phase B stopped: CUDA OOM in the MMLU group at batch 8 (see RESULTS.txt)"),
        "generation_overrides": ({} if H.VARIANT == "official" else {
            "mechanism": "lm-eval CLI --gen_kwargs (JSON), merged into the task's generation_kwargs by "
                         "simple_evaluate -> task.set_config(key='generation_kwargs', update=True)",
            "label": "model-compatible evaluation overrides, NOT the default benchmark settings",
            "original": {t: H.ORIGINAL_GEN_KWARGS[t] for t in H.GEN_OVERRIDES},
            "override_applied": H.GEN_OVERRIDES,
            "unchanged": "MMLU (all settings); questions, few-shot examples, prompt templates, gold answers, scoring",
            "eos_stopping": "HFLM appends the tokenizer EOS (<|im_end|>) to every stop list; generate() also stops on "
                            "generation_config eos_token_id [151645, 151643]"}),
        "harness": {"package": "lm_eval", "version": md.version("lm_eval"), "tag": H.HARNESS_TAG,
                    "commit": H.HARNESS_COMMIT, "source": "https://github.com/EleutherAI/lm-evaluation-harness",
                    "install": "non-editable install of src/lm-evaluation-harness[hf,math] into ./.venv"},
        "environment": {"python": sys.version.split()[0],
                        **{p: md.version(p) for p in ["torch", "transformers", "datasets", "accelerate",
                                                      "math-verify", "sympy", "numpy"]},
                        "venv": "isolated ./.venv; torch/transformers stack copied from the project's V1 venv "
                                "(read-only; V1 site-packages verified unchanged by checksum), Harness deps from PyPI",
                        "gpu": runs["mmlu"]["gpu"]},
        "model": {"path": H.MODEL_PATH, "hf_id": "Qwen/Qwen2.5-3B-Instruct", "revision": H.MODEL_REVISION,
                  "dtype": H.DTYPE, "backend": "hf (HFLM)", "num_parameters": any_res["config"]["model_num_parameters"],
                  "weights_sha256": runs["mmlu"]["weights_sha256_before"],
                  "weights_unchanged_after_runs": all(r["weights_unchanged"] for r in runs.values()),
                  "chat_template_sha256": any_res["chat_template_sha"],
                  "tokenizer_eos": any_res["tokenizer_eos_token"], "max_length": any_res["max_length"],
                  "generation_config_json": gen_cfg,
                  "generation_note": "The Harness passes do_sample=False (greedy) and leaves other fields to the model's "
                                     "generation_config.json; transformers therefore applies repetition_penalty=1.05 "
                                     "under greedy decoding (temperature/top_p/top_k ignored). Deterministic; not "
                                     "overridden, because the task YAMLs do not set it."},
        "invocations": {g: r["argv"] for g, r in runs.items()},
        "common_settings": {"apply_chat_template": True, "fewshot_as_multiturn": True, "system_instruction": None,
                            "batch_size": H.BATCH_SIZE,
                            "seeds": {k: any_res["config"][k] for k in ["random_seed", "numpy_seed", "torch_seed",
                                                                        "fewshot_seed"]},
                            "mmlu_num_fewshot": H.MMLU_FEWSHOT, "other_tasks_num_fewshot": "task YAML default",
                            "limit": H.LIMIT, "sample_selection": "first N docs of the test split in Harness order"},
        "tasks": {},
        "dataset_revisions": json.loads((H.WORK / "dataset_revisions.json").read_text()),
        "phaseA_runs": {g: {k: r[k] for k in ["wall_seconds", "peak_gpu_memory_reserved_gb",
                                              "peak_gpu_memory_allocated_gb"]} for g, r in runs.items()},
    }
    for g, j in res.items():
        for t, c in j["configs"].items():
            cfg["tasks"][t] = {"family": H.FAMILY[t], "version": j["versions"][t], "n_shot": j["n-shot"][t],
                               "dataset_path": c.get("dataset_path"), "dataset_name": c.get("dataset_name"),
                               "test_split": c.get("test_split"), "fewshot_split": c.get("fewshot_split"),
                               "fewshot_config": c.get("fewshot_config"), "output_type": c.get("output_type"),
                               "doc_to_text": c.get("doc_to_text"), "doc_to_target": c.get("doc_to_target"),
                               "description": c.get("description"), "target_delimiter": c.get("target_delimiter"),
                               "generation_kwargs": c.get("generation_kwargs"),
                               "effective_max_gen_toks": (c.get("generation_kwargs") or {}).get(
                                   "max_gen_toks", H.DEFAULT_MAX_GEN_TOKS) if c.get("output_type") == "generate_until"
                               else None,
                               "metric_list": c.get("metric_list"), "filter_list": c.get("filter_list"),
                               "scoring": H.SCORING[t], "task_hash": j["task_hashes"].get(t)}
    (H.OUT / "CONFIG.json").write_text(json.dumps(cfg, indent=2, default=str))
    print("CONFIG.json written")


if __name__ == "__main__":
    main()
