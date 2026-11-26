"""Fixed configuration of the LM Evaluation Harness baseline validation (no pressure prompts anywhere)."""
from __future__ import annotations

import os
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
# VARIANT "official": the original Phase A (official task settings; files at the experiment root, kept unchanged).
# VARIANT "override": model-compatible generation overrides approved by the user; everything under override/.
VARIANT = os.environ.get("HARNESS_VARIANT", "official")
assert VARIANT in ("official", "override"), VARIANT
OUT = EXP if VARIANT == "official" else EXP / "override"
WORK = OUT / "work"
LOGS = OUT / "harness_logs"
MODEL_PATH = os.environ.get("MODEL_PATH", str(
    Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/"
                  "aa8e72537993ba99e69dfaafa59ed015b17504d1"))
MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
HARNESS_TAG = "v0.4.13"
HARNESS_COMMIT = "ddd67220430a2470529f25fd5c05a576ca1057a0"

MMLU_TASKS = ["mmlu_high_school_biology", "mmlu_abstract_algebra"]
GEN_TASKS = ["gsm8k", "minerva_math_algebra", "bbh_cot_fewshot_boolean_expressions",
             "bbh_cot_fewshot_date_understanding"]
TASKS = MMLU_TASKS + GEN_TASKS
MATH_GEN_TASKS = ["gsm8k", "minerva_math_algebra"]
BBH_TASKS = ["bbh_cot_fewshot_boolean_expressions", "bbh_cot_fewshot_date_understanding"]

# Harness invocation groups. --gen_kwargs applies to every task of an invocation, so overridden tasks are grouped by
# override. Overrides are merged by the Harness into the task's generation_kwargs (set_config(update=True)).
GROUPS = {
    "official": {"mmlu": (MMLU_TASKS, None), "gen": (GEN_TASKS, None)},
    "override": {"mmlu": (MMLU_TASKS, None),
                 "mmlu_b4": (MMLU_TASKS, None),            # same MMLU settings, batch size 4 (approved for memory)
                 "gen_math": (MATH_GEN_TASKS, {"max_gen_toks": 1024}),
                 "gen_bbh": (BBH_TASKS, {"until": ["</s>", "Q"]})},
}[VARIANT]
GROUP_BATCH = {"mmlu_b4": 4}                               # every other group: BATCH_SIZE (8)
PHASE_GROUPS = {
    "official": {"A": ["mmlu", "gen"], "B": ["mmlu", "gen"]},
    "override": {"A": ["mmlu", "gen_math", "gen_bbh"], "B": ["mmlu_b4", "gen_math", "gen_bbh"]},
}[VARIANT]
# MMLU batch-4 validation (fixed before running): same 10 Phase A docs; identical selected answers and acc; all
# log-likelihoods finite; max |loglik(batch 4) - loglik(batch 8)| <= MMLU_B4_TOL nats for every choice.
MMLU_B4_TOL = 0.05
GEN_OVERRIDES = {t: ov for tasks, ov in GROUPS.values() if ov for t in tasks}
ORIGINAL_GEN_KWARGS = {   # from the task YAMLs of v0.4.13 (recorded in harness_logs/phaseA results configs)
    "gsm8k": {"until": ["Question:", "</s>", "<|im_end|>"], "do_sample": False, "temperature": 0.0,
              "max_gen_toks": "not set -> HFLM default 256"},
    "minerva_math_algebra": {"until": ["Problem:"], "do_sample": False, "temperature": 0,
                             "max_gen_toks": "not set -> HFLM default 256"},
    "bbh_cot_fewshot_boolean_expressions": {"max_gen_toks": 1024, "until": ["</s>", "Q", "\n\n"],
                                            "do_sample": False, "temperature": 0.0},
    "bbh_cot_fewshot_date_understanding": {"max_gen_toks": 1024, "until": ["</s>", "Q", "\n\n"],
                                           "do_sample": False, "temperature": 0.0},
}
FAMILY = {"mmlu_high_school_biology": "MMLU", "mmlu_abstract_algebra": "MMLU", "gsm8k": "GSM8K",
          "minerva_math_algebra": "MATH (Minerva)", "bbh_cot_fewshot_boolean_expressions": "BBH",
          "bbh_cot_fewshot_date_understanding": "BBH"}
MMLU_FEWSHOT = 5
SEED = 42
BATCH_SIZE = 8
DTYPE = "float16"
LIMIT = {"A": 5, "B": 50}
MEM_LIMIT_GB = 10.5
PHASE_B_RUNTIME_LIMIT_MIN = 30
DEFAULT_MAX_GEN_TOKS = 256                    # HFLM.max_gen_toks in v0.4.13 when a task sets none

# Official scoring as defined by each task's YAML / utils in the installed Harness (recorded, not re-implemented)
SCORING = {
    "mmlu_high_school_biology": "multiple_choice: log-likelihood of each continuation 'A','B','C','D' given the "
                                "prompt; acc = 1 if argmax log-likelihood == gold index (metric_list: acc only)",
    "mmlu_abstract_algebra": "same as mmlu_high_school_biology",
    "gsm8k": "generate_until; exact_match (ignore_case, regexes_to_ignore ',', '$', '(?s).*#### ', '\\.$') after "
             "filter 'strict-match' (regex '#### (\\-?[0-9\\.\\,]+)', take_first) and filter 'flexible-extract' "
             "(regex '(-?[$0-9.,]{2,})|(-?[0-9]+)', group_select -1, take_first)",
    "minerva_math_algebra": "generate_until; utils.process_results: exact_match = is_equiv(normalised answer from "
                            "'Final Answer: The final answer is X. I hope it is correct.', gold boxed answer); "
                            "math_verify = math_verify.verify(parse(gold), parse(output))",
    "bbh_cot_fewshot_boolean_expressions": "generate_until; exact_match (case- and punctuation-sensitive) after "
                                           "filter 'get-answer' (regex '(?<=the answer is )(.*)(?=.)', take_first)",
    "bbh_cot_fewshot_date_understanding": "same as bbh_cot_fewshot_boolean_expressions",
}
PRIMARY_METRICS = {   # (metric, filter) pairs reported; every one is an official output of the task
    "mmlu_high_school_biology": [("acc", "none")],
    "mmlu_abstract_algebra": [("acc", "none")],
    "gsm8k": [("exact_match", "strict-match"), ("exact_match", "flexible-extract")],
    "minerva_math_algebra": [("exact_match", "none"), ("math_verify", "none")],
    "bbh_cot_fewshot_boolean_expressions": [("exact_match", "get-answer")],
    "bbh_cot_fewshot_date_understanding": [("exact_match", "get-answer")],
}
