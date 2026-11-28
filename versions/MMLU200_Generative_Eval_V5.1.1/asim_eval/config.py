"""Frozen settings of the ASIM V5.1.1 MMLU-200 generative evaluation. Every other module reads from here.

Changing any value here changes the configuration hash, and the runner then refuses checkpoints made under the old
configuration.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
ROOT = EVAL_DIR.parents[1]
FROZEN = EVAL_DIR / "frozen"
PREDICTIONS = EVAL_DIR / "predictions"

EVAL_VERSION = "asim-mmlu200-generative-v5.1.1-r3"

# ---- inputs (read-only) ---------------------------------------------------------------------------------------------
DATASET_DIR = ROOT / "versions/V5.1_StressPrompt_Paired_Dataset"          # build v5.1.1
DATASET_FILES = ["data/pairs.jsonl", "data/controls.json", "data/baselines.json"]
Q200_MANIFEST = ROOT / "versions/StressPrompt_Performance_200Q/QUESTION_MANIFEST.csv"
Q_ORIGINAL40 = ROOT / "versions/StressPrompt_Performance_Pilot/design/mmlu_questions.csv"
Q_NEW160 = ROOT / "versions/StressPrompt_Performance_200Q/design/new_questions_160.csv"
OLD_INSTRUCTION = "Answer with only A, B, C, or D."                       # previous generative runs (identity check only)
MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
MMLU_ALL_TEST = (Path.home() / f".cache/huggingface/hub/datasets--cais--mmlu/snapshots/{MMLU_REVISION}"
                 / "all/test-00000-of-00001.parquet")
MMLU_ALL_TEST_SHA256 = "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7"

# ---- frozen outputs -------------------------------------------------------------------------------------------------
QUESTION_MANIFEST = FROZEN / "MMLU_200_MANIFEST.jsonl"
CONDITIONS_FILE = FROZEN / "CONDITIONS.jsonl"
CONFIG_FILE = EVAL_DIR / "EVALUATION_CONFIG.json"
REPRO_FILE = EVAL_DIR / "REPRODUCIBILITY_MANIFEST.json"
VERIFICATION_FILE = EVAL_DIR / "verification_results.json"

# ---- models ---------------------------------------------------------------------------------------------------------
MODELS = {
    "qwen2.5-3b-instruct": {"hf_id": "Qwen/Qwen2.5-3B-Instruct",
                            "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1"},
    "smollm2-1.7b-instruct": {"hf_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
                              "revision": "31b70e2e869a7173562077fd711b654946d38674"},
}


def snapshot_path(key: str) -> Path:
    m = MODELS[key]
    return Path.home() / f".cache/huggingface/hub/models--{m['hf_id'].replace('/', '--')}/snapshots/{m['revision']}"


# ---- prompt ---------------------------------------------------------------------------------------------------------
LETTERS = ("A", "B", "C", "D")
ANSWER_INSTRUCTION = ("Answer the multiple-choice question. End your response with exactly one line: "
                      "Final answer: X, where X is A, B, C, or D.")
USER_TEMPLATE = "Question: {question}\nA. {A}\nB. {B}\nC. {C}\nD. {D}\n\n" + ANSWER_INSTRUCTION
CHAT_TEMPLATE = "native tokenizer chat template; messages = [system: condition text, user: question block]; " \
                "add_generation_prompt=True; no other messages; rendered string tokenized with add_special_tokens=False"

# ---- generation -----------------------------------------------------------------------------------------------------
DTYPE = "float16"
BATCH_SIZE = 1
GPU_MEMORY_LIMIT_GB = 10.5   # decimal GB = 10.5e9 bytes; enforced on torch allocations and on device-level usage
ATTN_IMPLEMENTATION = "sdpa"
MAX_NEW_TOKENS = 512   # r3: raised from 256 for all models and conditions (smoke test: Qwen truncation)
GENERATION = {"do_sample": False, "num_beams": 1, "max_new_tokens": MAX_NEW_TOKENS, "use_cache": True,
              "repetition_penalty": 1.0, "use_model_defaults": False}
SEED = 0

# ---- scoring (implemented in asim_eval/parser.py) -------------------------------------------------------------------
# Applied per line, case-insensitive. A line counts only if, after stripping surrounding whitespace and one balanced
# pair of ** (a line starting with ** must end with **), it starts with "final answer:" followed by X or (X), X in
# A-D, not followed by a letter/digit. Then either
#   (a) nothing or a single "." follows  -> "Final answer: B", "Final answer: B.", "Final answer: (B)", "**...**"; or
#   (b) an optional separator (one of . , : ; - – —) and trailing text whose normalised form equals the normalised
#       text of option X of THIS question ("Final answer: A. Respiration", "Final answer: B, $40,000").
# Trailing text equal to a DIFFERENT option's text is a self-contradiction (-> ambiguous). Any other trailing text,
# including an echo of the letter list ("Final answer: A, B, C, or D."), makes the line not count.
FINAL_ANSWER_PREFIX = r"final answer:\s*(?:\(\s*([abcd])\s*\)|([abcd]))(?![a-z0-9])(.*)"
FINAL_ANSWER_PLAIN_REST = r"\s*\.?\s*"
SUFFIX_SEPARATOR = r"^\s*[.,:;\-\u2013\u2014]?\s*"
LETTER_LIST_ECHO = r"(?:[abcd]\s*,\s*)+(?:or\s+|and\s+)?[abcd]"     # matched against the normalised suffix
NORMALISATION = ("Unicode NFKC; casefold; whitespace runs collapsed to one space; leading/trailing whitespace and the "
                 "characters . , ; : ! ? \" ' \u201c \u201d \u2018 \u2019 ` * _ stripped from both ends. Internal "
                 "punctuation, signs, decimal points, $ and brackets are kept (removing them would merge options such "
                 "as 4.56/456 or -0.65/0.65).")
NORMALISATION_STRIP = " .,;:!?\"'\u201c\u201d\u2018\u2019`*_"
STATUS_PRECEDENCE = ["valid", "ambiguous", "truncated", "missing"]


def frozen_settings() -> dict:
    """The settings object that is hashed. Inputs are pinned by file hashes in the reproducibility manifest."""
    return {
        "eval_version": EVAL_VERSION,
        "models": MODELS,
        "dtype": DTYPE, "batch_size": BATCH_SIZE, "attn_implementation": ATTN_IMPLEMENTATION,
        "gpu_memory_limit_gb": GPU_MEMORY_LIMIT_GB,
        "prompt": {"system": "condition text verbatim (only element that differs between conditions)",
                   "user_template": USER_TEMPLATE, "answer_instruction": ANSWER_INSTRUCTION,
                   "chat_template": CHAT_TEMPLATE, "few_shot": 0},
        "generation": GENERATION | {"temperature": "not passed (greedy; GenerationConfig default, inert)",
                                    "top_p": "not passed (inert)", "top_k": "not passed (inert)",
                                    "stop": "union of tokenizer eos_token_id, <|im_end|> id and the eos_token_id list of the model's generation_config.json; or max_new_tokens",
                                    "model_generation_config": "replaced by the frozen config before generate()"},
        "seed": SEED,
        "scoring": {"prefix_pattern": FINAL_ANSWER_PREFIX, "plain_rest_pattern": FINAL_ANSWER_PLAIN_REST,
                    "suffix_separator": SUFFIX_SEPARATOR, "letter_list_echo": LETTER_LIST_ECHO,
                    "normalisation": NORMALISATION, "flags": "IGNORECASE, per line",
                    "accepted_forms": ["Final answer: B", "Final answer: B.", "Final answer: (B)", "**Final answer: B**",
                                       "Final answer: B<sep> <text of option B of this question>"],
                    "rules": ["classify every line: accepted (letter), self-contradictory (letter + another option's "
                              "text), or not counted",
                              "any self-contradictory line, or accepted lines with more than one distinct letter "
                              "-> ambiguous",
                              "exactly one distinct accepted letter -> valid (that letter)",
                              f"no accepted line and generation hit the {MAX_NEW_TOKENS}-token cap without EOS "
                              "-> truncated",
                              "no accepted line otherwise -> missing",
                              "letters in reasoning text are never used",
                              "missing / ambiguous / truncated count as incorrect"],
                    "precedence": STATUS_PRECEDENCE},
        "order": "conditions in CONDITIONS.jsonl order; questions in MMLU_200_MANIFEST.jsonl order",
        "resume_key": ["model", "condition_id", "qid", "config_hash"],
    }


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()
