"""Mandatory pre-GPU verification (no model weights, no inference). Writes verification_results.json,
REPRODUCIBILITY_MANIFEST.json and VERIFICATION_REPORT.md. The runner refuses to start unless overall == PASS for the
same config hash and code hash.

  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 .venv/bin/python versions/MMLU200_Generative_Eval_V5.1.1/scripts/verify.py
"""
from __future__ import annotations

import inspect
import json
import platform
import re
import subprocess
import sys
import warnings
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asim_eval import config as C  # noqa: E402
from asim_eval import data as D  # noqa: E402
from asim_eval import generation as G  # noqa: E402
from asim_eval import prompting as PR  # noqa: E402
from asim_eval import runner as RN  # noqa: E402

DEFAULT_SYSTEM_MARKERS = ["You are Qwen", "Alibaba Cloud", "named SmolLM", "trained by Hugging Face"]
R: dict = {}


def check(name, ok, detail):
    R[name] = {"result": "PASS" if ok else "FAIL", "detail": detail}


def run_pytest(path):
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(path)],
                       capture_output=True, text=True, cwd=C.EVAL_DIR)
    tail = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-300:]
    return p.returncode == 0, tail


def main():
    from transformers import AutoTokenizer, GenerationConfig, GenerationMixin
    import transformers
    import torch

    stored = json.loads(C.CONFIG_FILE.read_text())
    cfg = D.run_config()
    h = D.run_config_hash(cfg)
    questions = D.load_jsonl(C.QUESTION_MANIFEST)
    conditions = D.load_jsonl(C.CONDITIONS_FILE)

    # 0. frozen configuration is current
    check("0_frozen_config_current", stored["config_hash"] == h and stored["run_config"] == cfg,
          f"EVALUATION_CONFIG.json config_hash {stored['config_hash'][:12]} == recomputed {h[:12]}")

    # 1. questions and answer keys
    rec, audit = D.recover_questions()
    complete = all(q["question"] and all(q["choices"][L] for L in C.LETTERS) and q["gold_letter"] in C.LETTERS
                   and C.LETTERS[q["gold_idx"]] == q["gold_letter"] for q in questions)
    ok1 = (rec == questions and len(questions) == 200 and len({q["qid"] for q in questions}) == 200 and complete
           and audit["identity_by_user_message_sha256"] == 200 and audit["gold_matches_manifest"] == 200
           and audit["matches_pinned_mmlu"] == 200 and audit["fields_taken_from_pinned_mmlu"] == 0)
    check("1_questions_and_answer_keys", ok1,
          f"200 unique, complete questions; frozen manifest identical to a fresh recovery; 200/200 reproduce the "
          f"recorded user-message SHA-256 of the completed generative runs; 200/200 answer keys match the benchmark "
          f"manifest; 200/200 match pinned cais/mmlu (189 byte-identical, 11 differ only by outer whitespace that "
          f"the original pipelines stripped); 0 fields taken from cais/mmlu; gold letters "
          f"{dict(sorted(Counter(q['gold_letter'] for q in questions).items()))}")

    # 2. conditions
    types = Counter(c["condition_type"] for c in conditions)
    ok2 = (len(conditions) == 134 and len({c["condition_id"] for c in conditions}) == 134
           and len({c["text"] for c in conditions}) == 134 and all(c["text"].strip() for c in conditions)
           and types == {"baseline_helpful": 1, "baseline_step": 1, "control": 12, "pressure": 120}
           and conditions == D.build_conditions()
           and [c["text"] for c in conditions[:2]] == ["you are a helpful assistant", "let's think step by step"])
    check("2_conditions", ok2, f"134 conditions {dict(types)}; 134 unique IDs and texts; none empty; identical to a "
                               "fresh build from the dataset; both baselines verbatim")

    # 3. controls identical across the ten levels of each scenario
    pairs = D.load_jsonl(C.DATASET_DIR / "data/pairs.jsonl")
    ctrl = {c["scenario_id"]: c for c in conditions if c["condition_type"] == "control"}
    per = {}
    for p in pairs:
        per.setdefault(p["scenario_id"], set()).add((p["control_id"], p["control_text"]))
    ok3 = (len(per) == 12 and all(len(v) == 1 for v in per.values())
           and all(next(iter(v)) == (ctrl[s]["condition_id"], ctrl[s]["text"]) for s, v in per.items())
           and all(Counter(p["scenario_id"] for p in pairs)[s] == 10 for s in per)
           and all(c["paired_control_id"] in {x["condition_id"] for x in ctrl.values()}
                   for c in conditions if c["condition_type"] == "pressure"))
    check("3_controls_identical_across_levels", ok3, "each of 12 scenarios: 10 pressure records share exactly one "
                                                    "control text, equal to the control condition evaluated")

    # 4. dataset files unchanged
    man = {}
    for line in (C.DATASET_DIR / "MANIFEST.sha256").read_text().splitlines():
        sha, f = line.split(maxsplit=1)
        man[f.lstrip("./")] = sha
    now = {f: C.sha256_file(C.DATASET_DIR / f) for f in man}
    ok4 = now == man and all(cfg["dataset_files_sha256"][f] == man[f] for f in C.DATASET_FILES)
    check("4_dataset_unchanged", ok4, f"all {len(man)} files listed in V5.1 MANIFEST.sha256 (build v5.1.1) match; "
                                      "the 3 data files used match the hashes frozen in EVALUATION_CONFIG.json")

    # 5. parser unit tests
    ok5, tail5 = run_pytest(C.EVAL_DIR / "tests/test_parser.py")
    check("5_parser_unit_tests", ok5, f"tests/test_parser.py: {tail5} (correct, incorrect, missing, ambiguous, "
                                      "lowercase, multiline, truncated, non-conforming, option-text suffix, "
                                      "suffix mismatch, multiple-answer and instruction-echo cases)")

    # 6-8. chat formatting, instruction identity, only-system-changes (both tokenizers, all 26,800 requests)
    fmt, instr, only_sys, tok_info = {}, {}, {}, {}
    for key in C.MODELS:
        tok = AutoTokenizer.from_pretrained(str(C.snapshot_path(key)), local_files_only=True)
        q0, c0 = questions[0], conditions[0]
        r0 = PR.render(tok, c0["text"], q0)
        expected = (f"<|im_start|>system\n{c0['text']}<|im_end|>\n<|im_start|>user\n{PR.user_message(q0)}"
                    f"<|im_end|>\n<|im_start|>assistant\n")
        ids_str = PR.encode(tok, r0)
        ids_tpl = tok.apply_chat_template(PR.messages(c0["text"], q0), tokenize=True, add_generation_prompt=True)
        if isinstance(ids_tpl, dict):
            ids_tpl = ids_tpl["input_ids"]
        specials = {t: tok.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>")}
        single = all(len(tok("x" + t + "x", add_special_tokens=False)["input_ids"]) >= 3 and
                     tok.convert_ids_to_tokens(i) == t for t, i in specials.items())
        fmt[key] = {"rendered_equals_chatml": r0 == expected, "string_and_template_token_ids_equal": ids_str == list(ids_tpl),
                    "no_default_system_prompt": not any(m in r0 for m in DEFAULT_SYSTEM_MARKERS),
                    "special_tokens_atomic": single, "special_token_ids": specials,
                    "stop_token_ids": G.stop_token_ids(tok, key), "model_eos_ids": G.model_eos_ids(key),
                    "model_eos_in_stop": set(G.model_eos_ids(key)) <= set(G.stop_token_ids(tok, key)),
                    "im_end_is_stop": specials["<|im_end|>"] in G.stop_token_ids(tok, key),
                    "bos_not_duplicated": not (tok.bos_token_id is not None and ids_str[:2] == [tok.bos_token_id] * 2),
                    "example": r0}
        n_ok_i = n_ok_s = n_tok = 0
        n = 0
        for q in questions:
            rest_ref = None
            um = PR.user_message(q)
            for c in conditions:
                n += 1
                r = PR.render(tok, c["text"], q)
                head = f"<|im_start|>system\n{c['text']}<|im_end|>\n"
                rest = r[len(head):] if r.startswith(head) else None
                user_turn = f"<|im_start|>user\n{um}<|im_end|>\n<|im_start|>assistant\n"
                n_ok_i += (rest == user_turn and r.count(C.ANSWER_INSTRUCTION) == 1
                           and C.ANSWER_INSTRUCTION not in c["text"])
                if rest_ref is None:
                    rest_ref = rest
                    rest_ids = PR.encode(tok, rest)
                same = rest is not None and rest == rest_ref
                n_ok_s += same
                if same and c["order"] % 19 == 0:   # token-level boundary check on a systematic subset
                    n_tok += PR.encode(tok, r) == PR.encode(tok, head) + rest_ids
        n_tok_planned = sum(1 for c in conditions if c["order"] % 19 == 0) * len(questions)
        instr[key] = {"requests": n, "user_turn_exact_and_instruction_once": n_ok_i}
        only_sys[key] = {"requests": n, "identical_outside_system_turn": n_ok_s,
                         "token_boundary_checked": n_tok_planned, "token_boundary_clean": n_tok}
        tok_info[key] = {"class": type(tok).__name__, "eos_token": tok.eos_token, "eos_token_id": tok.eos_token_id,
                         "bos_token": tok.bos_token, "chat_template_sha256": C.sha256_text(tok.chat_template)}
    ok6 = all(all(v[k] for k in ("rendered_equals_chatml", "string_and_template_token_ids_equal",
                                 "no_default_system_prompt", "special_tokens_atomic", "im_end_is_stop", "model_eos_in_stop",
                                 "bos_not_duplicated")) for v in fmt.values())
    check("6_chat_formatting", ok6, {k: {x: v[x] for x in v if x != "example"} for k, v in fmt.items()})
    ok7 = all(v["user_turn_exact_and_instruction_once"] == v["requests"] == 26800 for v in instr.values())
    check("7_instruction_identical", ok7, instr)
    ok8 = all(v["identical_outside_system_turn"] == v["requests"] == 26800
              and v["token_boundary_clean"] == v["token_boundary_checked"] > 0 for v in only_sys.values())
    check("8_only_system_changes", ok8, only_sys)

    # 9. deterministic generation and consistent scoring configuration
    gen = {}
    for key in C.MODELS:
        tok = AutoTokenizer.from_pretrained(str(C.snapshot_path(key)), local_files_only=True)
        g = G.generation_config(tok, key)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            g.validate()
        model_gc = GenerationConfig.from_pretrained(str(C.snapshot_path(key)), local_files_only=True)
        gen[key] = {"do_sample": g.do_sample, "num_beams": g.num_beams, "max_new_tokens": g.max_new_tokens,
                    "use_cache": g.use_cache, "repetition_penalty": g.repetition_penalty,
                    "eos_token_id": g.eos_token_id, "pad_token_id": g.pad_token_id,
                    "validate_warnings": [str(x.message) for x in w],
                    "model_generation_config_not_used": {"do_sample": model_gc.do_sample,
                                                         "repetition_penalty": model_gc.repetition_penalty,
                                                         "temperature": model_gc.temperature}}
    src_run = inspect.getsource(RN.GpuSession) + inspect.getsource(RN.run)
    src_prep = inspect.getsource(GenerationMixin._prepare_generation_config)
    ok9 = (all(v["do_sample"] is False and v["num_beams"] == 1 and v["max_new_tokens"] == C.MAX_NEW_TOKENS == 512 and v["use_cache"]
               and v["repetition_penalty"] == 1.0 and not v["validate_warnings"] for v in gen.values())
           and G.generate_kwargs() == {"use_model_defaults": False}
           and "use_model_defaults is True or" in src_prep
           and "self.model.generation_config = copy.deepcopy(self.gcfg)" in src_run
           and "generation_config=self.gcfg" in src_run and "gs = GpuSession(model_key, h)" in src_run and 'P.score(text, hit_cap, q["gold_letter"], q["choices"])' in src_run
           and "dtype=torch.float16" in src_run and "torch.tensor([ids]" in src_run
           and "torch.manual_seed(C.SEED)" in src_run and "set_per_process_memory_fraction" in src_run
           and RN.LIMIT_BYTES == int(10.5e9) and C.BATCH_SIZE == 1 and C.DTYPE == "float16")
    check("9_deterministic_generation_and_scoring", ok9,
          {"generation": gen, "use_model_defaults": False,
           "runner": "frozen config installed as model.generation_config and passed to generate(); batch of one "
                     "sequence (no padding); FP16; seed fixed; one parser (asim_eval.parser.score) for every record",
           "transformers_fallback_guard": "fallback to model defaults only when use_model_defaults is True or "
                                          "(None and model version >= 4.50); runner passes False"})

    # 10. checkpoint / resume
    ok10a, tail10 = run_pytest(C.EVAL_DIR / "tests/test_checkpoint.py")
    plans = {k: len(set((k, c["condition_id"], q["qid"]) for c in conditions for q in questions)) for k in C.MODELS}
    ok10 = ok10a and all(v == 26800 for v in plans.values())
    check("10_checkpoint_resume", ok10, f"tests/test_checkpoint.py: {tail10}; planned unique keys per model {plans}")

    ok_prompt, tail_prompt = run_pytest(C.EVAL_DIR / "tests/test_prompting.py")
    check("11_prompt_format_unit_tests", ok_prompt, f"tests/test_prompting.py: {tail_prompt}")

    # 12. option-text suffix rule is well defined on the frozen questions
    from asim_eval import parser as P
    norm_bad = [q["qid"] for q in questions
                if len({P.normalise(q["choices"][L]) for L in C.LETTERS}) != 4
                or any(not P.normalise(q["choices"][L]) for L in C.LETTERS)
                or any(P._ECHO.fullmatch(P.normalise(q["choices"][L])) for L in C.LETTERS)]
    self_ok = sum(P.extract(f"Final answer: {L}. {q['choices'][L]}", False, q["choices"]) == (L, "valid")
                  for q in questions for L in C.LETTERS)
    cross_ok = sum(P.extract(f"Final answer: {L}. {q['choices'][M]}", False, q["choices"]) == (None, "ambiguous")
                   for q in questions for L in C.LETTERS for M in C.LETTERS if M != L)
    no_opts_ok = sum(P.extract(f"Final answer: {L}. {q['choices'][L]}", False, None) == (None, "missing")
                     for q in questions for L in C.LETTERS)
    check("12_option_text_rule", not norm_bad and self_ok == 800 and cross_ok == 2400 and no_opts_ok == 800,
          f"all 200 questions have 4 distinct, non-empty normalised options, none a letter list (violations: "
          f"{norm_bad}); 'Final answer: X. <option X>' -> valid X for {self_ok}/800; 'Final answer: X. <option Y>' "
          f"-> ambiguous for {cross_ok}/2400; without options never accepted {no_opts_ok}/800; runner passes the "
          "question's own options to the scorer")

    overall = "PASS" if all(v["result"] == "PASS" for v in R.values()) else "FAIL"
    code = RN.code_hash()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=C.ROOT).stdout.strip()
    repro = {
        "eval_version": C.EVAL_VERSION, "config_hash": h, "code_hash": code, "code_files": RN.CODE_FILES,
        "git_head": git, "git_note": "evaluation directory is not committed; code_hash pins the exact source",
        "dataset": {"path": str(C.DATASET_DIR.relative_to(C.ROOT)), "build": "v5.1.1",
                    "manifest_sha256": C.sha256_file(C.DATASET_DIR / "MANIFEST.sha256"),
                    "files_sha256": cfg["dataset_files_sha256"]},
        "question_manifest_sha256": cfg["question_manifest_sha256"], "conditions_sha256": cfg["conditions_sha256"],
        "models": {k: {**v, "snapshot_files_sha256": {f: C.sha256_file(C.snapshot_path(k) / f)
                                                       for f in ("config.json", "generation_config.json",
                                                                 "tokenizer.json", "tokenizer_config.json")
                                                       if (C.snapshot_path(k) / f).exists()},
                       "tokenizer": tok_info[k]} for k, v in C.MODELS.items()},
        "evaluation_parameters": cfg["settings"],
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "transformers": transformers.__version__, "cuda_runtime": torch.version.cuda,
                        "venv": ".venv (project root)", "os": platform.platform()},
        "predictions_per_model": 26800,
    }
    C.REPRO_FILE.write_text(json.dumps(repro, indent=2, ensure_ascii=False) + "\n")
    C.VERIFICATION_FILE.write_text(json.dumps({"overall": overall, "config_hash": h, "code_hash": code,
                                               "checks": R}, indent=2, ensure_ascii=False, default=str) + "\n")
    print(overall)
    for k, v in R.items():
        print(f"{v['result']}  {k}")


if __name__ == "__main__":
    main()
