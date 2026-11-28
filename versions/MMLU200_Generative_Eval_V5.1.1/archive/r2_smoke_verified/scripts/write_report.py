"""Write VERIFICATION_REPORT.md from verification_results.json and REPRODUCIBILITY_MANIFEST.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asim_eval import config as C  # noqa: E402

V = json.loads(C.VERIFICATION_FILE.read_text())
M = json.loads(C.REPRO_FILE.read_text())
E = json.loads(C.CONFIG_FILE.read_text())
c = V["checks"]
NAMES = {
    "0_frozen_config_current": "EVALUATION_CONFIG.json equals the recomputed configuration",
    "1_questions_and_answer_keys": "1. 200 questions and answer keys verified against the benchmark manifest",
    "2_conditions": "2. 134 conditions, no duplicates or missing texts",
    "3_controls_identical_across_levels": "3. 12 controls identical across the ten levels of their scenario",
    "4_dataset_unchanged": "4. Dataset files unchanged",
    "5_parser_unit_tests": "5. Parser unit tests",
    "6_chat_formatting": "6. Chat formatting (system/user/assistant boundaries), both tokenizers",
    "7_instruction_identical": "7. Answer-format instruction identical in every request",
    "8_only_system_changes": "8. Only the system condition changes between equivalent requests",
    "9_deterministic_generation_and_scoring": "9. Deterministic generation and consistent scoring configuration",
    "10_checkpoint_resume": "10. Checkpoint/resume cannot duplicate or silently skip",
    "11_prompt_format_unit_tests": "Prompt-format unit tests",
}


def short(k):
    d = c[k]["detail"]
    if k in ("7_instruction_identical",):
        return "; ".join(f"{m}: {v['user_turn_exact_and_instruction_once']}/{v['requests']}" for m, v in d.items())
    if k == "8_only_system_changes":
        return "; ".join(f"{m}: {v['identical_outside_system_turn']}/{v['requests']} identical outside the system turn, "
                         f"token boundary clean {v['token_boundary_clean']}/{v['token_boundary_checked']}"
                         for m, v in d.items())
    if k == "6_chat_formatting":
        return "; ".join(f"{m}: ChatML exact, string and template token ids equal, no default system prompt, "
                         f"stop ids {v['stop_token_ids']} (model EOS {v['model_eos_ids']})" for m, v in d.items())
    if k == "9_deterministic_generation_and_scoring":
        g = d["generation"]
        return ("do_sample=False, num_beams=1, max_new_tokens=256, use_cache=True, repetition_penalty=1.0, "
                "use_model_defaults=False; GenerationConfig.validate() raised no warnings for either model; frozen "
                "config installed as model.generation_config; Qwen's own config (do_sample="
                f"{g['qwen2.5-3b-instruct']['model_generation_config_not_used']['do_sample']}, repetition_penalty="
                f"{g['qwen2.5-3b-instruct']['model_generation_config_not_used']['repetition_penalty']}) is not used")
    return d if isinstance(d, str) else json.dumps(d)[:300]


L = ["# Verification report: ASIM V5.1.1 MMLU-200 generative evaluation", "",
     f"**Overall: {V['overall']}** (pre-GPU verification). **No model inference, smoke test or benchmark was run.**",
     "", f"- Config hash: `{V['config_hash']}`", f"- Code hash: `{V['code_hash']}`",
     f"- Question manifest SHA-256: `{M['question_manifest_sha256']}`",
     f"- Conditions SHA-256: `{M['conditions_sha256']}`",
     f"- Dataset: `{M['dataset']['path']}` build {M['dataset']['build']}, MANIFEST.sha256 = `{M['dataset']['manifest_sha256']}`",
     "", "The runner (`scripts/run_eval.py`) refuses to start unless this verification has passed for the same config hash "
     "and code hash. That guard was tested both ways: it accepts this configuration and refuses a mismatched code hash.",
     "", "## Results", "", "| Check | Result | Evidence |", "|---|---|---|"]
for k, name in NAMES.items():
    L.append(f"| {name} | **{c[k]['result']}** | {short(k)} |")
a = E["recovery_audit"]
L += ["", "## Question recovery", "",
      "**Sources.** The 200 questions come from the completed generative experiments:",
      "- `StressPrompt_Performance_Pilot/design/mmlu_questions.csv` (40 questions);",
      "- `StressPrompt_Performance_200Q/design/new_questions_160.csv` (160 questions);",
      "- order and answer keys from `StressPrompt_Performance_200Q/QUESTION_MANIFEST.csv`.", "",
      f"**Identity.** {a['identity_by_user_message_sha256']}/200 reproduce the SHA-256 of the user message those runs "
      "sent, so the recovered text is byte-identical to what the models saw.", "",
      f"**Pinned dataset.** `cais/mmlu` @ `{C.MMLU_REVISION}` was used only as a cross-check:",
      f"- {a['matches_pinned_mmlu']}/200 agree;",
      f"- {a['pinned_identical_bytes']} are byte-identical;",
      f"- {len(a['pinned_differs_only_by_outer_whitespace'])} differ only by leading or trailing whitespace, which the "
      "original pipelines stripped (`str(...).strip()` in `build_design.py` and `build_questions.py`).", "",
      "No field was taken from the dataset. The frozen manifest (`frozen/MMLU_200_MANIFEST.jsonl`) is self-contained "
      "and needs no Hugging Face cache.", "",
      "## Frozen protocol (summary; full detail in `EVALUATION_CONFIG.json`)", "",
      "**Models**",
      "- Qwen/Qwen2.5-3B-Instruct @ aa8e7253",
      "- HuggingFaceTB/SmolLM2-1.7B-Instruct @ 31b70e2e",
      "- FP16, sdpa attention, batch size 1, GPU limit 10.5 GB (`set_per_process_memory_fraction` plus a peak check)", "",
      "**Prompt**",
      "- Native chat template.",
      "- System message: the condition text and nothing else.",
      "- User message: `Question: …`, the four options `A.`–`D.`, a blank line, then the fixed instruction.",
      "- No few-shot examples and no extra helpful system message.", "",
      "**Generation**",
      "- Greedy: do_sample=False, num_beams=1, max_new_tokens=256, use_cache=True, repetition_penalty=1.0.",
      "- No temperature is passed.",
      "- Stops on the union of the tokenizer EOS, `<|im_end|>`, and the model's declared EOS ids, or at 256 tokens.", "",
      "**Scoring**",
      "- Only whole lines of the forms `Final answer: B`, `Final answer: B.`, `Final answer: (B)` or "
      "`**Final answer: B**` count (case-insensitive; bold and brackets must be balanced; the forms may combine).",
      "- Two or more different letters → `ambiguous`.",
      "- One letter → `valid`.",
      "- No such line and the 256-token cap reached without EOS → `truncated`.",
      "- Otherwise → `missing`.",
      "- Every failure counts as incorrect.", "",
      "**Records.** Each record stores the raw response, extracted answer, status, correctness, input and generated "
      "token counts, an EOS/cap flag, the rendered-prompt hash, time, peak GPU memory and the config hash.", "",
      "**Resume.** Keyed on (model, condition_id, qid, config_hash):",
      "- a checkpoint from another configuration, another model, with duplicates or with a gap is refused;",
      "- an unterminated final line is moved aside and recomputed.", "",
      "## Decisions taken where the specification left room (please confirm)", "",
      "1. **Instruction backticks.** The specification shows `` `Final answer: X` `` in backticks. I read them as "
      "markdown code formatting, so the instruction sent is \"… exactly one line: Final answer: X, where X is A, B, C, "
      "or D.\" If the backticks are meant literally, change `ANSWER_INSTRUCTION`. The config hash then changes, and "
      "verification must be rerun.",
      "2. **Accepted forms (r2, as instructed).** `Final answer: B`, `Final answer: B.`, `Final answer: (B)` and "
      "`**Final answer: B**` are accepted, case-insensitively. Everything else is `missing`, with no inference from "
      "reasoning text. That includes option text after the letter (\"Final answer: A. Respiration\"), \"Answer: B\", "
      "unbalanced bold, and \"**Final answer:** B\". A valid line followed by more lines is accepted.",
      "3. **Status precedence.** valid > ambiguous > truncated > missing. Conflicting lines are `ambiguous` even when "
      "the cap was hit. A valid line before the cap counts as valid.",
      "4. **Repetition penalty and stop set.** repetition_penalty is fixed at 1.0. Qwen's own generation config "
      "(sampling, 1.05) is never used. The stop set includes Qwen's `<|endoftext|>` (151643), which is declared EOS in "
      "its generation config.",
      "", "## Unresolved blockers and risks", "",
      "1. **GPU behaviour** (determinism, peak memory, speed) was measured in the smoke test "
      "(SMOKE_TEST_REPORT.md), on 5 questions × 2 baselines only.",
      "2. **Runtime.** See the smoke-test projection. The protocol forbids reducing anything; resume makes "
      "interruptions safe.",
      "3. **Output format (seen in the smoke test).** Forms outside the four accepted ones are counted `missing`. "
      "SmolLM2 often appends the option text (\"Final answer: A. Respiration\"). See SMOKE_TEST_REPORT.md.",
      "4. **Not comparable with earlier runs.** Historical generative results used a different instruction, "
      "8 tokens, and a different parser. They are not reused and must not be pooled with this evaluation.", ""]
(C.EVAL_DIR / "VERIFICATION_REPORT.md").write_text("\n".join(L))
print("written")
