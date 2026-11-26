"""Write CONFIG.json: the fixed protocol, artifact hashes and run statistics (no computation of results)."""
from __future__ import annotations

import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import qconfig as C  # noqa: E402

PC = C.PC


def h(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    pilot_cfg = json.loads((C.PILOT / "CONFIG.json").read_text())
    smoke = json.loads((C.WORK / "smoke_report.json").read_text())
    inv = json.loads((C.WORK / "inference_summary.json").read_text())["invocations"]
    audit = json.loads(C.DESIGN_AUDIT.read_text())
    cfg = {
        "experiment": "StressPrompt-style task-performance experiment, 200 MMLU questions: continuation of "
                      "versions/StressPrompt_Performance_Pilot (same model, prompts, controls, template, decoding, "
                      "parser); 160 questions added, the pilot's 10,840 answers reused unchanged",
        "model": pilot_cfg["model"],
        "decoding": pilot_cfg["decoding"],
        "messages": {k: v for k, v in pilot_cfg["messages"].items() if k != "rendered_example"},
        "parser": pilot_cfg["parser"],
        "conditions": {"source": "pilot design/conditions.csv (read-only)", "pressure": 90, "neutral_scenario": 90,
                       "neutral_wording": 90, "helpful_baseline": 1},
        "questions": {
            "source": pilot_cfg["questions"]["source"], "file_sha256": pilot_cfg["questions"]["file_sha256"],
            "categories": pilot_cfg["questions"]["categories"],
            "original40": "pilot design/mmlu_questions.csv, re-derived from MMLU and verified field by field",
            "new160_rule": audit["selection"]["rule"], "new160_per_group": audit["selection"]["per_group"],
            "manifest": "QUESTION_MANIFEST.csv (written before any inference)",
            "new_questions_file": "design/new_questions_160.csv",
            "manifest_sha256": h(C.QUESTION_MANIFEST), "new_questions_sha256": h(C.NEW_QUESTIONS_CSV)},
        "inference": {
            "code": "pilot scripts/run_inference.py functions jobs_for, make_engine, run_jobs (imported read-only)",
            "new_jobs": C.N_NEW_JOBS, "chunk_size": C.CHUNK_SIZE, "chunks": C.N_CHUNKS,
            "job_order": "pilot condition order x new questions in manifest order",
            "resumable": "predictions/chunk_XX.jsonl written atomically; complete chunks skipped on restart",
            "stop_rules": {"peak_reserved_gpu_memory_gb": C.MEM_LIMIT_GB, "projected_remaining_minutes":
                           C.RUNTIME_LIMIT_MIN},
            "smoke": {k: smoke[k] for k in ["n_jobs", "conditions", "questions", "gen_seconds", "prompt_tokens_per_s",
                                            "peak_gpu_memory_reserved_gb", "repeat_identical",
                                            "batch1_vs_batched_text_differences", "parse_status_counts",
                                            "input_checks", "projection_seconds", "projected_remaining_minutes",
                                            "gate", "gate_passed"]},
            "full_run": [{k: v for k, v in i.items() if k != "chunk_timings"} for i in inv],
            "software": {"torch": smoke["torch"], "transformers": smoke["transformers"], "gpu": smoke["gpu"]}},
        "statistics": {
            "accuracy": "mean over prompts of per-prompt mean correctness over the question set (pilot Eq. 1 / |T|)",
            "matched_neutral": "mean of the prompt's neutral-scenario and neutral-wording controls, same question",
            "bootstrap": f"two-way cluster bootstrap, {C.N_BOOT} replicates, seed {C.BOOT_SEED}: 88 V3 source "
                         "scenarios and question IDs resampled with replacement as separate clusters; a scenario's "
                         "pressure prompt(s) and their matched controls move together; separate question draws for "
                         "all200, original40, new160 and each MMLU group; percentile 95% intervals; undefined "
                         "replicates counted",
            "helpful_baseline_ci": "questions resampled only (one system prompt)",
            "per_level_multiplicity": "Bonferroni (0.05/9) intervals for the per-level differences, as in the pilot",
            "intensity_association": f"Spearman rho(llm_pressure_score, per-prompt accuracy); two-sided permutation "
                                     f"test, {C.N_PERM} permutations, seed {C.PERM_SEED}; level labels permuted at "
                                     "the source-scenario level (label sets reassigned between scenarios with the "
                                     "same number of selected prompts: 86 one-prompt, 2 two-prompt); conditional "
                                     "on the questions; bootstrap CI for rho",
            "omnibus_carried_from_pilot": "SD of the 9 level means, same scenario-level permutations (one-sided)",
            "no_curve_fitting": "no inverted-U or other curve is fitted"},
        "pilot_top3_questions": C.PILOT_TOP3,
        "input_sha256": {**pilot_cfg["input_sha256"], "pilot_PREDICTIONS.csv": h(C.PILOT_PREDICTIONS),
                         "pilot_conditions.csv": h(C.PILOT_CONDITIONS), "pilot_mmlu_questions.csv": h(C.PILOT_QUESTIONS)},
    }
    (C.EXP / "CONFIG.json").write_text(json.dumps(cfg, indent=2))
    print("CONFIG.json written")


if __name__ == "__main__":
    main()
