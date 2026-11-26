"""Run the official Harness CLI in-process (so peak GPU memory can be read), one invocation per task group.

  python run_harness.py A <group>   # --limit 5   (Phase A smoke test)
  python run_harness.py B <group>   # --limit 50  (Phase B; refuses unless Phase A passed and fits 30 min)
Groups and --gen_kwargs overrides come from hconfig.GROUPS for the chosen HARNESS_VARIANT.

Invocation per group (exactly the documented CLI; nothing patched):
  lm-eval run --model hf --model_args pretrained=<local snapshot>,dtype=float16 --tasks <group>
              --apply_chat_template --fewshot_as_multiturn true --batch_size 8 --seed 42 --limit N
              --log_samples --output_path harness_logs/phase<P>/<group>   [+ --num_fewshot 5 for the MMLU group]
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "scripts"))
import hconfig as H  # noqa: E402

def argv_for(phase: str, group: str) -> list[str]:
    tasks, override = H.GROUPS[group]
    a = ["lm-eval", "run", "--model", "hf", "--model_args", f"pretrained={H.MODEL_PATH},dtype={H.DTYPE}",
         "--tasks", ",".join(tasks), "--apply_chat_template", "--fewshot_as_multiturn", "true",
         "--batch_size", str(H.GROUP_BATCH.get(group, H.BATCH_SIZE)), "--seed", str(H.SEED), "--limit", str(H.LIMIT[phase]),
         "--log_samples", "--output_path", str(H.LOGS / f"phase{phase}" / group)]
    if set(tasks) <= set(H.MMLU_TASKS):                   # every MMLU group (mmlu, mmlu_b4) is 5-shot
        a += ["--num_fewshot", str(H.MMLU_FEWSHOT)]
    if override:
        a += ["--gen_kwargs", json.dumps(override)]          # Harness-supported override (JSON form)
    return a


def weights_sha():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(H.MODEL_PATH).glob("*.safetensors"))}


def main(phase: str, group: str):
    import torch
    from lm_eval.__main__ import cli_evaluate
    if phase == "B":
        gate = json.loads((H.WORK / "phaseA_validation.json").read_text())
        if not gate.get("passed"):
            raise SystemExit("Phase A validation not passed; refusing Phase B")
        if group == "mmlu_b4":
            v = json.loads((H.WORK / "mmlu_b4_validation.json").read_text())
            accepted = (H.WORK / "mmlu_b4_user_acceptance.json").exists()
            if not (v.get("passed") or (accepted and v["checks"]["selected_identical"]
                                        and v["checks"]["inputs_identical"])):
                raise SystemExit("MMLU batch-4 validation neither passed nor accepted by the user; refusing")
        if group not in H.PHASE_GROUPS["B"]:
            raise SystemExit(f"group {group} is not a Phase B group")
        est = json.loads((H.WORK / ("phaseB_estimate_b4.json" if (H.WORK / "phaseB_estimate_b4.json").exists() else "phaseB_estimate.json")).read_text())
        if est["estimated_minutes"] > H.PHASE_B_RUNTIME_LIMIT_MIN:
            raise SystemExit("Phase B estimate exceeds 30 minutes; refusing")
    before = weights_sha()
    sys.argv = argv_for(phase, group)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    cli_evaluate()
    dt = time.time() - t0
    rec = {"phase": phase, "variant": H.VARIANT, "group": group, "gen_kwargs_override": H.GROUPS[group][1],
           "batch_size": H.GROUP_BATCH.get(group, H.BATCH_SIZE), "argv": sys.argv, "wall_seconds": round(dt, 1),
           "peak_gpu_memory_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
           "peak_gpu_memory_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
           "weights_sha256_before": before, "weights_sha256_after": weights_sha(),
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    rec["weights_unchanged"] = rec["weights_sha256_before"] == rec["weights_sha256_after"]
    H.WORK.mkdir(parents=True, exist_ok=True)
    (H.WORK / f"run_phase{phase}_{group}.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: v for k, v in rec.items() if not k.startswith("weights_sha")}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
