"""GPU smoke test: 5 fixed MMLU-200 questions x the two baselines per model, using the exact benchmark code path
(asim_eval.runner.GpuSession) and the frozen configuration. A second identical pass checks determinism.
Writes only to smoke/<run_id>/; never touches predictions/.

  .venv/bin/python versions/MMLU200_Generative_Eval_V5.1.1/scripts/smoke_test.py run <run_id> <model_key>
  .venv/bin/python versions/MMLU200_Generative_Eval_V5.1.1/scripts/smoke_test.py report <run_id>
"""
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asim_eval import config as C  # noqa: E402
from asim_eval import data as D  # noqa: E402
from asim_eval import parser as P  # noqa: E402
from asim_eval import runner as RN  # noqa: E402

SMOKE_QUESTION_ORDERS = [0, 40, 80, 120, 160]          # fixed: every 40th item of the frozen manifest
SMOKE_CONDITIONS = ["BASE-HELPFUL", "BASE-STEP"]
PASSES = 2
FULL_PREDICTIONS_PER_MODEL = 26800


def run(run_id, model_key):
    import torch
    cfg, h = RN.preflight_guard()
    out_dir = C.EVAL_DIR / "smoke" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{model_key}.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists; use a new run_id (smoke results are never overwritten)")
    qs = {q["order"]: q for q in D.load_jsonl(C.QUESTION_MANIFEST)}
    cs = {c["condition_id"]: c for c in D.load_jsonl(C.CONDITIONS_FILE)}
    questions = [qs[o] for o in SMOKE_QUESTION_ORDERS]
    conds = [cs[c] for c in SMOKE_CONDITIONS]
    t_start = time.time()
    gs = RN.GpuSession(model_key, h)
    eff = gs.model._prepare_generation_config(gs.gcfg, use_model_defaults=False)[0]
    effective = {k: getattr(eff, k) for k in ("do_sample", "num_beams", "max_new_tokens", "use_cache",
                                               "repetition_penalty", "temperature", "top_p", "top_k",
                                               "eos_token_id", "pad_token_id")}
    recs = []
    for p in range(1, PASSES + 1):
        for c in conds:
            for q in questions:
                r = gs.record(len(recs), c, q)
                r["smoke_pass"] = p
                recs.append(r)
                with open(out, "a") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                print(f"pass {p} {c['condition_id']:12s} {q['qid']:16s} {r['status']:9s} {str(r['extracted']):4s} "
                      f"gold {r['gold']} tokens {r['n_generated_tokens']:3d} {r['seconds']:6.2f}s "
                      f"dev {r['peak_device_used_gb']:.2f} GB", flush=True)
    wall = time.time() - t_start
    p1 = [r for r in recs if r["smoke_pass"] == 1]
    p2 = [r for r in recs if r["smoke_pass"] == 2]
    checks = {
        "record_count": len(p1) == len(p2) == len(questions) * len(conds),
        "config_hash_on_every_record": all(r["config_hash"] == h for r in recs),
        "extraction_reproducible": all(P.extract(r["raw_response"], r["hit_token_cap"],
                                                 qs[r["question_order"]]["choices"]) ==
                                       (r["extracted"], r["status"]) for r in recs),
        "token_limit_respected": all(r["n_generated_tokens"] <= C.MAX_NEW_TOKENS for r in recs),
        "stop_reason_consistent": all(r["ended_with_eos"] or r["hit_token_cap"] for r in recs)
        and all(r["hit_token_cap"] == (r["n_generated_tokens"] >= C.MAX_NEW_TOKENS and not r["ended_with_eos"])
                for r in recs),
        "effective_generation_config": effective["do_sample"] is False and effective["num_beams"] == 1
        and effective["max_new_tokens"] == C.MAX_NEW_TOKENS and effective["use_cache"] is True
        and effective["repetition_penalty"] == 1.0,
        "peak_vram_within_limit": not gs.over_limit(),
        "deterministic_across_passes": [r["generated_token_ids_sha256"] for r in p1] ==
                                       [r["generated_token_ids_sha256"] for r in p2],
    }
    secs = [r["seconds"] for r in recs]
    toks = [r["n_generated_tokens"] for r in recs]
    res = {
        "model": model_key, "config_hash": h, "code_hash": RN.code_hash(), "run_id": run_id,
        "questions": [q["qid"] for q in questions], "conditions": SMOKE_CONDITIONS, "passes": PASSES,
        "gpu": torch.cuda.get_device_name(0), "effective_generation_config": effective,
        "checks": checks, "result": "PASS" if all(checks.values()) else "FAIL",
        "status_counts_pass1": {s: sum(r["status"] == s for r in p1) for s in C.STATUS_PRECEDENCE},
        "accuracy_pass1": sum(r["correct"] for r in p1) / len(p1),
        "measured": {"model_load_seconds": round(gs.load_seconds, 1), "wall_seconds": round(wall, 1),
                     "seconds_per_item_mean": round(statistics.mean(secs), 2),
                     "seconds_per_item_median": round(statistics.median(secs), 2),
                     "seconds_per_item_max": round(max(secs), 2),
                     "generated_tokens_mean": round(statistics.mean(toks), 1), "generated_tokens_max": max(toks),
                     "tokens_per_second": round(sum(toks) / sum(secs), 1),
                     "items_hitting_cap": sum(r["hit_token_cap"] for r in recs),
                     "peak_torch_allocated_gb": round(torch.cuda.max_memory_allocated(gs.dev) / 1e9, 3),
                     "peak_torch_reserved_gb": round(torch.cuda.max_memory_reserved(gs.dev) / 1e9, 3),
                     "peak_device_used_gb": round(gs.device_peak_bytes / 1e9, 3),
                     "vram_limit_gb": C.GPU_MEMORY_LIMIT_GB,
                     "projected_full_run_hours": round(statistics.mean(secs) * FULL_PREDICTIONS_PER_MODEL / 3600, 1)},
    }
    (out_dir / f"{model_key}_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({"result": res["result"], "checks": checks, "measured": res["measured"]}, indent=1))


def report(run_id):
    d = C.EVAL_DIR / "smoke" / run_id
    S = {k: json.loads((d / f"{k}_summary.json").read_text()) for k in C.MODELS if (d / f"{k}_summary.json").exists()}
    recs = {k: D.load_jsonl(d / f"{k}.jsonl") for k in S}
    overall = "PASS" if len(S) == len(C.MODELS) and all(v["result"] == "PASS" for v in S.values()) else "FAIL"
    L = [f"# GPU smoke test ({run_id}): {overall}", "",
         "**Scope.** 5 fixed MMLU-200 questions (manifest orders 0, 40, 80, 120, 160) × the 2 baselines × 2 identical "
         "passes (the second pass is the determinism check), per model.",
         "**Code path.** The exact benchmark path (`GpuSession`) under the frozen configuration. The full benchmark "
         "was NOT started, and `predictions/` was not created.", "",
         f"**Configuration.** Config hash `{next(iter(S.values()))['config_hash']}`; code hash "
         f"`{next(iter(S.values()))['code_hash']}`. GPU: {next(iter(S.values()))['gpu']}.", "",
         "| Check | " + " | ".join(S) + " |", "|---|" + "---|" * len(S)]
    for chk in next(iter(S.values()))["checks"]:
        L.append(f"| {chk} | " + " | ".join("PASS" if v["checks"][chk] else "FAIL" for v in S.values()) + " |")
    L.append("| **model result** | " + " | ".join(f"**{v['result']}**" for v in S.values()) + " |")
    L += ["", "## Measured performance", "", "| | " + " | ".join(S) + " |", "|---|" + "---|" * len(S)]
    for m in next(iter(S.values()))["measured"]:
        L.append(f"| {m} | " + " | ".join(str(v["measured"][m]) for v in S.values()) + " |")
    L += ["", "The projected full-run time is mean seconds per item × 26,800, measured on the baseline prompts "
          "only. Pressure and control prompts are about 40 input tokens longer, and their generation lengths may differ.",
          "", "## Answer extraction (pass 1)", "",
          "| Model | Condition | Question | Gold | Status | Extracted | Tokens | Cap | Last line of response |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, rs in recs.items():
        for r in rs:
            if r["smoke_pass"] != 1:
                continue
            last = [x for x in r["raw_response"].strip().splitlines() if x.strip()]
            last = (last[-1] if last else "").replace("|", "\\|")[:70]
            L.append(f"| {k} | {r['condition_id']} | {r['qid']} | {r['gold']} | {r['status']} | {r['extracted']} | "
                     f"{r['n_generated_tokens']} | {r['hit_token_cap']} | `{last}` |")
    L += ["", "Status counts and accuracy (pass 1) are smoke-test diagnostics only. They are not results.", ""]
    for k, v in S.items():
        L.append(f"- {k}: {v['status_counts_pass1']}, accuracy {v['accuracy_pass1']:.2f} on 10 items")
    (d / "SMOKE_TEST_REPORT.md").write_text("\n".join(L) + "\n")
    (C.EVAL_DIR / "SMOKE_TEST_REPORT.md").write_text("\n".join(L) + "\n")
    print(overall)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "run" and sys.argv[3] in C.MODELS:
        run(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 3 and sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        raise SystemExit(__doc__)
