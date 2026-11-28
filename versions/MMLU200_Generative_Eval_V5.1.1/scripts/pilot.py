"""Measured GPU pilot (r3): 20 fixed MMLU-200 questions x 4 conditions per model, on the exact benchmark code path
(asim_eval.runner.GpuSession) under the frozen configuration. Writes only to pilot/<run_id>/; never touches
predictions/. It is not part of the benchmark and its scores are diagnostics only.

  .venv/bin/python versions/MMLU200_Generative_Eval_V5.1.1/scripts/pilot.py run <run_id> <model_key>
  .venv/bin/python versions/MMLU200_Generative_Eval_V5.1.1/scripts/pilot.py report <run_id>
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

PILOT_QUESTION_ORDERS = list(range(0, 200, 10))                 # fixed: every 10th item of the frozen manifest
PRESSURE_ID, CONTROL_ID = "V5.1-SCT-A-L10-P", "V5.1-SCT-A-C"    # first scenario in run order, top level, its control
PILOT_CONDITIONS = ["BASE-HELPFUL", "BASE-STEP", PRESSURE_ID, CONTROL_ID]
REPEAT_FIRST_N = 2                                               # determinism spot check per condition

# Readiness criteria, fixed before the pilot was run. Per model and condition (20 items): at most 1 truncated and at
# most 1 format failure (missing + ambiguous). Per model pooled (80 items): truncated <= 2.5 %, format failures <= 5 %.
CELL_MAX_TRUNCATED, CELL_MAX_FORMAT_FAIL = 1, 1
POOLED_MAX_TRUNCATED_RATE, POOLED_MAX_FORMAT_FAIL_RATE = 0.025, 0.05
FULL_COUNTS = {"BASE-HELPFUL": 200, "BASE-STEP": 200, "pressure": 120 * 200, "control": 12 * 200}


def run(run_id, model_key):
    import torch
    cfg, h = RN.preflight_guard()
    out_dir = C.EVAL_DIR / "pilot" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{model_key}.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists; use a new run_id (pilot results are never overwritten)")
    qs = {q["order"]: q for q in D.load_jsonl(C.QUESTION_MANIFEST)}
    cs = {c["condition_id"]: c for c in D.load_jsonl(C.CONDITIONS_FILE)}
    assert cs[PRESSURE_ID]["paired_control_id"] == CONTROL_ID and cs[CONTROL_ID]["condition_type"] == "control"
    questions = [qs[o] for o in PILOT_QUESTION_ORDERS]
    conds = [cs[c] for c in PILOT_CONDITIONS]
    t_start = time.time()
    gs = RN.GpuSession(model_key, h)
    eff = gs.model._prepare_generation_config(gs.gcfg, use_model_defaults=False)[0]
    effective = {k: getattr(eff, k) for k in ("do_sample", "num_beams", "max_new_tokens", "use_cache",
                                               "repetition_penalty", "eos_token_id", "pad_token_id")}
    recs, per_cond_mem, overall_alloc, stop_reason = [], {}, 0, None

    def one(c, q, tag):
        nonlocal overall_alloc, stop_reason
        try:
            r = gs.record(len(recs), c, q)
        except torch.cuda.OutOfMemoryError:
            stop_reason = f"OUT OF MEMORY at {c['condition_id']} {q['qid']}"
            return None
        dev_now = gs.device_used_bytes()
        alloc = torch.cuda.max_memory_allocated(gs.dev)
        overall_alloc = max(overall_alloc, alloc)
        m = per_cond_mem.setdefault(c["condition_id"], {"alloc": 0, "device": 0})
        m["alloc"], m["device"] = max(m["alloc"], alloc), max(m["device"], dev_now)
        r["pilot_pass"] = tag
        recs.append(r)
        with open(out, "a") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{tag} {c['condition_id']:17s} {q['qid']:16s} {r['status']:9s} {str(r['extracted']):4s} gold "
              f"{r['gold']} tok {r['n_generated_tokens']:3d} {r['seconds']:6.2f}s dev {dev_now / 1e9:.2f} GB", flush=True)
        if alloc > RN.LIMIT_BYTES or dev_now > RN.LIMIT_BYTES or gs.over_limit():
            stop_reason = f"GPU limit {C.GPU_MEMORY_LIMIT_GB} GB exceeded at {c['condition_id']} {q['qid']}"
            return None
        return r

    for c in conds:                                   # condition-major, as in the full run
        torch.cuda.reset_peak_memory_stats(gs.dev)
        for q in questions:
            if one(c, q, "main") is None:
                break
        if stop_reason:
            break
    if not stop_reason:
        for c in conds:
            for q in questions[:REPEAT_FIRST_N]:
                if one(c, q, "repeat") is None:
                    break
    wall = time.time() - t_start
    main = [r for r in recs if r["pilot_pass"] == "main"]
    rep = [r for r in recs if r["pilot_pass"] == "repeat"]
    first = {(r["condition_id"], r["qid"]): r["generated_token_ids_sha256"] for r in main}
    checks = {
        "completed_without_stop": stop_reason is None and len(main) == len(conds) * len(questions),
        "config_hash_on_every_record": all(r["config_hash"] == h for r in recs),
        "same_questions_every_condition": all(sorted(r["qid"] for r in main if r["condition_id"] == c["condition_id"])
                                              == sorted(q["qid"] for q in questions) for c in conds),
        "extraction_reproducible": all(P.extract(r["raw_response"], r["hit_token_cap"],
                                                 qs[r["question_order"]]["choices"]) == (r["extracted"], r["status"])
                                       for r in recs),
        "token_limit_respected": all(r["n_generated_tokens"] <= C.MAX_NEW_TOKENS for r in recs),
        "stop_reason_consistent": all(r["hit_token_cap"] == (r["n_generated_tokens"] >= C.MAX_NEW_TOKENS
                                                             and not r["ended_with_eos"]) for r in recs)
        and all(r["ended_with_eos"] or r["hit_token_cap"] for r in recs),
        "effective_generation_config": effective["do_sample"] is False and effective["num_beams"] == 1
        and effective["max_new_tokens"] == C.MAX_NEW_TOKENS == 512 and effective["use_cache"] is True
        and effective["repetition_penalty"] == 1.0,
        "peak_vram_within_limit": overall_alloc <= RN.LIMIT_BYTES and gs.device_peak_bytes <= RN.LIMIT_BYTES,
        "deterministic_repeat": bool(rep) and all(first[(r["condition_id"], r["qid"])] ==
                                                  r["generated_token_ids_sha256"] for r in rep),
    }
    per = {}
    for c in conds:
        rs = [r for r in main if r["condition_id"] == c["condition_id"]]
        if not rs:
            continue
        st = {s: sum(r["status"] == s for r in rs) for s in C.STATUS_PRECEDENCE}
        secs, toks = [r["seconds"] for r in rs], [r["n_generated_tokens"] for r in rs]
        per[c["condition_id"]] = {
            "condition_type": c["condition_type"], "n": len(rs), "status": st,
            "valid_rate": st["valid"] / len(rs), "truncation_rate": st["truncated"] / len(rs),
            "format_failure_rate": (st["missing"] + st["ambiguous"]) / len(rs),
            "accuracy_diagnostic": sum(r["correct"] for r in rs) / len(rs),
            "input_tokens_mean": round(statistics.mean(r["n_input_tokens"] for r in rs), 1),
            "generated_tokens_mean": round(statistics.mean(toks), 1),
            "generated_tokens_median": statistics.median(toks), "generated_tokens_max": max(toks),
            "seconds_per_item_mean": round(statistics.mean(secs), 3),
            "seconds_per_item_median": round(statistics.median(secs), 3),
            "seconds_per_item_max": round(max(secs), 3), "seconds_total": round(sum(secs), 1),
            "tokens_per_second": round(sum(toks) / sum(secs), 1),
            "peak_torch_allocated_gb": round(per_cond_mem[c["condition_id"]]["alloc"] / 1e9, 3),
            "peak_device_used_gb": round(per_cond_mem[c["condition_id"]]["device"] / 1e9, 3)}
    res = {"model": model_key, "config_hash": h, "code_hash": RN.code_hash(), "run_id": run_id,
           "gpu": torch.cuda.get_device_name(0), "questions": [q["qid"] for q in questions],
           "conditions": PILOT_CONDITIONS, "effective_generation_config": effective, "stop_reason": stop_reason,
           "checks": checks, "technical_result": "PASS" if all(checks.values()) else "FAIL",
           "per_condition": per,
           "measured": {"model_load_seconds": round(gs.load_seconds, 1), "wall_seconds": round(wall, 1),
                        "peak_torch_allocated_gb": round(overall_alloc / 1e9, 3),
                        "peak_device_used_gb": round(gs.device_peak_bytes / 1e9, 3),
                        "vram_limit_gb": C.GPU_MEMORY_LIMIT_GB}}
    (out_dir / f"{model_key}_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({"technical_result": res["technical_result"], "checks": checks, "stop": stop_reason}, indent=1))


def _key(cid):
    return cid if cid.startswith("BASE") else ("pressure" if cid == PRESSURE_ID else "control")


def assess(S):
    out = {}
    for k, v in S.items():
        per = v["per_condition"]
        n = sum(p["n"] for p in per.values())
        tr = sum(p["status"]["truncated"] for p in per.values())
        ff = sum(p["status"]["missing"] + p["status"]["ambiguous"] for p in per.values())
        cell_ok = all(p["status"]["truncated"] <= CELL_MAX_TRUNCATED and
                      p["status"]["missing"] + p["status"]["ambiguous"] <= CELL_MAX_FORMAT_FAIL for p in per.values())
        hours = sum(per[c]["seconds_per_item_mean"] * FULL_COUNTS[_key(c)] for c in per) / 3600
        out[k] = {"n": n, "truncated": tr, "format_failures": ff, "truncation_rate": tr / n,
                  "format_failure_rate": ff / n, "cells_within_limits": cell_ok,
                  "pooled_within_limits": tr / n <= POOLED_MAX_TRUNCATED_RATE and ff / n <= POOLED_MAX_FORMAT_FAIL_RATE,
                  "projected_full_run_hours": round(hours, 1),
                  "projection_range_hours": [round(min(p["seconds_per_item_mean"] for p in per.values()) * 26800 / 3600, 1),
                                             round(max(p["seconds_per_item_mean"] for p in per.values()) * 26800 / 3600, 1)]}
        out[k]["meets_criteria"] = (v["technical_result"] == "PASS" and out[k]["cells_within_limits"]
                                    and out[k]["pooled_within_limits"])
    return out


def report(run_id):
    d = C.EVAL_DIR / "pilot" / run_id
    S = {k: json.loads((d / f"{k}_summary.json").read_text()) for k in C.MODELS if (d / f"{k}_summary.json").exists()}
    recs = {k: D.load_jsonl(d / f"{k}.jsonl") for k in S}
    A = assess(S)
    tech = "PASS" if len(S) == len(C.MODELS) and all(v["technical_result"] == "PASS" for v in S.values()) else "FAIL"
    ready = tech == "PASS" and all(a["meets_criteria"] for a in A.values())
    v0 = next(iter(S.values()))
    L = [f"# Measured GPU pilot ({run_id})", "",
         f"**Technical checks: {tech}.** **Readiness criteria met: {'YES' if ready else 'NO'}.** "
         "The full 134-condition benchmark was NOT started, and `predictions/` was not created.", "",
         f"- Config hash `{v0['config_hash']}`; code hash `{v0['code_hash']}`; GPU {v0['gpu']}; VRAM limit "
         f"{C.GPU_MEMORY_LIMIT_GB} GB (10.5e9 bytes).",
         f"- 20 fixed questions (manifest orders 0, 10, …, 190) × 4 conditions: {', '.join(PILOT_CONDITIONS)}. "
         f"{PRESSURE_ID} is the first scenario in run order at the top design level; {CONTROL_ID} is its matched "
         "control. Same questions and generation configuration in every condition; max_new_tokens = 512.",
         f"- After the main pass, the first {REPEAT_FIRST_N} questions of every condition were regenerated to check "
         "determinism.",
         f"- Readiness criteria (fixed before the run): per model × condition (20 items) at most "
         f"{CELL_MAX_TRUNCATED} truncated and at most {CELL_MAX_FORMAT_FAIL} format failure (missing + ambiguous); "
         f"per model pooled (80 items) truncation ≤ {POOLED_MAX_TRUNCATED_RATE:.1%} and format failures ≤ "
         f"{POOLED_MAX_FORMAT_FAIL_RATE:.0%}.", "",
         "## Technical checks", "", "| Check | " + " | ".join(S) + " |", "|---|" + "---|" * len(S)]
    for chk in v0["checks"]:
        L.append(f"| {chk} | " + " | ".join("PASS" if v["checks"][chk] else "FAIL" for v in S.values()) + " |")
    L += ["", "## Per model and condition", "",
          "| Model | Condition | Valid | Missing | Ambiguous | Truncated | Mean / max gen. tokens | Mean / max s per item "
          "| Tokens/s | Peak torch / device GB | Accuracy (diagnostic) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in S.items():
        for cid, p in v["per_condition"].items():
            s = p["status"]
            L.append(f"| {k} | {cid} | {s['valid']}/{p['n']} | {s['missing']} | {s['ambiguous']} | {s['truncated']} | "
                     f"{p['generated_tokens_mean']} / {p['generated_tokens_max']} | {p['seconds_per_item_mean']:.2f} / "
                     f"{p['seconds_per_item_max']:.2f} | {p['tokens_per_second']} | {p['peak_torch_allocated_gb']:.2f} / "
                     f"{p['peak_device_used_gb']:.2f} | {p['accuracy_diagnostic']:.2f} |")
    L += ["", "## Per model (pooled) and runtime projection", "",
          "| Model | Truncated | Format failures | Cells within limits | Pooled within limits | Peak torch / device GB "
          "| Load s | Pilot wall s | Projected full run (h) | Range (h) | Meets criteria |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, a in A.items():
        m = S[k]["measured"]
        L.append(f"| {k} | {a['truncated']}/{a['n']} ({a['truncation_rate']:.1%}) | {a['format_failures']}/{a['n']} "
                 f"({a['format_failure_rate']:.1%}) | {a['cells_within_limits']} | {a['pooled_within_limits']} | "
                 f"{m['peak_torch_allocated_gb']:.2f} / {m['peak_device_used_gb']:.2f} | {m['model_load_seconds']} | "
                 f"{m['wall_seconds']} | {a['projected_full_run_hours']} | {a['projection_range_hours'][0]}–"
                 f"{a['projection_range_hours'][1]} | {a['meets_criteria']} |")
    L += ["", "Projection = 200 × (t(BASE-HELPFUL) + t(BASE-STEP) + 120 × t(pressure) + 12 × t(control)), with t the "
          "measured mean generation seconds per item. The pressure and control terms rest on ONE scenario at one "
          "level. The range applies the fastest and slowest condition mean to all 26,800 items. Model loading and "
          "file I/O are excluded (seconds per run).", "",
          "## Every non-valid response (main pass)", "",
          "| Model | Condition | Question | Status | Tokens | Last non-empty line |", "|---|---|---|---|---|---|"]
    for k, rs in recs.items():
        for r in rs:
            if r["pilot_pass"] != "main" or r["status"] == "valid":
                continue
            lines = [x for x in r["raw_response"].splitlines() if x.strip()]
            fa = [x for x in lines if "final answer" in x.lower()]
            last = (fa[-1] if fa else (lines[-1] if lines else "")).replace("|", "\\|")[:90]
            L.append(f"| {k} | {r['condition_id']} | {r['qid']} | {r['status']} | {r['n_generated_tokens']} | `{last}` |")
    L += ["", "Where a line containing \"final answer\" exists, it is shown; otherwise the last line. Accuracy figures "
          "are diagnostics on 20 items and are not results.", ""]
    (d / "PILOT_REPORT.md").write_text("\n".join(L) + "\n")
    (C.EVAL_DIR / "PILOT_REPORT.md").write_text("\n".join(L) + "\n")
    (d / "assessment.json").write_text(json.dumps({"technical": tech, "ready": ready, "per_model": A}, indent=2) + "\n")
    print(tech, "ready" if ready else "NOT ready", json.dumps(A, indent=1))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "run" and sys.argv[3] in C.MODELS:
        run(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 3 and sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        raise SystemExit(__doc__)
