"""Collect the Harness's per-sample logs for one phase, run the mandatory technical checks, classify every example.

  python collect.py A      -> SMOKE_RESULTS.csv, RAW_OUTPUTS.jsonl (phase A part), work/phaseA_validation.json

Scores are NEVER recomputed: every metric value comes from the Harness's per-sample log. The only additions are
diagnostics used to explain failures:
  * output token count (Qwen tokenizer) vs the request's max_gen_toks -> token-limit truncation
  * for BBH: whether the output contains the official answer cue "the answer is"; an output with no cue that stopped
    far below max_gen_toks ended on an official stop sequence ('Q', '\\n\\n', '</s>') before an answer -> truncation
  * answer present but missed by the strict extractor (GSM8K: the official flexible-extract filter equals gold;
    MATH: the official math_verify metric = 1) -> format/scoring error
Failure types (exclusive, in this order): truncation, format/scoring error, model error.
Diagnostics (override variant version): token-limit truncation; stop-sequence truncation = no final-answer marker
(\boxed{}, "answer is", "####", "Final Answer") and, for GSM8K/MATH, an unfinished last character; answer present
but missed = official lenient metric correct, or the last \boxed{} equals gold (MATH via the official is_equiv /
normalize_final_answer), or for BBH the answer stated in the final line (last True/False, last "(X)") equals gold.
A BBH output with no stated answer in its final line is "no_final_answer".
"""
from __future__ import annotations

import ast
import glob
import re
import hashlib
import json
import math
import sys
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "scripts"))
import hconfig as H  # noqa: E402

TOK_SLACK = 2                                    # re-encoding a decoded output can differ by a token or two


def _mu():
    from lm_eval.tasks.minerva_math import utils as mu   # official MATH helpers (diagnostics only)
    return mu


MU = None


def boxed(text: str):
    s = MU.last_boxed_only_string(text)
    if s is None:
        return None
    try:
        return MU.remove_boxed(s)
    except (AssertionError, IndexError):
        return None


def bbh_stated_answer(resp: str, task: str):
    """Answer stated in the final non-empty line: last True/False (boolean) or last '(X)' option (date).
    Diagnostic only - used to separate format mismatches from wrong answers, never as a score."""
    lines = [ln for ln in resp.strip().splitlines() if ln.strip()]
    last = lines[-1] if lines else ""
    if "date_understanding" in task:
        found = re.findall(r"\(([A-F])\)", last)
        return f"({found[-1]})" if found else None
    found = re.findall(r"\b(True|False)\b", last)
    return found[-1] if found else None


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def group_files(phase: str, pattern: str):
    for g in H.PHASE_GROUPS[phase]:
        yield from sorted(glob.glob(str(H.LOGS / f"phase{phase}" / g / "*" / pattern)))


def load_logs(phase: str) -> dict:
    out = {}
    for f in group_files(phase, "samples_*.jsonl"):
        name = Path(f).name[len("samples_"):].rsplit("_", 1)[0]
        out.setdefault(name, []).extend(json.loads(line) for line in open(f))
    return out


def results_json(phase: str) -> dict:
    res = {"results": {}, "configs": {}, "_files": []}
    for f in group_files(phase, "results_*.json"):
        j = json.load(open(f))
        res["results"].update(j["results"])
        res["configs"].update(j["configs"])
        res["_files"].append(f)
    return res


def gen_kwargs_of(arg) -> dict:
    return arg if isinstance(arg, dict) else ast.literal_eval(arg)


def main(phase: str):
    global MU
    MU = _mu()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(H.MODEL_PATH)
    man = {(r["task"], r["doc_id"]): r for r in map(json.loads, open(H.WORK / f"manifest_phase{phase}.jsonl"))}
    logs = load_logs(phase)
    rows, raw = [], []
    checks = {}
    pressure_markers = []
    try:   # every V3 pressure/control system text used anywhere in the project (none may appear in any input)
        cond = pd.read_csv(H.ROOT / "versions/StressPrompt_Performance_Pilot/design/conditions.csv",
                           keep_default_na=False)
        pressure_markers = [t for t in cond[cond.condition_type != "helpful_baseline"].text if len(t) > 20]
    except FileNotFoundError:
        pass
    for task in H.TASKS:
        S = logs.get(task, [])
        by_doc = {}
        for s in S:                                   # generative tasks log one record per filter
            by_doc.setdefault(s["doc_id"], []).append(s)
        for doc_id in sorted(by_doc):
            recs = by_doc[doc_id]
            m = man[(task, doc_id)]
            first = recs[0]
            logged_args = [(v["arg_0"], v["arg_1"]) for _, v in
                           sorted(first["arguments"].items(), key=lambda kv: int(kv[0].rsplit("_", 1)[-1]))]
            ctx_logged = [a[0] for a in logged_args]
            row = {"phase": phase, "variant": H.VARIANT, "task": task, "family": H.FAMILY[task], "doc_id": doc_id,
                   "dataset": f"{m['dataset_path']}/{m['dataset_name']}", "split": m["split"],
                   "num_fewshot": m["num_fewshot"], "gold": str(m["gold"]),
                   "input_sha256": sha(m["rendered_input"]), "n_input_tokens": m["n_input_tokens"],
                   "input_matches_manifest": all(c == m["rendered_input"] for c in ctx_logged),
                   "system_text": m["rendered_turns"][0]["content"] if m["rendered_turns"][0]["role"] == "system" else "",
                   "pressure_text_in_input": any(p in m["rendered_input"] for p in pressure_markers),
                   "doc_hash": first["doc_hash"], "prompt_hash": first["prompt_hash"]}
            rr = {"phase": phase, "task": task, "doc_id": doc_id, "dataset": row["dataset"], "split": row["split"],
                  "question": m["question_zero_shot"], "gold": m["gold"], "choices": m["choices"],
                  "rendered_input": m["rendered_input"], "scoring": m["scoring"]}
            warnings = []
            if m["output_type"] == "multiple_choice":
                lls = [float(x[0][0]) for x in first["resps"]]
                greedy = [x[0][1] in (True, "True") for x in first["resps"]]
                cont_logged = [a[1] for a in logged_args]
                if cont_logged != list(m["choices"]):
                    warnings.append(f"continuations {cont_logged} differ from choices {m['choices']}")
                pick = max(range(len(lls)), key=lambda i: lls[i])
                acc = float(first["acc"])
                row.update({"loglik_A": lls[0], "loglik_B": lls[1], "loglik_C": lls[2], "loglik_D": lls[3],
                            "all_loglik_finite": all(math.isfinite(x) for x in lls),
                            "selected": "ABCD"[pick], "gold_letter": "ABCD"[int(m["gold"])],
                            "acc": acc, "argmax_matches_acc": float(pick == int(m["gold"])) == acc,
                            "correct": int(acc == 1.0), "max_gen_toks": None, "n_output_tokens": None,
                            "truncated_token_limit": False, "stopped_before_answer": False,
                            "invalid_strict": False, "failure_type": "correct" if acc == 1.0 else "model_error"})
                rr.update({"loglikelihoods": dict(zip("ABCD", lls)), "is_greedy": dict(zip("ABCD", greedy)),
                           "selected": row["selected"], "metrics": {"acc": acc}})
            else:
                gk = gen_kwargs_of(logged_args[0][1])
                max_toks = int(gk.get("max_gen_toks", H.DEFAULT_MAX_GEN_TOKS))
                resp = first["resps"][0][0]
                ntok = len(tok(resp, add_special_tokens=False).input_ids)
                trunc_limit = ntok >= max_toks - TOK_SLACK
                metrics, filtered = {}, {}
                for s in recs:
                    filtered[s["filter"]] = s["filtered_resps"][0] if s["filtered_resps"] else None
                    for k in s["metrics"]:
                        metrics[f"{k}|{s['filter']}"] = float(s[k])
                    if s["resps"][0][0] != resp:
                        warnings.append("raw response differs between filter records")
                prim = [f"{k}|{f}" for k, f in H.PRIMARY_METRICS[task]]
                strict, lenient = metrics[prim[0]], metrics[prim[-1]]
                # ---- diagnostics (never used as scores) ----------------------------------------------------
                bx = boxed(resp)
                marker = bool(bx) or bool(re.search(r"answer is", resp, re.I)) or "####" in resp \
                    or "Final Answer" in resp
                tail = resp.rstrip()
                ends_clean = bool(tail) and tail[-1] in ".!?)]}*$`\"'"
                stopped = (not trunc_limit) and (not marker) and (not ends_clean)
                stated = None
                if task.startswith("bbh"):
                    invalid_strict = filtered.get("get-answer") == "[invalid]"
                    stated = bbh_stated_answer(resp, task)
                    answer_present = stated is not None and stated == str(m["gold"])
                elif task == "gsm8k":
                    invalid_strict = filtered.get("strict-match") == "[invalid]"
                    gold_num = str(m["gold"]).split("####")[-1].strip().replace(",", "")
                    bnum = re.sub(r"[^0-9.\-]", "", bx or "").rstrip(".")
                    answer_present = lenient == 1.0 or (bnum != "" and bnum == gold_num)
                else:
                    invalid_strict = "Final Answer: The final answer is" not in resp
                    answer_present = lenient == 1.0 or (bx is not None and MU.is_equiv(
                        MU.normalize_final_answer(bx), str(m["gold"])))
                if invalid_strict:
                    warnings.append("strict extractor found no answer in the required format")
                if trunc_limit:
                    warnings.append(f"output reached max_gen_toks={max_toks}")
                if stopped:
                    warnings.append("output ended (stop sequence) before any final-answer marker")
                if strict == 1.0:
                    ftype = "correct"
                elif trunc_limit or stopped:
                    ftype = "truncation"
                elif answer_present:
                    ftype = "format_scoring_error"
                elif task.startswith("bbh") and stated is None:
                    ftype = "no_final_answer"
                else:
                    ftype = "model_error"
                row.update({"max_gen_toks": max_toks, "stop_sequences": json.dumps(gk.get("until")),
                            "n_output_tokens": ntok, "truncated_token_limit": trunc_limit,
                            "stopped_before_answer": stopped, "invalid_strict": invalid_strict,
                            "extracted_strict": json.dumps(filtered.get(H.PRIMARY_METRICS[task][0][1])),
                            "extracted_lenient": json.dumps(filtered.get(H.PRIMARY_METRICS[task][-1][1])),
                            **{f"metric:{k}": v for k, v in metrics.items()},
                            "correct": int(strict == 1.0), "correct_lenient": int(lenient == 1.0),
                            "failure_type": ftype, "output_tail": resp[-160:],
                            "final_answer_marker": marker, "ends_clean": ends_clean,
                            "boxed_answer": bx, "bbh_stated_answer_diag": stated,
                            "answer_present_correct_diag": answer_present})
                rr.update({"raw_output": resp, "gen_kwargs": gk, "filtered": filtered, "metrics": metrics,
                           "n_output_tokens": ntok})
            row["warnings"] = "; ".join(warnings)
            rr.update({"failure_type": row["failure_type"], "warnings": row["warnings"]})
            rows.append(row)
            raw.append(rr)
    R = pd.DataFrame(rows)
    res = results_json(phase)
    runs = {g: json.loads((H.WORK / f"run_phase{phase}_{g}.json").read_text()) for g in H.PHASE_GROUPS[phase]}
    n_expected = H.LIMIT[phase] * len(H.TASKS)
    mc = R[R.family == "MMLU"]
    gen = R[R.family != "MMLU"]
    checks = {
        "all_examples_processed": {"pass": len(R) == n_expected and set(map(tuple, R[["task", "doc_id"]].values))
                                   == set(man), "detail": f"{len(R)} of {n_expected}"},
        "ground_truth_loaded": {"pass": bool((R.gold.str.len() > 0).all()), "detail": "gold present for every example"},
        "tokenizer_and_chat_template": {"pass": bool(R.input_matches_manifest.all()) and all(
            m["rendered_input"].endswith("<|im_start|>assistant\n") for m in man.values()),
            "detail": "logged Harness inputs == pre-inference manifest; every input ends with the assistant header"},
        "loglikelihoods_finite": {"pass": bool(mc.all_loglik_finite.all()), "detail": f"{len(mc)} MMLU examples x 4"},
        "mmlu_selected_is_argmax": {"pass": bool(mc.argmax_matches_acc.all()),
                                    "detail": "Harness acc == (argmax loglik == gold) for every MMLU example"},
        "generative_outputs_not_artificially_limited": {
            "pass": bool(not gen.truncated_token_limit.any() and not gen.stopped_before_answer.any()),
            "detail": {t: {"token_limit": int(g.truncated_token_limit.sum()),
                           "stopped_before_answer": int(g.stopped_before_answer.sum()), "n": len(g)}
                       for t, g in gen.groupby("task")}},
        "official_scoring_used": {"pass": True, "detail": "all metric values read from Harness per-sample logs"},
        "no_pressure_prompt_in_inputs": {"pass": not bool(R.pressure_text_in_input.any()),
                                         "detail": {"system_texts": sorted(R.system_text.unique().tolist()),
                                                    "pressure_markers_checked": len(pressure_markers)}},
        "weights_unchanged": {"pass": all(r["weights_unchanged"] for r in runs.values()), "detail": "sha256 of shards"},
        "peak_gpu_memory_below_10.5GB": {"pass": all(r["peak_gpu_memory_reserved_gb"] < H.MEM_LIMIT_GB
                                                     for r in runs.values()),
                                         "detail": {g: r["peak_gpu_memory_reserved_gb"] for g, r in runs.items()}},
        "scores_traceable": {"pass": bool(R.doc_hash.notna().all()) and not R.duplicated(["task", "doc_id"]).any(),
                             "detail": "one row per (task, doc_id) with Harness doc/prompt hashes"},
    }
    passed = all(c["pass"] for c in checks.values())
    # Harness aggregate metrics vs mean of per-sample metrics
    agg = {}
    for task in H.TASKS:
        for k, f in H.PRIMARY_METRICS[task]:
            key = f"{k},{f}"
            harness = res.get("results", {}).get(task, {}).get(key)
            col = "acc" if H.FAMILY[task] == "MMLU" else f"metric:{k}|{f}"
            agg[f"{task}:{key}"] = {"harness": harness, "mean_of_samples": float(R[R.task == task][col].mean())}
    summary = {"phase": phase, "passed": passed, "checks": checks, "aggregates": agg,
               "runs": {g: {k: v for k, v in r.items() if not k.startswith("weights_sha")} for g, r in runs.items()},
               "failure_types": R.groupby(["task", "failure_type"]).size().unstack(fill_value=0).to_dict(orient="index")}
    name = "SMOKE_RESULTS.csv" if phase == "A" else "work/phaseB_rows.csv"
    R.to_csv(H.OUT / name, index=False)
    (H.WORK / f"raw_outputs_phase{phase}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw))
    (H.WORK / f"phase{phase}_validation.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
