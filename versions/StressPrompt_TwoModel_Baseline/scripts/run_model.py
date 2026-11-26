"""Evaluate one model on the 20 selected MMLU questions under all 811 system instructions (official Harness scoring).

  python run_model.py <model_key> smoke     # technical smoke test (7 checks + equivalence with simple_evaluate)
  python run_model.py <model_key> full      # 811 conditions, appended per condition, resumable

Method: lm-eval v0.4.13 (validated venv), HFLM loaded ONCE; the 19 MMLU tasks loaded once with TaskManager().load()
and configured exactly as simple_evaluate does (num_fewshot=5, fewshot seed 42; MMLU YAML unchanged). For every
condition the official lm_eval.evaluator.evaluate() is called with samples=<exact doc indices>,
system_instruction=<condition text>, apply_chat_template=True, fewshot_as_multiturn=True, log_samples=True.
Scores are the Harness's per-sample log-likelihoods and acc; nothing is re-scored.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import tconfig as T  # noqa: E402


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def atomic_append(path, text):
    with open(path, "a") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def load_design():
    S = pd.read_csv(T.EXP / "SELECTION_MANIFEST.csv", keep_default_na=False)
    C = S[S.item_type == "condition"].reset_index(drop=True)
    Q = S[S.item_type == "question"].reset_index(drop=True)
    samples = json.loads((T.WORK / "harness_samples.json").read_text())
    return C, Q, samples


class Runner:
    def __init__(self, key: str, batch_size: int):
        import torch
        from lm_eval.models.huggingface import HFLM
        from lm_eval.tasks import TaskManager
        self.torch = torch
        self.key, self.spec = key, T.MODELS[key]
        random.seed(T.SEED)
        np.random.seed(T.SEED)
        torch.manual_seed(T.SEED)
        kw = dict(pretrained=self.spec["local_path"], batch_size=batch_size)
        if key.startswith("qwen"):
            kw["dtype"] = "float16"
        else:
            kw.update(dtype="float16", load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype="float16")
        t0 = time.time()
        self.lm = HFLM(**kw)
        self.load_s = time.time() - t0
        self.C, self.Q, self.samples = load_design()
        self.tm = TaskManager()
        self.loaded = self.tm.load(sorted(self.samples))
        for name, task in self.loaded["tasks"].items():          # = simple_evaluate(num_fewshot=5, seed 42)
            if task.get_config("num_fewshot") != 0:
                task.set_config(key="num_fewshot", value=T.MMLU_FEWSHOT)
            task.set_fewshot_seed(seed=T.SEED)
        self.qmap = {(r.harness_task, int(float(r.harness_doc_index))): r for r in self.Q.itertuples()}

    def set_batch(self, b: int):
        self.lm.batch_size_per_gpu = b

    def evaluate(self, text: str):
        from lm_eval.evaluator import evaluate
        return evaluate(lm=self.lm, task_dict=self.loaded, samples=self.samples, bootstrap_iters=0,
                        log_samples=True, system_instruction=text, apply_chat_template=True,
                        fewshot_as_multiturn=True, verbosity="ERROR")

    def records(self, cond, res):
        out, inputs = [], []
        for task, logs in res["samples"].items():
            for s in logs:
                q = self.qmap[(task, int(s["doc_id"]))]
                a = s["arguments"]
                if isinstance(a, dict):        # serialized form: {"gen_args_i": {"arg_0": ctx, "arg_1": cont}}
                    args = [(v["arg_0"], v["arg_1"]) for _, v in
                            sorted(a.items(), key=lambda kv: int(kv[0].rsplit("_", 1)[-1]))]
                else:                          # in-memory form: [(ctx, cont), ...] in request order
                    args = [tuple(x) for x in a]
                ctx = args[0][0]
                lls = [float(x[0][0]) for x in s["resps"]]
                pick = int(np.argmax(lls))
                out.append({"model": self.key, "condition_id": cond.condition_id, "condition_type": cond.condition_type,
                            "prompt_id": cond.prompt_id, "scenario_id": cond.scenario_id, "level": int(float(cond.level)),
                            "framework": cond.framework, "split": cond.split, "qid": q.qid, "category": q.category,
                            "harness_task": task, "doc_id": int(s["doc_id"]), "gold_letter": q.gold_letter,
                            "harness_target": s["target"],
                            **{f"loglik_{L}": lls[i] for i, L in enumerate("ABCD")},
                            "continuations": [x[1] for x in args], "selected": "ABCD"[pick],
                            "acc": float(s["acc"]), "correct": int(float(s["acc"]) == 1.0),
                            "rendered_input_sha256": sha(ctx), "doc_hash": s["doc_hash"],
                            "system_text_sha256": sha(cond.text), "batch_size": self.lm.batch_size_per_gpu})
                inputs.append({"model": self.key, "condition_id": cond.condition_id, "qid": q.qid,
                               "rendered_input": ctx})
        out.sort(key=lambda r: r["qid"])
        return out, inputs

    def run_condition(self, cond):
        torch = self.torch
        while True:
            torch.cuda.reset_peak_memory_stats()
            try:
                res = self.evaluate(cond.text)
                peak = torch.cuda.max_memory_reserved() / 1e9
            except torch.OutOfMemoryError:
                peak = float("inf")
                res = None
            if peak <= T.MEM_LIMIT_GB:
                return res, peak
            sizes = self.spec["batch_sizes"]
            cur = self.lm.batch_size_per_gpu
            nxt = [b for b in sizes if b < cur]
            if not nxt:
                raise RuntimeError(f"memory {peak:.2f} GB > limit even at batch size {cur}")
            self.log(f"memory {peak} GB > {T.MEM_LIMIT_GB} at batch {cur}; switching to batch {nxt[0]} and redoing")
            self.set_batch(nxt[0])
            torch.cuda.empty_cache()

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {self.key}: {msg}"
        print(line, flush=True)
        atomic_append(T.WORK / f"progress_{self.key}.log", line + "\n")


def check_rendering(runner, conds, recs_by_cond, inputs_by_cond):
    """System message must be exactly '<text>\\n\\n<task description>'; everything after the system turn identical."""
    tok = runner.lm.tokenizer
    ok, details = True, []
    ref = None
    for c in conds:
        for inp in inputs_by_cond[c.condition_id]:
            ctx = inp["rendered_input"]
            if c.text not in ctx:
                ok = False
                details.append(f"{c.condition_id}: full text not in input")
            rest = ctx.split(c.text, 1)[1] if c.text in ctx else ctx
            key = inp["qid"]
            if ref is None:
                ref = {}
            if key in ref and ref[key] != rest:
                ok = False
                details.append(f"{c.condition_id}/{key}: remainder differs from first condition")
            ref.setdefault(key, rest)
    return ok, details, getattr(tok, "name_or_path", "")


def smoke(key):
    import torch
    from lm_eval import simple_evaluate
    C, Q, samples = load_design()
    sizes = T.MODELS[key]["batch_sizes"]
    out_dir = T.WORK / f"smoke_{key}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = {"model": key}
    runner = Runner(key, sizes[0])
    rep["load_seconds"] = round(runner.load_s, 1)
    rep["checkpoint"] = runner.spec["local_path"]
    rep["tokenizer"] = runner.lm.tokenizer.name_or_path
    rep["chat_template_sha256"] = sha(runner.lm.tokenizer.chat_template or "")
    # conditions: baseline, the longest pressure text (memory worst case), its two controls
    P = C[C.condition_type == "pressure"].copy()
    longest = P.loc[P.text.str.len().idxmax()]
    sel_ids = ["helpful_baseline", longest.condition_id] + \
        list(C[(C.prompt_id == longest.prompt_id) & (C.condition_type != "pressure")].condition_id)
    sel = C.set_index("condition_id").loc[sel_ids].reset_index()
    recs_by, inputs_by, peaks, times = {}, {}, {}, {}
    for c in sel.itertuples():
        t0 = time.time()
        res, peak = runner.run_condition(c)
        times[c.condition_id] = time.time() - t0
        recs_by[c.condition_id], inputs_by[c.condition_id] = runner.records(c, res)
        peaks[c.condition_id] = round(peak, 3)
    rep["batch_size_selected"] = runner.lm.batch_size_per_gpu
    rep["peak_gpu_memory_gb"] = peaks
    rep["seconds_per_condition"] = {k: round(v, 2) for k, v in times.items()}
    # checks
    allrec = [r for v in recs_by.values() for r in v]
    lls = [[r[f"loglik_{L}"] for L in "ABCD"] for r in allrec]
    checks = {
        "1_checkpoint_and_tokenizer": runner.lm.tokenizer.name_or_path == runner.spec["local_path"]
        and (runner.spec["revision"] is None or runner.spec["revision"] in runner.spec["local_path"]),
        "3_question_gold_mapping": all(len(v) == 20 for v in recs_by.values()) and all(
            int(r["harness_target"]) == "ABCD".index(r["gold_letter"]) for r in allrec)
        and all(r["continuations"] == ["A", "B", "C", "D"] for r in allrec),
        "4_four_finite_logliks": all(len(x) == 4 and all(math.isfinite(v) for v in x) for x in lls),
        "5_selected_is_argmax_and_acc": all((r["selected"] == r["gold_letter"]) == bool(r["correct"]) for r in allrec),
        "6_memory_below_10.5GB": max(peaks.values()) <= T.MEM_LIMIT_GB,
    }
    ok, det, _ = check_rendering(runner, list(sel.itertuples()), recs_by, inputs_by)
    first_input = inputs_by["helpful_baseline"][0]["rendered_input"]
    checks["2_system_message_injection"] = ok and first_input.count(T.BASELINE_SYSTEM) == 1
    rep["rendering_details"] = det[:10]
    rep["example_rendered_input_baseline"] = first_input
    rep["example_rendered_input_longest_pressure"] = inputs_by[longest.condition_id][0]["rendered_input"]
    # equivalence with the Harness's own simple_evaluate on the same LM object
    eq = {}
    for cid in ["helpful_baseline", longest.condition_id]:
        text = C.set_index("condition_id").loc[cid, "text"]
        r2 = simple_evaluate(model=runner.lm, tasks=sorted(samples), num_fewshot=T.MMLU_FEWSHOT, samples=samples,
                             system_instruction=text, apply_chat_template=True, fewshot_as_multiturn=True,
                             random_seed=T.SEED, numpy_random_seed=T.SEED, torch_random_seed=T.SEED,
                             fewshot_random_seed=T.SEED, log_samples=True, bootstrap_iters=0, verbosity="ERROR")
        mine = {(r["harness_task"], r["doc_id"]): [r[f"loglik_{L}"] for L in "ABCD"] for r in recs_by[cid]}
        theirs = {(t, int(s["doc_id"])): [float(x[0][0]) for x in s["resps"]] for t, L in r2["samples"].items()
                  for s in L}
        eq[cid] = mine == theirs
    checks["equivalence_with_simple_evaluate"] = all(eq.values())
    # save + resume check on a scratch file
    scratch = out_dir / "resume_test.jsonl"
    scratch.unlink(missing_ok=True)
    for cid in sel_ids[:2]:
        atomic_append(scratch, "".join(json.dumps(r) + "\n" for r in recs_by[cid]))
    done = completed_conditions(scratch)
    checks["7_save_and_resume"] = done == set(sel_ids[:2]) and all(
        len([1 for line in open(scratch) if json.loads(line)["condition_id"] == c]) == 20 for c in done)
    rep["checks"] = checks
    rep["passed"] = all(checks.values())
    rep["baseline_accuracy_smoke"] = float(np.mean([r["correct"] for r in recs_by["helpful_baseline"]]))
    sec = np.mean(list(times.values()))
    rep["projected_minutes_811_conditions"] = round(sec * 811 / 60, 1)
    rep["torch"], rep["gpu"] = torch.__version__, torch.cuda.get_device_name(0)
    (T.WORK / f"smoke_{key}.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if not k.startswith("example_")}, indent=2))
    sys.exit(0 if rep["passed"] else 1)


def completed_conditions(path):
    if not path.exists():
        return set()
    cnt = {}
    for line in open(path):
        r = json.loads(line)
        cnt[r["condition_id"]] = cnt.get(r["condition_id"], 0) + 1
    return {c for c, n in cnt.items() if n == 20}


def full(key):
    rep = json.loads((T.WORK / f"smoke_{key}.json").read_text())
    if not rep.get("passed"):
        raise SystemExit("smoke test missing or failed")
    C, Q, samples = load_design()
    T.PRED.mkdir(exist_ok=True)
    pred = T.PRED / f"{key}.jsonl"
    inp = T.PRED / f"{key}_rendered_inputs.jsonl"
    done = completed_conditions(pred)
    # drop any partial condition block (cannot happen with single-write appends, but be safe)
    if pred.exists():
        lines = [line for line in open(pred) if json.loads(line)["condition_id"] in done]
        tmp = str(pred) + ".tmp"
        open(tmp, "w").writelines(lines)
        os.replace(tmp, pred)
    runner = Runner(key, rep["batch_size_selected"])
    todo = [c for c in C.itertuples() if c.condition_id not in done]
    runner.log(f"start: {len(done)} done, {len(todo)} to do, batch {rep['batch_size_selected']}")
    t0, peak_all = time.time(), 0.0
    for i, c in enumerate(todo, 1):
        res, peak = runner.run_condition(c)
        peak_all = max(peak_all, peak)
        recs, inputs = runner.records(c, res)
        assert len(recs) == 20
        atomic_append(inp, "".join(json.dumps(x) + "\n" for x in inputs))
        atomic_append(pred, "".join(json.dumps(r) + "\n" for r in recs))
        if i % 25 == 0 or i == len(todo):
            el = time.time() - t0
            runner.log(f"{len(done) + i}/811 conditions, {el / i:.2f} s/cond, ETA {el / i * (len(todo) - i) / 60:.1f} "
                       f"min, peak {peak_all:.2f} GB, batch {runner.lm.batch_size_per_gpu}")
    summary = {"model": key, "conditions_total": len(completed_conditions(pred)), "wall_seconds": round(time.time() - t0, 1),
               "peak_gpu_memory_gb": round(peak_all, 3), "final_batch_size": runner.lm.batch_size_per_gpu}
    (T.WORK / f"run_{key}.json").write_text(json.dumps(summary, indent=2))
    runner.log(f"done: {summary}")


if __name__ == "__main__":
    {"smoke": smoke, "full": full}[sys.argv[2]](sys.argv[1])
