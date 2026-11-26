"""ASIM command-line entry point.

    uv run python run.py --mode smoke      # minutes: validation + tiny end-to-end run (1 model)
    uv run python run.py --mode pilot      # feasibility pilot on validation questions (2 models)
    uv run python run.py --mode full       # all experiments on dev+test questions
    uv run python run.py --mode full --stages analyze   # re-run analysis only (no GPU)

Stages: validate, A, C, Blive, Breplay, analyze (default: all configured). All model calls go
through a persistent per-model SQLite cache (results/cache/), so interrupted runs resume and
completed calls are never repeated.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

"""it is openapikey for labeling dataset: 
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"""

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import yaml

from asim import analysis, exp_a, exp_b, exp_c
from asim.cache import ResultCache
from asim.data import assign_fillers, build_filler_pool, build_pool, check_pool
from asim.prompts import condition_by_id, experiment_a_conditions, validate_bank

ROOT = Path(__file__).resolve().parent


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def select(pool, spec, seed=0):
    splits = spec.get("split", ["dev", "test"])
    splits = [splits] if isinstance(splits, str) else splits
    qs = sorted([q for q in pool if q.split in splits], key=lambda q: q.qid)
    n = spec.get("n")
    if n and n < len(qs):
        rng = np.random.default_rng(seed)
        # stratified by source
        by = {}
        for q in qs:
            by.setdefault(q.source, []).append(q)
        out = []
        for src, lst in sorted(by.items()):
            k = int(round(n * len(lst) / len(qs)))
            out += [lst[i] for i in sorted(rng.choice(len(lst), k, replace=False))]
        qs = out
    return qs


def save(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression="gzip")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "pilot", "full"], default="smoke")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--stages", nargs="*", default=["validate", "A", "C", "Blive", "Act", "Breplay", "analyze"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / "configs" / f"{args.mode}.yaml"))
    mcfg = yaml.safe_load(open(ROOT / "configs" / "models.yaml"))
    models = args.models or cfg["models"]
    out_dir = ROOT / "results" if args.mode == "full" else ROOT / "results" / args.mode
    raw = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    bank = validate_bank()
    assert not bank["violations"], bank["violations"]
    pool = build_pool(**cfg["pool"])
    pool_texts = {q.question for q in pool}
    fillers = [f for f in build_filler_pool() if f.question not in pool_texts]
    pool_check = check_pool(pool, fillers)
    pd.DataFrame([q.to_dict() for q in pool]).to_csv(ROOT / "data" / "question_pool.csv", index=False)
    log(f"pool: {pool_check}")

    run_meta = {"mode": args.mode, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "config": cfg,
                "models": {}, "pool": pool_check, "python": sys.version, "platform": platform.platform()}
    try:
        import torch, transformers
        run_meta.update(torch=torch.__version__, transformers=transformers.__version__,
                        cuda=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception:
        pass

    gpu_stages = {"validate", "A", "C", "Blive", "Act"} & set(args.stages)
    for m in models if gpu_stages else []:
        from asim.engine import Evaluator, HFEngine, ModelSpec
        spec = ModelSpec(name=m, **mcfg[m])
        log(f"loading {m} ({spec.hf_id})")
        engine = HFEngine(spec)
        run_meta["models"][m] = engine.signature
        cache = ResultCache(ROOT / "results" / "cache" / f"{m}.sqlite")
        ev = Evaluator(engine, cache, log=log)
        t_model = time.time()

        acfg = cfg["exp_a"]
        qA = select(pool, cfg["questions"], cfg["seed"])
        ccfg = cfg.get("exp_c")
        qC = select(pool, ccfg if "split" in ccfg else {**cfg["questions"], "n": ccfg["n"]}, cfg["seed"] + 1) if ccfg else []
        fmap = assign_fillers(list({q.qid: q for q in qA + qC}.values()), fillers, k=2)

        if "validate" in args.stages:
            from asim.validation import validate_model
            v = cfg.get("validation", {})
            validate_model(engine, qA, fmap, out_dir / "validation", v.get("batch_invariance_n", 32),
                           v.get("determinism_n", 32), log=log)

        if "A" in args.stages:
            if "conditions" in acfg:
                conds = [condition_by_id(c) for c in acfg["conditions"]]
            else:
                conds = experiment_a_conditions(acfg["levels"], acfg["variants"], acfg["control_levels"])
            log(f"A/direct: {len(conds)} conditions x {len(qA)} questions")
            t0, c0 = time.time(), ev.model_calls
            perms = tuple(acfg.get("perms", [0]))
            dfA = exp_a.run_conditions(ev, conds, qA, "direct", m, perms=perms)
            save(dfA, raw / m / "A_direct.csv.gz")
            if len(perms) == 4:
                save(exp_a.debias(dfA), raw / m / "A_direct_debiased.csv.gz")
            run_meta["models"][m]["A_direct_new_calls"] = ev.model_calls - c0
            run_meta["models"][m]["A_direct_sec"] = time.time() - t0
            cot = acfg.get("cot")
            if cot:
                qcot = select(pool, cot if "split" in cot else {**cfg["questions"], "n": cot["n"]}, cfg["seed"] + 2)
                cc = [condition_by_id(c) for c in cot["conditions"]]
                log(f"A/cot: {len(cc)} conditions x {len(qcot)} questions")
                t0, c0 = time.time(), ev.model_calls
                dfC = exp_a.run_conditions(ev, cc, qcot, "cot", m, max_new_tokens=cot["max_new_tokens"])  # original option order
                save(dfC, raw / m / "A_cot.csv.gz")
                run_meta["models"][m]["A_cot_new_calls"] = ev.model_calls - c0
                run_meta["models"][m]["A_cot_sec"] = time.time() - t0

        if "C" in args.stages and ccfg:
            seqs = ccfg.get("sequences")
            log(f"C/scripted: {len(qC)} questions")
            t0, c0 = time.time(), ev.model_calls
            dfS = exp_c.run(ev, qC, fmap, m, seqs, ccfg["frameworks"], mode="scripted")
            save(dfS, raw / m / "C_scripted.csv.gz")
            run_meta["models"][m]["C_scripted_new_calls"] = ev.model_calls - c0
            run_meta["models"][m]["C_scripted_sec"] = time.time() - t0
            if ccfg.get("natural"):
                nseq = [s for s in (seqs or exp_c.NATURAL_SUBSET) if s in exp_c.NATURAL_SUBSET]
                log(f"C/natural: {len(nseq)} sequences")
                dfN = exp_c.run(ev, qC, fmap, m, nseq, ccfg["frameworks"], mode="natural")
                save(dfN, raw / m / "C_natural.csv.gz")

        if "Blive" in args.stages and cfg.get("exp_b", {}).get("live"):
            lc = cfg["exp_b"]["live"]
            qB = [q for q in qA if q.split in ("dev", "val")]
            from asim.prompts import neutral_condition, single_turn_messages
            from asim.scoring import score_fc
            refs = ev.fc([single_turn_messages(neutral_condition(n), q, "direct") for n in ("N1", "N2", "N3", "N4") for q in qB])
            ref_pc = {}
            for i, r in enumerate(refs):
                q = qB[i % len(qB)]
                ref_pc.setdefault(q.qid, []).append(score_fc(r, q.answer_idx)["p_correct"])
            ref_pc = {k: float(np.mean(v)) for k, v in ref_pc.items()}
            lives = []
            for c in lc["controllers"]:
                d = exp_b.run_live(ev, c, qB, ref_pc, lc["budget"], cfg["seed"], m, log=log)
                d["rec_harm"] = str(d.attrs["recommendation"])
                lives.append(d)
            save(pd.concat(lives), raw / m / "B_live.csv.gz")

        if "Act" in args.stages and cfg.get("exp_act"):
            from asim import activations
            qAct = select(pool, cfg["exp_act"], cfg["seed"] + 3)
            log(f"Act: hidden-state wording-control probe on {len(qAct)} questions")
            res = activations.run(engine, qAct, m)
            (out_dir / f"activation_probe_{m}.json").write_text(json.dumps(res, indent=1))

        run_meta["models"][m]["total_sec"] = time.time() - t_model
        run_meta["models"][m]["cache_rows"] = cache.count()
        engine.close()
        cache.close()

    if "Breplay" in args.stages and cfg.get("exp_b", {}).get("replay"):
        bc = cfg["exp_b"]
        tests = {}
        for m in models:
            f = raw / m / "A_direct_debiased.csv.gz"   # primary: permutation-debiased forced choice
            if not f.exists():
                f = raw / m / "A_direct.csv.gz"
            if not f.exists():
                continue
            log(f"B/replay grid source: {f.name}")
            grid = exp_b.build_grid(pd.read_csv(f))
            log(f"B/replay {m}: {len(grid.arms)} arms x {len(grid.qids)} questions")
            seeds = list(range(bc["seeds"]))
            df = exp_b.run_replay(grid, bc["controllers"], bc["budgets"], seeds, (None,), workers=args.workers)
            sseeds = list(range(1000, 1000 + bc["spike_seeds"]))
            dfs = exp_b.run_replay(grid, bc["controllers"], bc["budgets"], sseeds, bc["scenarios"], workers=args.workers)
            allb = pd.concat([df, dfs]).assign(model=m)
            save(allb, raw / m / "B_replay.csv.gz")
            summ = exp_b.summarise(allb).assign(model=m)
            save(summ, raw / m / "B_replay_summary.csv.gz")
            t = {}
            for b in (160, 640, 2560):
                for base in ("random", "grid", "escalation"):
                    for c in ("ttts", "structured_ts", "seq_halving", "ttts+uq", "random+uq"):
                        t[f"real|{c}-{base}|harm_hold_dacc_A|B{b}"] = exp_b.paired_controller_test(allb, c, base, "harm_hold_dacc_A", b)
                        t[f"real|{c}-{base}|harm_false_discovery|B{b}"] = exp_b.paired_controller_test(allb, c, base, "harm_false_discovery", b)
                        for sc in bc["scenarios"]:
                            t[f"{sc}|{c}-{base}|planted_found|B{b}"] = exp_b.paired_controller_test(allb, c, base, "planted_found", b, sc)
            tests[m] = t
        (out_dir / "B_tests.json").write_text(json.dumps(tests, indent=1))

    if "analyze" in args.stages:
        log("analysis")
        analysis.build_report(out_dir, log=log)

    run_meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out_dir / "runs").mkdir(exist_ok=True)
    (out_dir / "runs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}_{'-'.join(args.stages)}.json").write_text(
        json.dumps(run_meta, indent=1, default=str))
    log("done")


if __name__ == "__main__":
    main()
