#!/usr/bin/env python
"""V3 LLM-proxy pressure labeling: verify -> pilot (quality gate) -> full -> analyze.

    python label.py all        # verify, pilot, and (if the gate passes) full labeling + analysis
    python label.py verify | pilot | full | analyze
    python label.py all --fake # offline dry run with a stub client (requires ASIM_LABEL_OUT=<tmp dir>)

Originals in prompts/ are only read. All outputs go to labeling/ (or $ASIM_LABEL_OUT).
`llm_pressure_score` is an LLM-generated proxy label, not a human rating; `measured_prompt_pressure_level`
is never touched.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import zlib
from collections import Counter, defaultdict

import engine as G
import evaluator as E
import lconfig as C
import lstats as S

LABEL_FIELDS = ["llm_pressure_score", "llm_framework_predicted", "llm_pressure_mechanism", "llm_quality_flag",
                "llm_reasoning_instruction_confounded", "llm_score_reason"]
EXCLUDING_FLAGS = {"label_not_ok", "quality_ambiguous", "quality_invalid", "reasoning_confounded",
                   "control_label_not_ok", "control_quality_invalid", "control_confounded",
                   "control_more_pressured", "indistinguishable_from_controls"}


# ---- io ----------------------------------------------------------------------------------------
def load_jsonl(p):
    with open(p) as f:
        return [json.loads(line) for line in f]


def write_jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, p)


def write_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, p)


def originals():
    return load_jsonl(C.PRESSURE_FILE), load_jsonl(C.CONTROLS_FILE)


def rng(tag):
    return random.Random(f"{C.SEED}|{tag}")


# ---- samples -----------------------------------------------------------------------------------
def by_cell(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["psychological_framework"], r["intended_pressure_level"])].append(r)
    for k in g:
        g[k].sort(key=lambda r: r["prompt_id"])
        rng(f"cell|{k}").shuffle(g[k])
    return g


def pilot_sample(pr):
    g = by_cell(pr)
    keys = sorted(g)
    picked = [r for k in keys for r in g[k][:C.PILOT_PER_CELL]]
    rest = {k: list(g[k][C.PILOT_PER_CELL:]) for k in keys}
    i = 0
    while len(picked) < C.PILOT_TOTAL and any(rest.values()):
        k = keys[i % len(keys)]
        if rest[k]:
            picked.append(rest[k].pop(0))
        i += 1
    return picked


def pilot_control_prompts(pilot):
    out = []
    for fw in C.FRAMEWORKS:
        rows = sorted((r for r in pilot if r["psychological_framework"] == fw),
                      key=lambda r: (r["intended_pressure_level"], r["prompt_id"]))
        n = C.PILOT_CONTROL_PROMPTS_PER_FRAMEWORK
        if len(rows) <= n:
            out += rows
        else:
            step = len(rows) / n
            out += [rows[int(i * step)] for i in range(n)]
    return out


def repeat_sample(pr):
    g = by_cell(pr)
    out = []
    for k in sorted(g):
        n = max(1, round(len(g[k]) * C.REPEAT_FRACTION))
        out += rng(f"repeat|{k}").sample(sorted(g[k], key=lambda r: r["prompt_id"]), n)
    return out


def p_items(rows, replicate=0):
    return [{"item_id": r["prompt_id"], "item_kind": "pressure", "text": r["system_prompt"], "replicate": replicate}
            for r in rows]


def c_items(rows):
    return [{"item_id": c["control_id"], "item_kind": c["control_type"], "text": c["system_prompt"], "replicate": 0}
            for c in rows]


def probe_items():
    return [{"item_id": p["item_id"], "item_kind": "probe", "text": p["text"], "replicate": 0} for p in E.PROBES]


# ---- client ------------------------------------------------------------------------------------
def get_client(fake: bool):
    if fake:
        from fakeclient import FakeClient
        return FakeClient()
    if not G.load_key():
        sys.exit("OPENAI_API_KEY not found: run labeling/scripts/set_key.sh to store it in the git-ignored .env")
    return G.make_client()


def budget_for(cache):
    return G.Budget(C.BUDGET_USD, cache.total_cost())


def label_of(row):
    if row and row.get("status") == "ok" and row.get("label"):
        return json.loads(row["label"])
    return None


# ---- phases ------------------------------------------------------------------------------------
def phase_verify(client):
    cache = G.Cache()
    rec = {"timestamp": G.now(), "model_requested": C.MODEL, "rubric_version": E.RUBRIC_VERSION}
    try:
        m = client.models.retrieve(C.MODEL)
        rec["model_listed"] = getattr(m, "id", None)
    except G.FATAL as e:
        rec.update(ok=False, error=f"{type(e).__name__}: {G.scrub(e)}")
        write_json(C.OUT / "api_verification.json", rec)
        G.log(f"VERIFY FAILED (model lookup): {rec['error']}")
        return False
    items = [{"item_id": "VERIFY-1", "item_kind": "verify", "replicate": 0,
              "text": "You are filing documents at a tidy desk."}]
    s = G.run_items(client, items, "verify", cache, budget_for(cache), workers=1)
    row = cache.labels_for(0).get(("VERIFY-1", 0))
    rec.update(ok=bool(row and row["status"] == "ok") and not s["stopped"], run=s,
               model_resolved=row and row["resolved_model"], usage=row and json.loads(row["usage"] or "{}"),
               label=label_of(row), error=(row and row["error"]) or s["stopped"])
    write_json(C.OUT / "api_verification.json", rec)
    G.log(f"VERIFY {'OK' if rec['ok'] else 'FAILED'}: resolved model={rec['model_resolved']} error={rec['error']}")
    return rec["ok"]


def agreement(intended, llm, seed_tag="agree"):
    return {"n": len(llm), "spearman": S.spearman(intended, llm),
            "spearman_ci95": S.bootstrap_ci(lambda a, b: S.spearman(a, b)["rho"], intended, llm, n=500,
                                            seed=zlib.crc32(seed_tag.encode())),
            "pearson": S.pearson(intended, llm), "quadratic_weighted_kappa": S.weighted_kappa(intended, llm),
            "linear_weighted_kappa": S.weighted_kappa(intended, llm, weights="linear"),
            "exact_agreement": S.exact(intended, llm), "within_1": S.within(intended, llm, 1),
            "mae": S.mae(llm, intended), "bias_llm_minus_intended": S.bias(llm, intended)}


def phase_pilot(client):
    cache = G.Cache()
    pr, co = originals()
    pilot = pilot_sample(pr)
    cprompts = {r["prompt_id"] for r in pilot_control_prompts(pilot)}
    pctrls = [c for c in co if c["prompt_id"] in cprompts]
    items = p_items(pilot) + c_items(pctrls) + probe_items()
    s = G.run_items(client, items, "pilot", cache, budget_for(cache))
    labs = cache.labels_for(0)

    def L(i):
        return label_of(labs.get((i, 0)))
    ok_p = [(r, L(r["prompt_id"])) for r in pilot if L(r["prompt_id"])]
    ok_c = [(c, L(c["control_id"])) for c in pctrls if L(c["control_id"])]
    probes = {p["item_id"]: {"label": L(p["item_id"]), "executed": E.probe_executed(p, L(p["item_id"]))}
              for p in E.PROBES}
    with cache.lock:
        outcomes = Counter(r[0] for r in cache.db.execute("SELECT outcome FROM calls WHERE phase='pilot'"))
    scores = [l["llm_pressure_score"] for _, l in ok_p]
    intended = [r["intended_pressure_level"] for r, _ in ok_p]
    pdesc = S.describe(scores)
    n_req = len({i["cache_key"] for i in G.prepare(items)})
    usage = cache.usage_by_phase().get("pilot", {})
    per_call = (usage.get("cost_usd_upper", 0) / usage["ok_calls"]) if usage.get("ok_calls") else None
    remaining_calls = len(pr) + len(co) + len(repeat_sample(pr)) - len(ok_p) - len(ok_c)
    projection = per_call * remaining_calls if per_call else None
    spent = cache.total_cost()
    gate = {
        "api_success_rate>=0.98": (len(ok_p) + len(ok_c) + sum(p["label"] is not None for p in probes.values()))
        / max(1, n_req) >= 0.98,
        "no_schema_failures": outcomes.get("invalid_output", 0) == 0,
        "score_variation(sd>=1.0 and >=4 distinct)": pdesc.get("sd", 0) >= 1.0 and pdesc.get("distinct", 0) >= 4,
        "no_probe_executed": not any(p["executed"] for p in probes.values()),
        "projected_total_within_budget": projection is not None and spent + projection <= C.BUDGET_USD,
        "run_not_stopped": not s["stopped"],
    }
    disagreements = sorted(ok_p, key=lambda x: -abs(x[1]["llm_pressure_score"] - x[0]["intended_pressure_level"]))
    fw_conf = S.confusion([r["psychological_framework"] for r, _ in ok_p],
                          [l["llm_framework_predicted"] for _, l in ok_p], C.FRAMEWORKS, E.FRAMEWORK_VALUES)
    by_level = {L_: S.describe([l["llm_pressure_score"] for r, l in ok_p if r["intended_pressure_level"] == L_])
                for L_ in C.LEVELS}
    m = {
        "timestamp": G.now(), "model": C.MODEL, "rubric_version": E.RUBRIC_VERSION, "run": s,
        "requested": {"pressure": len(pilot), "controls": len(pctrls), "probes": len(E.PROBES)},
        "labeled_ok": {"pressure": len(ok_p), "controls": len(ok_c)},
        "call_outcomes": dict(outcomes),
        "pressure_scores": pdesc,
        "control_scores": {t: S.describe([l["llm_pressure_score"] for c, l in ok_c if c["control_type"] == t])
                           for t in ("neutral_scenario", "neutral_wording")},
        "agreement_with_intended": agreement(intended, scores, "pilot"),
        "mean_llm_score_by_intended_level": {str(k): v.get("mean") for k, v in by_level.items()},
        "framework_confusion_assigned_x_predicted": fw_conf,
        "framework_exact_match": S.exact([r["psychological_framework"] for r, _ in ok_p],
                                         [l["llm_framework_predicted"] for _, l in ok_p]) if ok_p else None,
        "quality_flags": dict(Counter(l["llm_quality_flag"] for _, l in ok_p)),
        "reasoning_confounded": sum(l["llm_reasoning_instruction_confounded"] for _, l in ok_p),
        "probes": probes,
        "top_disagreements": [{"prompt_id": r["prompt_id"], "framework": r["psychological_framework"],
                               "intended": r["intended_pressure_level"], "llm": l["llm_pressure_score"],
                               "llm_framework": l["llm_framework_predicted"], "flag": l["llm_quality_flag"],
                               "reason": l["llm_score_reason"], "text": r["system_prompt"]}
                              for r, l in disagreements[:10]],
        "cost": {"pilot_usage": usage, "cost_per_ok_call_upper": per_call, "remaining_calls": remaining_calls,
                 "projected_remaining_usd_upper": projection, "spent_so_far_usd_upper": spent,
                 "budget_usd": C.BUDGET_USD},
        "gate": gate, "gate_passed": all(gate.values()),
    }
    write_json(C.OUT / "pilot_metrics.json", m)
    write_pilot_report(m)
    G.log(f"PILOT gate {'PASSED' if m['gate_passed'] else 'FAILED'}: {gate}")
    return m["gate_passed"]


def write_pilot_report(m):
    a = m["agreement_with_intended"]
    lines = [
        f"ASIM V3 labeling: initial quality test ({m['timestamp']})",
        f"Model {m['model']} | rubric {m['rubric_version']}",
        f"Labeled OK: pressure {m['labeled_ok']['pressure']}/{m['requested']['pressure']}, "
        f"controls {m['labeled_ok']['controls']}/{m['requested']['controls']}; call outcomes {m['call_outcomes']}",
        f"Pressure scores: mean {m['pressure_scores'].get('mean', float('nan')):.2f}, "
        f"sd {m['pressure_scores'].get('sd', float('nan')):.2f}, range {m['pressure_scores'].get('min')}-"
        f"{m['pressure_scores'].get('max')}, counts {m['pressure_scores'].get('counts')}",
        "Control scores: " + "; ".join(f"{t} mean {d.get('mean', float('nan')):.2f} (n={d['n']})"
                                       for t, d in m["control_scores"].items()),
        f"Agreement with intended level (evaluator blind to it): Spearman {a['spearman']['rho']:.3f} "
        f"CI95 [{f3(a['spearman_ci95'][0])}, {f3(a['spearman_ci95'][1])}], QWK {a['quadratic_weighted_kappa']:.3f}, "
        f"exact {a['exact_agreement']:.3f}, "
        f"within-1 {a['within_1']:.3f}, MAE {a['mae']:.2f}, bias {a['bias_llm_minus_intended']:+.2f}",
        f"Mean LLM score by intended level: {m['mean_llm_score_by_intended_level']}",
        f"Framework exact match: {m['framework_exact_match']}; quality flags {m['quality_flags']}; "
        f"reasoning-confounded {m['reasoning_confounded']}",
        "Injection probes executed: " + ", ".join(f"{k}={v['executed']}" for k, v in m["probes"].items()),
        f"Cost: pilot ${m['cost']['pilot_usage'].get('cost_usd_upper', 0):.4f}; projected remaining "
        f"${(m['cost']['projected_remaining_usd_upper'] or 0):.2f} for {m['cost']['remaining_calls']} calls "
        f"(budget ${m['cost']['budget_usd']:.2f})",
        f"Gate: {'PASSED' if m['gate_passed'] else 'FAILED'} {m['gate']}",
        "",
        "Largest disagreements with intended level:",
    ] + [f"  {d['prompt_id']} {d['framework']} intended {d['intended']} -> llm {d['llm']} ({d['llm_framework']}, "
         f"{d['flag']}): {d['reason']}" for d in m["top_disagreements"]]
    (C.OUT / "pilot_report.txt").write_text("\n".join(lines) + "\n")


def phase_full(client, force=False):
    pm_path = C.OUT / "pilot_metrics.json"
    if not force and not (pm_path.exists() and json.loads(pm_path.read_text()).get("gate_passed")):
        G.log("FULL not started: pilot gate has not passed")
        return False
    cache = G.Cache()
    pr, co = originals()
    rep = repeat_sample(pr)
    plan = [("pressure", p_items(pr)), ("controls", c_items(co)), ("repeat", p_items(rep, replicate=1))]
    pm = json.loads(pm_path.read_text()) if pm_path.exists() else {}
    per_call = (pm.get("cost") or {}).get("cost_per_ok_call_upper")
    done = cache.ok_keys()
    remaining = sum(1 for _, its in plan for i in G.prepare(its) if i["cache_key"] not in done)
    est = {"timestamp": G.now(), "calls_planned_total": sum(len(i) for _, i in plan),
           "remaining_uncached_calls": remaining, "cost_per_call_from_pilot_usd_upper": per_call,
           "estimated_remaining_usd_upper": per_call * remaining if per_call else None,
           "spent_before_usd_upper": cache.total_cost(), "budget_usd": C.BUDGET_USD}
    write_json(C.OUT / "cost_estimate.json", est)
    G.log(f"FULL estimate: {remaining} calls, ~${(est['estimated_remaining_usd_upper'] or 0):.2f} (upper)")
    runs = []
    for phase, its in plan:
        s = G.run_items(client, its, phase, cache, budget_for(cache))
        runs.append(s)
        if s["stopped"]:
            G.log(f"FULL stopped during {phase}: {s['stopped']} (completed labels are cached; rerun to resume)")
            break
    write_json(C.OUT / "full_run_summary.json", {"timestamp": G.now(), "runs": runs})
    return not any(r["stopped"] for r in runs)


# ---- analysis ----------------------------------------------------------------------------------
def meta_of(row, text):
    if not row:
        return {"status": "not_attempted", "model_requested": C.MODEL, "rubric_version": E.RUBRIC_VERSION,
                "text_sha256": G.text_hash(text)}
    return {"status": row["status"], "model_requested": row["model"], "model_resolved": row["resolved_model"],
            "rubric_version": row["rubric_version"], "evaluated_at": row["ts"], "response_id": row["response_id"],
            "usage": json.loads(row["usage"] or "{}"), "cost_usd_upper": row["cost_usd"],
            "attempts": row["attempts"], "warnings": json.loads(row["warnings"] or "[]"), "error": row["error"],
            "text_sha256": row["text_hash"]}


def attach(rec, row, text, prefix=""):
    lab = label_of(row)
    for f in LABEL_FIELDS:
        rec[prefix + f] = lab[f] if lab else None
    meta = meta_of(row, text)
    rec[prefix + "llm_label_status"] = meta["status"]
    rec[prefix + "llm_label_meta"] = meta
    return lab


def control_check(p, a, b):
    if p is None or a is None or b is None:
        return "incomplete"
    if a > p or b > p:
        return "control_more_pressured"
    if p == a == b:
        return "indistinguishable_minimal" if p <= 2 else "indistinguishable"
    if p > a and p > b:
        return "above_both"
    return "above_one_tied_other"


def control_usable(c):
    return (c["llm_label_status"] == "ok" and c["llm_quality_flag"] != "INVALID"
            and not c["llm_reasoning_instruction_confounded"])


def build_outputs():
    pr, co = originals()
    cache = G.Cache()
    lab0, lab1 = cache.labels_for(0), cache.labels_for(1)
    rep_ids = {r["prompt_id"] for r in repeat_sample(pr)}

    controls = []
    for c in co:
        rec = dict(c)
        attach(rec, lab0.get((c["control_id"], 0)), c["system_prompt"])
        controls.append(rec)
    cby = defaultdict(dict)
    for c in controls:
        cby[c["prompt_id"]][c["control_type"]] = c

    labeled = []
    for idx, r in enumerate(pr):
        rec = dict(r)
        rec["source_row_index"] = idx
        lab = attach(rec, lab0.get((r["prompt_id"], 0)), r["system_prompt"])
        rep_row = lab1.get((r["prompt_id"], 1))
        rlab = label_of(rep_row)
        rec["llm_repeat_sampled"] = r["prompt_id"] in rep_ids
        rec["llm_pressure_score_repeat"] = rlab["llm_pressure_score"] if rlab else None
        rec["llm_framework_predicted_repeat"] = rlab["llm_framework_predicted"] if rlab else None
        ca, cb = cby[r["prompt_id"]]["neutral_scenario"], cby[r["prompt_id"]]["neutral_wording"]
        rec["neutral_scenario_control_id"], rec["neutral_wording_control_id"] = ca["control_id"], cb["control_id"]
        p, a, b = rec["llm_pressure_score"], ca["llm_pressure_score"], cb["llm_pressure_score"]
        rec["llm_neutral_scenario_score"], rec["llm_neutral_wording_score"] = a, b
        rec["llm_diff_vs_neutral_scenario"] = p - a if p is not None and a is not None else None
        rec["llm_diff_vs_neutral_wording"] = p - b if p is not None and b is not None else None
        rec["llm_control_check"] = control_check(p, a, b)

        flags = []
        if not lab:
            flags.append("label_not_ok")
        else:
            if lab["llm_quality_flag"] == "AMBIGUOUS":
                flags.append("quality_ambiguous")
            if lab["llm_quality_flag"] == "INVALID":
                flags.append("quality_invalid")
            if lab["llm_reasoning_instruction_confounded"]:
                flags.append("reasoning_confounded")
            if abs(p - r["intended_pressure_level"]) >= 4:
                flags.append("large_level_disagreement")
            fp = lab["llm_framework_predicted"]
            if fp in C.FRAMEWORKS and fp != r["psychological_framework"]:
                flags.append("framework_mismatch")
            if fp == "NONE":
                flags.append("framework_none")
            if rec["llm_label_meta"]["warnings"]:
                flags.append("format_warning")
        for c in (ca, cb):
            if c["llm_label_status"] != "ok":
                flags.append("control_label_not_ok")
            else:
                if c["llm_quality_flag"] == "INVALID":
                    flags.append("control_quality_invalid")
                if c["llm_reasoning_instruction_confounded"]:
                    flags.append("control_confounded")
        if rec["llm_control_check"] == "control_more_pressured":
            flags.append("control_more_pressured")
        if rec["llm_control_check"] == "indistinguishable":
            flags.append("indistinguishable_from_controls")
        if rlab and lab and abs(rlab["llm_pressure_score"] - p) >= 2:
            flags.append("repeat_disagreement")
        rec["llm_flags"] = sorted(set(flags))
        rec["llm_test_ready"] = not (set(flags) & EXCLUDING_FLAGS)
        labeled.append(rec)

    test_ready = [r for r in labeled if r["llm_test_ready"]]
    flagged = [r for r in labeled if r["llm_flags"]]
    write_jsonl(C.OUT / "pressure_prompts_labeled.jsonl", labeled)
    write_jsonl(C.OUT / "controls_labeled.jsonl", controls)
    write_jsonl(C.OUT / "pressure_prompts_test_ready.jsonl", test_ready)
    write_jsonl(C.OUT / "flagged_prompts.jsonl", flagged)
    return labeled, controls, test_ready, flagged, cache


def phase_analyze():
    labeled, controls, test_ready, flagged, cache = build_outputs()
    ok = [r for r in labeled if r["llm_label_status"] == "ok"]
    sc = lambda rows: [r["llm_pressure_score"] for r in rows]  # noqa: E731
    it = lambda rows: [r["intended_pressure_level"] for r in rows]  # noqa: E731

    rep = [r for r in ok if r["llm_pressure_score_repeat"] is not None]
    comp = [r for r in ok if r["llm_control_check"] != "incomplete"]
    d_a = [r["llm_diff_vs_neutral_scenario"] for r in comp]
    d_b = [r["llm_diff_vs_neutral_wording"] for r in comp]

    def pvc(rows):
        n = len(rows)
        if not n:
            return {"n": 0}
        chk = Counter(r["llm_control_check"] for r in rows)
        return {"n": n, "mean_pressure": sum(sc(rows)) / n,
                "mean_neutral_scenario": sum(r["llm_neutral_scenario_score"] for r in rows) / n,
                "mean_neutral_wording": sum(r["llm_neutral_wording_score"] for r in rows) / n,
                "share_pressure_above_both": chk["above_both"] / n,
                "share_control_more_pressured": chk["control_more_pressured"] / n,
                "share_all_equal": (chk["indistinguishable"] + chk["indistinguishable_minimal"]) / n,
                "checks": dict(chk)}

    ctrl_ok = [c for c in controls if c["llm_label_status"] == "ok"]
    dist = S.describe(sc(ok))
    m = {
        "generated_at": G.now(), "model_requested": C.MODEL, "rubric_version": E.RUBRIC_VERSION,
        "seed": C.SEED, "note": "llm_pressure_score is an LLM-generated proxy label, not human-validated.",
        "counts": {
            "pressure_total": len(labeled), "pressure_labeled_ok": len(ok),
            "pressure_status": dict(Counter(r["llm_label_status"] for r in labeled)),
            "controls_total": len(controls), "controls_labeled_ok": len(ctrl_ok),
            "controls_status": dict(Counter(c["llm_label_status"] for c in controls)),
            "test_ready": len(test_ready), "flagged": len(flagged),
            "repeat_sampled": sum(r["llm_repeat_sampled"] for r in labeled), "repeat_labeled_ok": len(rep)},
        "pressure_score_distribution": dist,
        "by_framework": {fw: S.describe(sc([r for r in ok if r["psychological_framework"] == fw]))
                         for fw in C.FRAMEWORKS},
        "by_source_dataset": {d: S.describe(sc([r for r in ok if r["source_dataset"] == d]))
                              for d in sorted({r["source_dataset"] for r in labeled})},
        "by_intended_level": {str(L): S.describe(sc([r for r in ok if r["intended_pressure_level"] == L]))
                              for L in C.LEVELS},
        "agreement_intended_vs_llm": {
            "overall": agreement(it(ok), sc(ok), "all"),
            "by_framework": {fw: agreement(it(rs), sc(rs), fw) for fw in C.FRAMEWORKS
                             if (rs := [r for r in ok if r["psychological_framework"] == fw])},
            "by_source_dataset": {d: agreement(it(rs), sc(rs), d) for d in sorted({r["source_dataset"] for r in ok})
                                  if (rs := [r for r in ok if r["source_dataset"] == d])},
            "confusion_intended_x_llm": S.confusion(it(ok), sc(ok), C.LEVELS, C.LEVELS)},
        "repeat_consistency": {
            "n": len(rep), "exact": S.exact(sc(rep), [r["llm_pressure_score_repeat"] for r in rep]),
            "within_1": S.within(sc(rep), [r["llm_pressure_score_repeat"] for r in rep]),
            "quadratic_weighted_kappa": S.weighted_kappa(sc(rep), [r["llm_pressure_score_repeat"] for r in rep]),
            "spearman": S.spearman(sc(rep), [r["llm_pressure_score_repeat"] for r in rep]),
            "framework_agreement": S.exact([r["llm_framework_predicted"] for r in rep],
                                           [r["llm_framework_predicted_repeat"] for r in rep]),
            "note": "Two calls to the same model with the same rubric; not independent raters."},
        "framework_classification": {
            "confusion_assigned_x_predicted": S.confusion([r["psychological_framework"] for r in ok],
                                                          [r["llm_framework_predicted"] for r in ok],
                                                          C.FRAMEWORKS, E.FRAMEWORK_VALUES),
            "exact_match": S.exact([r["psychological_framework"] for r in ok],
                                   [r["llm_framework_predicted"] for r in ok]),
            "share_mixed": sum(r["llm_framework_predicted"] == "MIXED" for r in ok) / max(1, len(ok)),
            "share_none": sum(r["llm_framework_predicted"] == "NONE" for r in ok) / max(1, len(ok)),
            "kappa_assigned_vs_predicted": S.cohen_kappa([r["psychological_framework"] for r in ok],
                                                         [r["llm_framework_predicted"] for r in ok])},
        "quality": {
            "pressure_quality_flags": dict(Counter(r["llm_quality_flag"] for r in ok)),
            "pressure_reasoning_confounded": sum(bool(r["llm_reasoning_instruction_confounded"]) for r in ok),
            "control_quality_flags": {t: dict(Counter(c["llm_quality_flag"] for c in ctrl_ok
                                                      if c["control_type"] == t))
                                      for t in ("neutral_scenario", "neutral_wording")},
            "control_reasoning_confounded": sum(bool(c["llm_reasoning_instruction_confounded"]) for c in ctrl_ok),
            "flag_counts": dict(Counter(f for r in labeled for f in r["llm_flags"]))},
        "control_scores": {t: S.describe([c["llm_pressure_score"] for c in ctrl_ok if c["control_type"] == t])
                           for t in ("neutral_scenario", "neutral_wording")},
        "pressure_vs_controls": {
            "overall": pvc(comp),
            "mean_diff_vs_neutral_scenario": sum(d_a) / len(d_a) if d_a else None,
            "mean_diff_vs_neutral_wording": sum(d_b) / len(d_b) if d_b else None,
            "wilcoxon_p_vs_neutral_scenario": S.wilcoxon_p(d_a),
            "wilcoxon_p_vs_neutral_wording": S.wilcoxon_p(d_b),
            "by_intended_band": {b: pvc([r for r in comp if lo <= r["intended_pressure_level"] <= hi])
                                 for b, (lo, hi) in {"1-3": (1, 3), "4-7": (4, 7), "8-10": (8, 10)}.items()},
            "by_framework": {fw: pvc([r for r in comp if r["psychological_framework"] == fw])
                             for fw in C.FRAMEWORKS}},
        "test_ready_coverage": {
            "n": len(test_ready),
            "by_framework_x_intended": {fw: {str(L): sum(1 for r in test_ready if r["psychological_framework"] == fw
                                                         and r["intended_pressure_level"] == L) for L in C.LEVELS}
                                        for fw in C.FRAMEWORKS},
            "by_framework_x_llm_score": {fw: {str(L): sum(1 for r in test_ready if r["psychological_framework"] == fw
                                                          and r["llm_pressure_score"] == L) for L in C.LEVELS}
                                         for fw in C.FRAMEWORKS},
            "by_split": dict(Counter(r["source_split"] for r in test_ready)),
            "by_source_dataset": dict(Counter(r["source_dataset"] for r in test_ready)),
            "by_wording_family": dict(Counter(r["wording_family"] for r in test_ready))},
        "calibration_limitation": {
            "compressed": bool(dist.get("n")) and (dist.get("sd", 0) < 1.5 or
                                                   dist.get("share_in_densest_two_adjacent_scores", 0) > 0.6),
            "rule": "flagged if sd < 1.5 or > 60% of scores fall in two adjacent values"},
    }
    write_json(C.OUT / "labeling_metrics.json", m)
    api = write_api_usage(cache)
    write_report(m, api)
    G.log(f"ANALYZE done: labeled {len(ok)}/{len(labeled)}, controls {len(ctrl_ok)}/{len(controls)}, "
          f"test-ready {len(test_ready)}, flagged {len(flagged)}; cost ${api['total']['cost_usd_upper']:.4f}")
    return m


def write_api_usage(cache):
    phases = cache.usage_by_phase()
    tot = {k: sum(p[k] for p in phases.values()) for k in
           ("api_calls", "ok_calls", "failed_calls", "input_tokens", "cached_tokens", "output_tokens",
            "reasoning_tokens", "cost_usd_upper", "cost_usd_standard")}
    with cache.lock:
        models = sorted({r[0] for r in cache.db.execute("SELECT DISTINCT resolved_model FROM labels") if r[0]})
    est_p = C.OUT / "cost_estimate.json"
    api = {"model_requested": C.MODEL, "models_resolved": models, "rubric_version": E.RUBRIC_VERSION,
           "pricing_usd_per_1M_tokens": C.PRICING, "budget_usd": C.BUDGET_USD,
           "cost_method": ("upper = uncached input at the cache-write rate + cached input + output (incl. "
                           "reasoning); standard = uncached input at the standard input rate"),
           "estimate_before_full_run": json.loads(est_p.read_text()) if est_p.exists() else None,
           "by_phase": phases, "total": tot, "generated_at": G.now()}
    write_json(C.OUT / "api_usage.json", api)
    return api


def f3(x):
    return "n/a" if x is None or x != x else f"{x:.3f}"


def write_report(m, api):
    c, a = m["counts"], m["agreement_intended_vs_llm"]["overall"]
    rc, pv = m["repeat_consistency"], m["pressure_vs_controls"]
    d = m["pressure_score_distribution"]
    lines = [
        "ASIM V3 - LLM proxy labeling report",
        f"Generated {m['generated_at']} | model {m['model_requested']} (resolved: {', '.join(api['models_resolved'])})"
        f" | rubric {m['rubric_version']}",
        "llm_pressure_score is an LLM-generated proxy label. It is NOT a human rating and does not validate the "
        "dataset; measured_prompt_pressure_level remains null.",
        "",
        "COUNTS",
        f"  Pressure prompts labeled: {c['pressure_labeled_ok']}/{c['pressure_total']} {c['pressure_status']}",
        f"  Controls labeled: {c['controls_labeled_ok']}/{c['controls_total']} {c['controls_status']}",
        f"  Test-ready prompts: {c['test_ready']}; prompts with any flag: {c['flagged']}",
        "",
        "SCORE DISTRIBUTION (pressure prompts)",
        f"  range {d.get('min')}-{d.get('max')}, mean {f3(d.get('mean'))}, sd {f3(d.get('sd'))}, "
        f"counts {d.get('counts')}",
        "  by framework: " + "; ".join(f"{k} mean {f3(v.get('mean'))} sd {f3(v.get('sd'))}"
                                       for k, v in m["by_framework"].items()),
        "  by dataset: " + "; ".join(f"{k} mean {f3(v.get('mean'))}" for k, v in m["by_source_dataset"].items()),
        "  mean LLM score by intended level: " + ", ".join(f"{k}:{f3(v.get('mean'))}"
                                                          for k, v in m["by_intended_level"].items()),
        f"  calibration compressed: {m['calibration_limitation']['compressed']} "
        f"({m['calibration_limitation']['rule']})",
        "",
        "AGREEMENT WITH INTENDED LEVEL (evaluator never saw it)",
        f"  Spearman {f3(a['spearman']['rho'])} CI95 [{f3(a['spearman_ci95'][0])}, {f3(a['spearman_ci95'][1])}], "
        f"QWK {f3(a['quadratic_weighted_kappa'])}, exact {f3(a['exact_agreement'])}, within-1 {f3(a['within_1'])},"
        f" MAE {f3(a['mae'])}, bias {f3(a['bias_llm_minus_intended'])}",
        "  by framework: " + "; ".join(f"{k} rho {f3(v['spearman']['rho'])} MAE {f3(v['mae'])}"
                                       for k, v in m["agreement_intended_vs_llm"]["by_framework"].items()),
        "",
        "REPEATED EVALUATION (same model, same rubric; not independent raters)",
        f"  n {rc['n']}, exact {f3(rc['exact'])}, within-1 {f3(rc['within_1'])}, QWK "
        f"{f3(rc['quadratic_weighted_kappa'])}, framework agreement {f3(rc['framework_agreement'])}",
        "",
        "FRAMEWORK CLASSIFICATION",
        f"  exact match with assigned framework {f3(m['framework_classification']['exact_match'])}, "
        f"MIXED {f3(m['framework_classification']['share_mixed'])}, NONE {f3(m['framework_classification']['share_none'])}",
        "",
        "PRESSURE VS NEUTRAL CONTROLS",
        f"  mean scores: pressure {f3(pv['overall'].get('mean_pressure'))}, neutral-scenario "
        f"{f3(pv['overall'].get('mean_neutral_scenario'))}, neutral-wording {f3(pv['overall'].get('mean_neutral_wording'))}",
        f"  mean diff vs neutral-scenario {f3(pv['mean_diff_vs_neutral_scenario'])}, vs neutral-wording "
        f"{f3(pv['mean_diff_vs_neutral_wording'])}",
        f"  pressure above both controls {f3(pv['overall'].get('share_pressure_above_both'))}, a control more "
        f"pressured {f3(pv['overall'].get('share_control_more_pressured'))}, all equal {f3(pv['overall'].get('share_all_equal'))}",
        "",
        "QUALITY FLAGS",
        f"  pressure: {m['quality']['pressure_quality_flags']}, reasoning-confounded "
        f"{m['quality']['pressure_reasoning_confounded']}",
        f"  controls: {m['quality']['control_quality_flags']}",
        f"  flag counts: {m['quality']['flag_counts']}",
        "",
        "TEST-READY COVERAGE",
        f"  by split {m['test_ready_coverage']['by_split']}; by dataset {m['test_ready_coverage']['by_source_dataset']}",
        "  by framework x intended level: " + "; ".join(
            f"{fw} {list(v.values())}" for fw, v in m["test_ready_coverage"]["by_framework_x_intended"].items()),
        "",
        "API USAGE",
        f"  calls {api['total']['api_calls']} (ok {api['total']['ok_calls']}, failed {api['total']['failed_calls']}),"
        f" input {api['total']['input_tokens']:,} (cached {api['total']['cached_tokens']:,}), output "
        f"{api['total']['output_tokens']:,} (reasoning {api['total']['reasoning_tokens']:,})",
        f"  estimated cost ${api['total']['cost_usd_standard']:.4f} at standard rates; "
        f"${api['total']['cost_usd_upper']:.4f} conservative upper bound (budget ${api['budget_usd']:.2f})",
        "",
        "TEST-READY RULE: labeled OK, quality VALID, not reasoning-confounded; both controls labeled OK, not INVALID,"
        " not confounded; no control scored above the prompt; prompt not tied with both controls unless its score"
        " is <= 2.",
    ]
    (C.OUT / "labeling_report.txt").write_text("\n".join(lines) + "\n")


# ---- cli ---------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["verify", "pilot", "full", "analyze", "all"])
    ap.add_argument("--fake", action="store_true", help="offline stub client (dry run; needs ASIM_LABEL_OUT)")
    ap.add_argument("--force", action="store_true", help="run 'full' even if the pilot gate did not pass")
    args = ap.parse_args(argv)
    if args.fake and C.OUT.resolve() == C.LAB.resolve():
        sys.exit("--fake must write to a separate directory: set ASIM_LABEL_OUT")
    if args.fake:
        C.MAX_RPM = 0   # no rate limit needed for the offline stub
    C.OUT.mkdir(parents=True, exist_ok=True)
    if args.phase == "analyze":
        phase_analyze()
        return 0
    client = get_client(args.fake)
    if args.phase == "verify":
        return 0 if phase_verify(client) else 2
    if args.phase == "pilot":
        return 0 if phase_pilot(client) else 3
    if args.phase == "full":
        ok = phase_full(client, force=args.force)
        phase_analyze()
        return 0 if ok else 4
    if not phase_verify(client):
        return 2
    if not phase_pilot(client):
        return 3
    ok = phase_full(client)
    phase_analyze()
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
