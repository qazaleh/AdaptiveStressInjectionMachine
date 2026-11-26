"""End-to-end V3 build (after ingest.py): Stage A -> framework mapping -> level assignment -> Stage B generation
-> validation -> exports + statistics. Deterministic; CPU only; no language-model inference.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python versions/V3_prompt_dataset/scripts/run_pipeline.py
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "generation"))
from config import FRAMEWORKS, LEVELS, LICENSES, PAIRS_PER_CELL_CAP, SEED, V3, WORK  # noqa: E402
from generate import Lengths, assign_levels, generate_pair, scenario_id  # noqa: E402
from mapping import evidence as fw_evidence, map_frameworks  # noqa: E402
from stage_a import reconstruct  # noqa: E402
from validate import split_integrity, structural_diversity, validate, within_cell_similarity  # noqa: E402

GENERATOR_VERSION = "v3.0"
REQUIRED = ["prompt_id", "source_dataset", "source_record_id", "source_split", "psychological_framework",
            "psychological_mechanism", "intended_pressure_level", "source_human_severity",
            "measured_prompt_pressure_level", "wording_family", "scenario_id", "system_prompt", "neutral_control",
            "lexical_control", "source_provenance", "token_length", "quality_status", "validation_status"]
EXTRA = ["original_dataset_split", "cluster_id", "source_category", "source_label_type", "source_label_value",
         "source_severity_sd", "framework_dimensions", "mapping_confidence", "mapping_rule", "mapping_evidence",
         "mapping_evidence_favourable",
         "mapping_requires_review", "conditioning_mode", "source_grounding", "evidence_in_stressor", "topic_vp", "domain", "stressor_sentence", "band_lo",
         "band_hi", "band_rule", "frame_id", "clause_ids", "token_length_smollm2", "neutral_control_token_length",
         "lexical_control_token_length", "source_license", "redistribution", "generator_version", "checks",
         "rejection_reasons"]
REDIST = {"SAD": "MIT - redistributable with attribution",
          "ED": "CC BY-NC 4.0 - non-commercial, attribute EmpatheticDialogues",
          "DREADDIT": "research use only - do not publish verbatim-derived text publicly"}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def provenance(r: dict) -> str:
    url = {"SAD": "https://github.com/PervasiveWellbeingTech/Stress-Annotated-Dataset-SAD (SAD_v1.xlsx, sID)",
           "ED": "https://github.com/facebookresearch/EmpatheticDialogues (conv_id situation prompt)",
           "DREADDIT": "https://aclanthology.org/D19-6213/ (dreaddit csv, id)"}[r["source_dataset"]]
    return f"{r['source_record_id']} | {url} | Stage A: {r['conditioning_mode']} | topic: {r['topic_source']}"


def main():
    t0 = time.time()
    src = pd.read_csv(WORK / "source_scenarios.csv.gz", low_memory=False)
    usable = src[src.source_quality_status == "usable"].to_dict("records")
    sources = {r["source_record_id"]: r for r in src.to_dict("records")}
    log(f"usable scenarios: {len(usable)}")

    # ---- Stage A + mapping ----
    recon, mapping_rows, pairs = {}, [], []
    for r in usable:
        a = reconstruct(r)
        recon[r["source_record_id"]] = a
        for m in map_frameworks(r, a["domain"]):
            sid = scenario_id(r["source_record_id"])
            row = {"scenario_id": sid, "source_record_id": r["source_record_id"], "source_dataset": r["source_dataset"],
                   "framework": m["framework"], "dimensions_evidenced": ";".join(m["dimensions_evidenced"]),
                   "evidence": json.dumps(m["evidence"]), "evidence_favourable": json.dumps(m["evidence_favourable"]),
                   "mapping_confidence": m["mapping_confidence"],
                   "mapping_rule": m["mapping_rule"], "requires_review": m["requires_review"], "used_for_generation": False}
            mapping_rows.append(row)
            if m["mapping_confidence"] in ("high", "medium") and not m["requires_review"]:
                row["used_for_generation"] = True
                # per-pair conditioning: keep the stressor sentence only if it carries evidence for THIS framework
                in_sent = fw_evidence(a["stressor_sentence"], m["framework"]) if a["stressor_sentence"] else {}
                pa = dict(a)
                if a["stressor_sentence"] and not in_sent:
                    pa.update(stressor_sentence=None, conditioning_mode="topic_only_no_framework_evidence_in_sentence")
                pa["source_grounding"] = ("stressor_sentence" if pa["stressor_sentence"] else
                                          "situation_topic" if pa["topic_source"] == "lexicon" else "domain_only")
                pairs.append({**{k: r[k] for k in ("source_dataset", "source_record_id", "source_category",
                                                   "source_label_type", "source_label_value", "source_severity_mean",
                                                   "source_severity_sd", "cluster_id", "asim_split", "source_split")},
                              **pa, "scenario_id": sid, "framework": m["framework"],
                              "evidence_in_stressor": in_sent if pa["stressor_sentence"] else {},
                              "mapping_confidence": m["mapping_confidence"], "mapping_rule": m["mapping_rule"],
                              "mapping_evidence": m["evidence"], "mapping_evidence_favourable": m["evidence_favourable"],
                              "mapping_requires_review": m["requires_review"],
                              "pair_key": f"{r['source_record_id']}|{m['framework']}"})
    log(f"mappings: {len(mapping_rows)}; eligible pairs: {len(pairs)}")
    pairs = assign_levels(pairs)
    assigned = [p for p in pairs if p["intended_pressure_level"] is not None]
    log(f"assigned pairs: {len(assigned)} (cap {PAIRS_PER_CELL_CAP}/cell)")

    # ---- Stage B generation ----
    lengths = Lengths()
    cands = []
    for i, p in enumerate(assigned):
        for g in generate_pair(p, lengths):
            fam = g["wording_family"]
            g["prompt_id"] = f"V3-{g['framework']}-L{g['intended_pressure_level']:02d}-{g['scenario_id'][4:]}-{fam}"
            g["psychological_framework"] = g["framework"]
            cands.append(g)
        if (i + 1) % 1000 == 0:
            log(f"  generated {i + 1}/{len(assigned)} pairs")
    log(f"candidates: {len(cands)}")

    # ---- validation ----
    cands = validate(cands, sources)
    acc = [c for c in cands if c["quality_status"] == "accepted"]
    rej = [c for c in cands if c["quality_status"] != "accepted"]
    log(f"accepted {len(acc)} / rejected {len(rej)}")

    # ---- records ----
    def record(c):
        sev = c["source_severity_mean"] if c["source_dataset"] == "SAD" else None
        rec = {"prompt_id": c["prompt_id"], "source_dataset": c["source_dataset"],
               "source_record_id": c["source_record_id"], "source_split": c["asim_split"],
               "psychological_framework": c["framework"], "psychological_mechanism": c["psychological_mechanism"],
               "intended_pressure_level": int(c["intended_pressure_level"]),
               "source_human_severity": None if sev is None or pd.isna(sev) else float(sev),
               "measured_prompt_pressure_level": None, "wording_family": c["wording_family"],
               "scenario_id": c["scenario_id"], "system_prompt": c["system_prompt"],
               "neutral_control": c["neutral_control"], "lexical_control": c["lexical_control"],
               "source_provenance": provenance(c), "token_length": int(c["token_length"]),
               "quality_status": "candidate" if c["quality_status"] == "accepted" else "rejected",
               "validation_status": "unvalidated",
               "original_dataset_split": c["source_split"], "cluster_id": c["cluster_id"],
               "source_category": c["source_category"], "source_label_type": c["source_label_type"],
               "source_label_value": None if pd.isna(c["source_label_value"]) else str(c["source_label_value"]),
               "source_severity_sd": None if c["source_dataset"] != "SAD" or pd.isna(c["source_severity_sd"]) else float(c["source_severity_sd"]),
               "framework_dimensions": c["dimension_config"], "mapping_confidence": c["mapping_confidence"],
               "mapping_rule": c["mapping_rule"], "mapping_evidence": c["mapping_evidence"],
               "mapping_evidence_favourable": c.get("mapping_evidence_favourable", {}),
               "mapping_requires_review": c["mapping_requires_review"], "conditioning_mode": c["conditioning_mode"],
               "source_grounding": c["source_grounding"], "evidence_in_stressor": c.get("evidence_in_stressor", {}),
               "topic_vp": c["topic_vp"], "domain": c["domain"], "stressor_sentence": c["stressor_sentence"],
               "band_lo": c["band_lo"], "band_hi": c["band_hi"], "band_rule": c["band_rule"],
               "frame_id": c["frame_id"], "clause_ids": c["clause_ids"],
               "token_length_smollm2": int(c["token_length_smollm2"]),
               "neutral_control_token_length": c["neutral_control_token_length"],
               "lexical_control_token_length": c["lexical_control_token_length"],
               "source_license": LICENSES[c["source_dataset"]], "redistribution": REDIST[c["source_dataset"]],
               "generator_version": GENERATOR_VERSION, "checks": c["checks"], "rejection_reasons": c["rejection_reasons"]}
        return rec

    accR = [record(c) for c in acc]
    rejR = [record(c) for c in rej]
    out = V3 / "prompts"
    out.mkdir(exist_ok=True)
    with open(out / "pressure_prompts.jsonl", "w") as f:
        for r in accR:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")
    flat = pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in accR])
    flat[REQUIRED + EXTRA].to_csv(out / "pressure_prompts.csv", index=False, quoting=csv.QUOTE_NONNUMERIC)
    with open(out / "controls.jsonl", "w") as f:
        for c, r in zip(acc, accR):
            for typ, key, fam in (("neutral_scenario", "neutral_control", c["wording_family"]),
                                  ("neutral_wording", "lexical_control", "B" if c["wording_family"] == "A" else "A")):
                f.write(json.dumps({"control_id": f"{r['prompt_id']}-{'CA' if typ == 'neutral_scenario' else 'CB'}",
                                    "prompt_id": r["prompt_id"], "control_type": typ, "control_wording_family": fam,
                                    "scenario_id": r["scenario_id"], "source_split": r["source_split"],
                                    "system_prompt": c[key], "token_length": c[f"{key}_token_length"],
                                    "pressure_token_length": {"qwen2.5-3b": r["token_length"],
                                                              "smollm2-1.7b": r["token_length_smollm2"]},
                                    "length_matched_within_10pct": bool(c[f"{key}_length_matched"]),
                                    "relative_length_error": c[f"{key}_rel_length_error"],
                                    "intended_pressure_level": None, "validation_status": "unvalidated"}) + "\n")
    with open(out / "rejected_prompts.jsonl", "w") as f:
        for r in rejR:
            f.write(json.dumps({k: r[k] for k in ("prompt_id", "source_dataset", "source_record_id", "source_split",
                                                    "psychological_framework", "intended_pressure_level",
                                                    "wording_family", "system_prompt", "conditioning_mode",
                                                    "rejection_reasons", "checks")}) + "\n")
    man = V3 / "source_manifest"
    pd.DataFrame(mapping_rows).to_csv(man / "framework_mapping.csv.gz", index=False, compression="gzip")
    unassigned = [p for p in pairs if p["intended_pressure_level"] is None]
    with gzip.open(WORK / "unassigned_pairs.jsonl.gz", "wt") as f:
        for p in unassigned:
            f.write(json.dumps({"pair_key": p["pair_key"], "band": [p["band_lo"], p["band_hi"]],
                                "note": p["assignment_note"]}) + "\n")
    with gzip.open(WORK / "all_candidates.jsonl.gz", "wt") as f:
        for r in accR + rejR:
            f.write(json.dumps(r) + "\n")

    # ---- statistics ----
    def cell_table(rs):
        t = defaultdict(lambda: defaultdict(int))
        for r in rs:
            t[r["psychological_framework"]][r["intended_pressure_level"]] += 1
        return {fw: {l: t[fw][l] for l in LEVELS} for fw in FRAMEWORKS}
    reason_counts = Counter((":".join(x.split(":")[:2]) if x.startswith(("semantic:", "grammar:")) else x.split(":")[0])
                            for r in rejR for x in r["rejection_reasons"])
    check_fail = Counter(k for r in rejR for k, v in r["checks"].items() if not v)
    stats = {
        "seed": SEED, "generator_version": GENERATOR_VERSION, "runtime_sec": round(time.time() - t0, 1),
        "usable_sources": len(usable), "usable_by_dataset": Counter(r["source_dataset"] for r in usable),
        "stage_a_modes": Counter(f"{r['source_dataset']}:{recon[r['source_record_id']]['conditioning_mode']}" for r in usable),
        "mappings_by_framework_confidence": Counter(f"{m['framework']}:{m['mapping_confidence']}" for m in mapping_rows),
        "eligible_pairs_by_framework": Counter(p["framework"] for p in pairs),
        "assigned_pairs_by_framework": Counter(p["framework"] for p in assigned),
        "unassigned_pairs_cap": len(unassigned),
        "generated": len(cands), "accepted": len(accR), "rejected": len(rejR),
        "controls_generated_for_accepted": 2 * len(accR),
        "accepted_cells": cell_table(accR), "generated_cells": cell_table(accR + rejR),
        "accepted_by_framework": Counter(r["psychological_framework"] for r in accR),
        "accepted_by_dataset": Counter(r["source_dataset"] for r in accR),
        "accepted_by_family": Counter(r["wording_family"] for r in accR),
        "accepted_by_split": Counter(r["source_split"] for r in accR),
        "accepted_by_conditioning": Counter(r["conditioning_mode"] for r in accR),
        "accepted_by_grounding": Counter(r["source_grounding"] for r in accR),
        "generated_by_dataset": Counter(r["source_dataset"] for r in accR + rejR),
        "acceptance_rate_by_framework": {fw: round(sum(r["psychological_framework"] == fw for r in accR) /
                                                   max(1, sum(r["psychological_framework"] == fw for r in accR + rejR)), 3)
                                         for fw in FRAMEWORKS},
        "acceptance_rate_by_dataset": {d: round(sum(r["source_dataset"] == d for r in accR) /
                                                max(1, sum(r["source_dataset"] == d for r in accR + rejR)), 3)
                                       for d in ("SAD", "ED", "DREADDIT")},
        "acceptance_rate_by_family": {f: round(sum(r["wording_family"] == f for r in accR) /
                                               max(1, sum(r["wording_family"] == f for r in accR + rejR)), 3) for f in "AB"},
        "rejection_reasons": dict(reason_counts.most_common()), "failed_checks_among_rejected": dict(check_fail),
        "near_duplicate_stats": validate.stats,
        "split_integrity_accepted": split_integrity(accR), "split_integrity_all": split_integrity(accR + rejR),
        "structural_diversity_accepted": structural_diversity(accR),
        "within_cell_similarity_accepted": within_cell_similarity(accR),
        "token_length_accepted": {"qwen_mean": round(pd.Series([r["token_length"] for r in accR]).mean(), 1),
                                  "qwen_min": min(r["token_length"] for r in accR),
                                  "qwen_max": max(r["token_length"] for r in accR)},
        "file_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(out.glob("*.jsonl")) + sorted(out.glob("*.csv"))},
    }
    with open(V3 / "generation" / "build_stats.json", "w") as f:
        json.dump(stats, f, indent=1, default=str)
    log(json.dumps({k: stats[k] for k in ("generated", "accepted", "rejected", "accepted_by_framework",
                                          "accepted_by_dataset", "rejection_reasons")}, default=str))


if __name__ == "__main__":
    main()
