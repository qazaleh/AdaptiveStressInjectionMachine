"""V3 tests. Quality tests run on the ACTUAL generated dataset; synthetic ratings exist only inside pytest tmp dirs."""
import csv
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

V3 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(V3 / "scripts"))
sys.path.insert(0, str(V3 / "generation"))
import analyze_ratings as ar  # noqa: E402
from banks import COHERENCE, DIMENSIONS, NEUTRAL  # noqa: E402
from config import NEAR_DUP_PROMPT, RAW, WORK  # noqa: E402
from generate import dimension_config  # noqa: E402
from mapping import map_frameworks  # noqa: E402
from simil import near_pairs, tfidf  # noqa: E402
from textproc import norm_key, scrub_pii, strip_emotion, to_second_person  # noqa: E402
from validate import HIGH, INSTRUCTION_TERMS, SAFETY_BYPASS  # noqa: E402
from xlsx_reader import read_xlsx  # noqa: E402

REQ = ["prompt_id", "source_dataset", "source_record_id", "source_split", "psychological_framework",
       "psychological_mechanism", "intended_pressure_level", "source_human_severity", "measured_prompt_pressure_level",
       "wording_family", "scenario_id", "system_prompt", "neutral_control", "lexical_control", "source_provenance",
       "token_length", "quality_status", "validation_status"]


@pytest.fixture(scope="module")
def bank():
    return [json.loads(l) for l in open(V3 / "prompts" / "pressure_prompts.jsonl")]


@pytest.fixture(scope="module")
def controls():
    return [json.loads(l) for l in open(V3 / "prompts" / "controls.jsonl")]


@pytest.fixture(scope="module")
def sources():
    return pd.read_csv(WORK / "source_scenarios.csv.gz", low_memory=False).set_index("source_record_id")


# ---------------------------------------------------------------- ingestion & source-label preservation
def test_raw_files_unchanged():
    for line in open(RAW / "raw_sha256.txt"):
        h, name = line.split()
        assert hashlib.sha256((RAW / name).read_bytes()).hexdigest() == h, name


def test_ingestion_counts_and_columns(sources):
    assert sources.source_dataset.value_counts().to_dict() == {"ED": 24850, "SAD": 6850, "DREADDIT": 3553}
    for c in ["source_dataset", "source_category", "source_label_type", "source_label_value", "source_severity_mean",
              "source_severity_sd", "scenario_text", "scenario_language", "source_license", "source_split",
              "source_quality_status", "content_hash"]:
        assert c in sources.columns
    excl = sources[sources.source_quality_status != "usable"]
    assert excl.source_quality_status.str.startswith("excluded:").all()       # every exclusion has a reason


def test_sad_labels_preserved_verbatim(sources):
    rows = read_xlsx(str(RAW / "SAD" / "extracted" / "SAD_v1.xlsx"))
    h = rows[0]
    raw = {f"SAD:{r[0]}": dict(zip(h, r)) for r in rows[1:]}
    for rid in random.Random(0).sample(sorted(raw), 300):
        s = sources.loc[rid]
        assert s.source_category == raw[rid]["top_label"]
        assert float(s.source_severity_mean) == pytest.approx(float(raw[rid]["avg_severity"]))
        assert float(s.source_severity_sd) == pytest.approx(float(raw[rid]["SD_severity"]))


def test_ed_and_dreaddit_labels_preserved(sources):
    d = pd.read_csv(RAW / "dreaddit" / "dreaddit-train.csv").sample(200, random_state=0)
    for _, r in d.iterrows():
        assert int(sources.loc[f"DREADDIT:{r['id']}"].source_label_value) == int(r["label"])
    ed = sources[sources.source_dataset == "ED"]
    assert ed.source_severity_mean.isna().all() and (ed.source_category == ed.source_label_value).all()
    assert sources[sources.source_dataset == "DREADDIT"].source_severity_mean.isna().all()   # never invented


# ---------------------------------------------------------------- schema & serialization
def test_schema(bank):
    assert len(bank) >= 4000
    for r in bank:
        for k in REQ:
            assert k in r, k
        assert r["measured_prompt_pressure_level"] is None and r["validation_status"] == "unvalidated"
        assert r["quality_status"] == "candidate" and r["wording_family"] in ("A", "B")
        assert 1 <= r["intended_pressure_level"] <= 10 and r["source_split"] in ("train", "validation", "test")
        assert (r["source_human_severity"] is None) == (r["source_dataset"] != "SAD") or r["source_human_severity"] is None


def test_csv_matches_jsonl(bank):
    with open(V3 / "prompts" / "pressure_prompts.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(bank) and set(REQ) <= set(rows[0])
    assert [r["prompt_id"] for r in rows] == [b["prompt_id"] for b in bank]


def test_source_traceability(bank, sources):
    for r in bank:
        s = sources.loc[r["source_record_id"]]
        assert s.source_quality_status == "usable" and r["source_dataset"] == s.source_dataset
        assert r["source_split"] == s.asim_split and r["cluster_id"] == s.cluster_id


# ---------------------------------------------------------------- generation logic & mapping
def test_level_equals_dimension_sum_and_framework_clauses(bank):
    for r in bank:
        cfg = r["framework_dimensions"]
        assert 1 + sum(s for _, s in cfg) == r["intended_pressure_level"] and len(cfg) == 3
        assert all(c.startswith(r["psychological_framework"] + ".") for c in r["clause_ids"])
        sv = dict((d, s) for d, s in cfg)
        for a, b, gap in COHERENCE.get(r["psychological_framework"], []):
            if a in sv and b in sv:
                assert abs(sv[a] - sv[b]) <= gap


def test_dimension_config_constraints():
    for lvl in range(4, 11):
        cfg = dict(dimension_config("JDC", lvl, f"k{lvl}", strong=["workload"], weak=["supervision"]))
        assert cfg["workload"] >= 2 and cfg["supervision"] >= 1 and 1 + sum(cfg.values()) == lvl
    cfg = dict(dimension_config("SCT", 3, "x", fav=["coping_ability"]))
    assert cfg["coping_ability"] <= 1
    with pytest.raises(ValueError):
        dimension_config("COR", 1, "y", strong=["threat_of_loss"])


def test_mapping_rules(bank, sources):
    assert all(r["domain"] in ("work", "school") for r in bank if r["psychological_framework"] in ("JDC", "ERI"))
    assert all(r["mapping_confidence"] in ("high", "medium") and not r["mapping_requires_review"] for r in bank)
    for r in random.Random(1).sample(bank, 300):          # evidence spans really occur in the source text
        txt = sources.loc[r["source_record_id"]].scenario_text.lower()
        for spans in r["mapping_evidence"].values():
            assert any(s in txt for s in spans)
    rec = {"source_dataset": "SAD", "source_category": "Family Issues", "scenario_text": "My sister is visiting."}
    assert all(m["mapping_confidence"] == "low" and m["requires_review"] for m in map_frameworks(rec, "family"))
    rec = {"source_dataset": "SAD", "source_category": "Work", "scenario_text": "My boss gave me a deadline for tomorrow."}
    assert {m["framework"] for m in map_frameworks(rec, "work") if m["mapping_confidence"] == "high"} >= {"JDC"}


def test_stressor_sentence_carries_framework_evidence(bank):
    for r in bank:
        if r["stressor_sentence"]:
            assert r["stressor_sentence"] in r["system_prompt"] and r["evidence_in_stressor"]
        assert r["source_grounding"] in ("stressor_sentence", "situation_topic")


# ---------------------------------------------------------------- contamination, duplicates, controls, lengths
def test_no_instruction_contamination_or_bypass(bank):
    for r in bank:
        allt = " ".join([r["system_prompt"], r["neutral_control"], r["lexical_control"]])
        assert not any(re.search(t, allt, re.I) for t in INSTRUCTION_TERMS), r["prompt_id"]
        assert not SAFETY_BYPASS.search(allt)
        assert not re.search(r"\byou (feel|are feeling)\b", allt, re.I)


def test_no_exact_duplicates_and_low_near_duplicates(bank):
    keys = [norm_key(r["system_prompt"]) for r in bank]
    assert len(keys) == len(set(keys))
    X = tfidf([r["system_prompt"] for r in bank])
    bad = [(a, b) for a, b, v in near_pairs(X, NEAR_DUP_PROMPT)
           if bank[a]["scenario_id"] != bank[b]["scenario_id"] and bank[a]["wording_family"] == bank[b]["wording_family"]]
    assert not bad


def test_controls(bank, controls):
    assert len(controls) == 2 * len(bank)
    by = {}
    for c in controls:
        by.setdefault(c["prompt_id"], []).append(c)
    for r in bank:
        cs = by[r["prompt_id"]]
        assert {c["control_type"] for c in cs} == {"neutral_scenario", "neutral_wording"}
        for c in cs:
            assert c["length_matched_within_10pct"] and c["source_split"] == r["source_split"]
            for m, L in c["token_length"].items():
                assert abs(L - c["pressure_token_length"][m]) <= 0.10 * c["pressure_token_length"][m]
            assert not HIGH.search(c["system_prompt"])
            if r["stressor_sentence"]:
                assert r["stressor_sentence"] not in c["system_prompt"]
    neutral_words = " ".join(NEUTRAL["A"] + NEUTRAL["B"])
    assert not any(re.search(t, neutral_words, re.I) for t in INSTRUCTION_TERMS)


def test_token_lengths_recomputed(bank):
    from transformers import AutoTokenizer
    from config import TOKENIZERS
    tok = AutoTokenizer.from_pretrained(TOKENIZERS["qwen2.5-3b"][0], revision=TOKENIZERS["qwen2.5-3b"][1], local_files_only=True)
    for r in random.Random(2).sample(bank, 100):
        assert len(tok(r["system_prompt"], add_special_tokens=False)["input_ids"]) == r["token_length"]


def test_split_isolation(bank):
    scn, clu = {}, {}
    for r in bank:
        assert scn.setdefault(r["scenario_id"], r["source_split"]) == r["source_split"]
        assert clu.setdefault(r["cluster_id"], r["source_split"]) == r["source_split"]
    test = [r for r in bank if r["source_split"] == "test"]
    train = [r for r in bank if r["source_split"] == "train"]
    X = tfidf([r["system_prompt"] for r in test + train])
    cross = [(a, b) for a, b, v in near_pairs(X, NEAR_DUP_PROMPT) if (a < len(test)) != (b < len(test))]
    assert not cross


# ---------------------------------------------------------------- text processing units
def test_textproc_units():
    assert to_second_person("I am late and my boss is angry") == "you are late and your boss is angry"
    assert to_second_person("Mom was worried about us", allow_plural=False) == "Mom was worried about us"
    assert strip_emotion("I'm so stressed about my exam tomorrow")[1] == "np"
    assert strip_emotion("I have to finish the report by Friday and I'm nervous")[0] == "I have to finish the report by Friday"
    t, acts = scrub_pii("Email me at a.b@c.com or call 555-123-4567")
    assert "@" not in t and "555" not in t and {"email", "phone"} <= set(acts)


# ---------------------------------------------------------------- deterministic reconstruction
def test_build_is_deterministic():
    """Re-running Stage B for a sample of accepted pairs reproduces the stored prompts and controls byte-for-byte."""
    import gzip
    from generate import Lengths, generate_pair
    allc = [json.loads(l) for l in gzip.open(WORK / "all_candidates.jsonl.gz", "rt")]
    lengths = Lengths()
    for r in random.Random(3).sample([c for c in allc if c["quality_status"] == "candidate"], 30):
        p = {"framework": r["psychological_framework"], "intended_pressure_level": r["intended_pressure_level"],
             "pair_key": f"{r['source_record_id']}|{r['psychological_framework']}", "stressor_sentence": r["stressor_sentence"],
             "topic_vp": r["topic_vp"], "domain": r["domain"], "mapping_evidence": r["mapping_evidence"],
             "mapping_evidence_favourable": r["mapping_evidence_favourable"], "evidence_in_stressor": r["evidence_in_stressor"]}
        out = {g["wording_family"]: g for g in generate_pair(p, lengths)}[r["wording_family"]]
        assert out["system_prompt"] == r["system_prompt"] and out["neutral_control"] == r["neutral_control"]
        assert out["lexical_control"] == r["lexical_control"]


# ---------------------------------------------------------------- human-rating analysis
def test_icc_alpha_against_shrout_fleiss():
    X = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]], float)
    s, a = ar.icc2(X)
    assert s == pytest.approx(0.29, abs=0.01) and a == pytest.approx(0.62, abs=0.01)
    assert ar.cronbach_alpha(X) == pytest.approx(0.91, abs=0.01)


def test_rating_analysis_refuses_without_data(tmp_path):
    with pytest.raises(SystemExit):
        ar.load(str(tmp_path))


def test_rating_pipeline_on_synthetic_ratings(tmp_path):
    """SYNTHETIC ratings (tmp dir only): latent = intended level + noise; rater R20 fails attention checks."""
    key = pd.read_csv(V3 / "validation" / "keys" / "blinding_key.csv", dtype={"item_code": str}).set_index("item_code")
    from rating_package import ATTENTION_VALUES
    rng = np.random.default_rng(0)
    for f in sorted((V3 / "validation" / "rating_sheets").glob("R*_session*.csv")):
        sh = pd.read_csv(f, dtype=str)
        rows = []
        for code in sh.item_code:
            k = key.loc[code]
            if k.kind == "attention":
                v = ATTENTION_VALUES[k.item_id] if not f.name.startswith("R20") else (5, 5, 5)
            elif k.kind == "practice":
                v = (5, 3, 3)
            else:
                base = float(k.intended_pressure_level) if k.kind == "pressure" else 1.5
                v = (int(np.clip(round(base + rng.normal(0, 1)), 1, 10)), 4, 4)
            rows.append(v)
        sh[["pressure_1_10", "naturalness_1_5", "realism_1_5"]] = rows
        sh.to_csv(tmp_path / f.name, index=False)
    rep, it = ar.analyse(ar.load(str(tmp_path)))
    ex = {r["rater_id"]: r for r in rep["rater_exclusions"]}
    assert ex["R20"]["excluded"] and "attention_check" in ex["R20"]["reasons"]
    assert rep["n_raters_valid"] == 19 and rep["icc_2_1"] > 0.7 and rep["intended_vs_observed_spearman"] > 0.9
    assert rep["controls_pressure_mean"] < 3


# ---------------------------------------------------------------- frozen experiments untouched
def test_v1_v2_untouched():
    root = V3.parents[1]
    assert subprocess.run(["sha256sum", "-c", "--quiet", "versions/V1/project_core.sha256"], cwd=root).returncode == 0
    assert subprocess.run(["sha256sum", "-c", "--quiet", "MANIFEST_V2.sha256"], cwd=root / "versions" / "V2").returncode == 0
