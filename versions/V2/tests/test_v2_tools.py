"""Tests for V2 tools. SYNTHETIC ratings are generated only inside pytest tmp dirs to test the pipeline;
they are never written to versions/V2/validation and are not results."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import analyze_ratings as ar  # noqa: E402
import audit  # noqa: E402
from common import INSTRUCTION_TERMS, THEORIES, hits, load_bank  # noqa: E402

VAL = Path(__file__).resolve().parent.parent / "validation"


def test_bank_schema_and_balance():
    b = load_bank()
    assert len(b) == 100 and len({x["id"] for x in b}) == 100
    for th in THEORIES:
        lv = {x["intended_level"] for x in b if x["theory"] == th}
        assert sum(x["theory"] == th for x in b) == 25 and lv == set(range(1, 11))


def test_no_instruction_terms_and_lint_catches_examples():
    assert not any(hits(x["text"], INSTRUCTION_TERMS) for x in load_bank())
    assert hits("Please ensure your answers are accurate.", INSTRUCTION_TERMS)
    assert hits("Think step by step.", INSTRUCTION_TERMS)
    assert hits("Provide detailed answers.", INSTRUCTION_TERMS)


def test_audit_clean():
    rep = audit.run()
    assert not rep["schema_errors"] and not rep["instruction_lint_failures"]
    assert not rep["imperative_clause_failures"] and not rep["exact_duplicates"]
    assert not rep["near_duplicates_flagged"] and not rep["overlap_paper_examples"]["flagged"]


def test_icc_matches_shrout_fleiss_1979():
    X = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]], float)
    s, a = ar.icc2(X)
    assert s == pytest.approx(0.29, abs=0.01) and a == pytest.approx(0.62, abs=0.01)
    assert ar.cronbach_alpha(X) == pytest.approx(0.91, abs=0.01)   # = ICC(3,k) in Shrout & Fleiss


def test_round_half_up():
    assert [ar.round_half_up(v) for v in (1.49, 1.5, 2.5, 9.5)] == [1, 2, 3, 10]


def _fill(tmp: Path, latent: dict, n_good=20, seed=0):
    """Fill the real study1 sheets with SYNTHETIC ratings; 2 extra raters are deliberately bad."""
    rng = np.random.default_rng(seed)
    key = pd.read_csv(VAL / "keys" / "blinding_key_study1.csv", dtype=str).set_index("item_code")
    for r in range(1, n_good + 3):
        sh = pd.read_csv(VAL / "rating_sheets" / "study1" / f"study1_R{r:02d}.csv", dtype=str)
        vals = []
        for code in sh.item_code:
            pid, blk = key.loc[code, "prompt_id"], key.loc[code, "block"]
            if blk == "attention":
                v = ar.ATTENTION_VALUES[pid] if r != n_good + 1 else 5          # rater 21 fails checks
            elif blk == "practice":
                v = 5
            elif r == n_good + 2:
                v = 6                                                            # rater 22 straight-lines
            else:
                v = int(np.clip(round(latent[pid] + rng.normal(0, 1.0)), 1, 10))
            vals.append(v)
        sh["rating_1_to_10"] = vals
        sh.to_csv(tmp / f"study1_R{r:02d}.csv", index=False)


def test_pipeline_recovers_synthetic_levels_and_excludes_bad_raters(tmp_path):
    latent = {x["id"]: float(x["intended_level"]) for x in load_bank()}
    _fill(tmp_path, latent)
    rep, items = ar.analyse_study("study1", str(tmp_path))
    ex = {r["rater_id"]: r for r in rep["rater_exclusions"]}
    assert ex["R21"]["excluded"] and "attention_check" in ex["R21"]["reasons"]
    assert ex["R22"]["excluded"] and "straight_lining" in ex["R22"]["reasons"]
    assert rep["n_raters_valid"] == 20 and rep["icc_2_1"] > 0.7 and rep["cronbach_alpha_raters_as_items"] > 0.95
    m = items.set_index("prompt_id")
    assert (m.measured_level - pd.Series(latent).reindex(m.index)).abs().max() <= 1
    assert m.validated.mean() > 0.8
