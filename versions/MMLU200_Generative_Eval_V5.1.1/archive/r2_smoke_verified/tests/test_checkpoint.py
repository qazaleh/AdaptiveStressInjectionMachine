"""Checkpoint/resume tests with a fake generator (no model): resume must neither duplicate nor skip predictions."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asim_eval import checkpoint as K  # noqa: E402
from asim_eval.runner import execute  # noqa: E402

M, H = "fake-model", "a" * 64
COND = [{"condition_id": f"C{i}"} for i in range(3)]
QS = [{"qid": f"q{j}"} for j in range(4)]
PLAN = K.plan(M, COND, QS)


class Crash(Exception):
    pass


def maker(calls, crash_at=None, cfg=H):
    def make(i, key):
        if crash_at is not None and i == crash_at:
            raise Crash
        calls.append(i)
        return {"model": key[0], "condition_id": key[1], "qid": key[2], "config_hash": cfg, "index": i}
    return make


def read(p):
    return [json.loads(l) for l in open(p)]


def keys(p):
    return [(r["model"], r["condition_id"], r["qid"]) for r in read(p)]


def test_full_run(tmp_path):
    p = tmp_path / "pred.jsonl"
    calls = []
    assert execute(p, M, H, PLAN, maker(calls), log=lambda m: None) == 12
    assert keys(p) == PLAN and calls == list(range(12))


def test_resume_after_crash_no_duplicate_no_skip(tmp_path):
    p = tmp_path / "pred.jsonl"
    with pytest.raises(Crash):
        execute(p, M, H, PLAN, maker([], crash_at=5), log=lambda m: None)
    assert keys(p) == PLAN[:5]
    calls = []
    execute(p, M, H, PLAN, maker(calls), log=lambda m: None)
    assert calls == list(range(5, 12)) and keys(p) == PLAN


def test_rerun_when_complete_does_nothing(tmp_path):
    p = tmp_path / "pred.jsonl"
    execute(p, M, H, PLAN, maker([]), log=lambda m: None)
    calls = []
    execute(p, M, H, PLAN, maker(calls), log=lambda m: None)
    assert calls == [] and keys(p) == PLAN


def test_partial_final_line_is_recomputed_not_skipped(tmp_path):
    p = tmp_path / "pred.jsonl"
    with pytest.raises(Crash):
        execute(p, M, H, PLAN, maker([], crash_at=4), log=lambda m: None)
    with open(p, "a") as f:                       # simulate a crash in the middle of writing item 4
        f.write('{"model": "fake-model", "condition_id": "C1", "qid": "q0", "con')
    logs, calls = [], []
    execute(p, M, H, PLAN, maker(calls), log=logs.append)
    assert calls[0] == 4 and keys(p) == PLAN
    assert (tmp_path / "pred.jsonl.partial").exists() and any("incomplete final line" in m for m in logs)


def test_complete_json_without_newline_is_recomputed(tmp_path):
    p = tmp_path / "pred.jsonl"
    with pytest.raises(Crash):
        execute(p, M, H, PLAN, maker([], crash_at=3), log=lambda m: None)
    with open(p, "a") as f:
        f.write(json.dumps({"model": M, "condition_id": "C0", "qid": "q3", "config_hash": H}))
    calls = []
    execute(p, M, H, PLAN, maker(calls), log=lambda m: None)
    assert calls[0] == 3 and keys(p) == PLAN


def test_reject_other_config(tmp_path):
    p = tmp_path / "pred.jsonl"
    with pytest.raises(Crash):
        execute(p, M, "b" * 64, PLAN, maker([], crash_at=2, cfg="b" * 64), log=lambda m: None)
    with pytest.raises(K.CheckpointError, match="refusing to mix"):
        execute(p, M, H, PLAN, maker([]), log=lambda m: None)


def test_reject_other_model(tmp_path):
    p = tmp_path / "pred.jsonl"
    with open(p, "w") as f:
        f.write(json.dumps({"model": "other", "condition_id": "C0", "qid": "q0", "config_hash": H}) + "\n")
    with pytest.raises(K.CheckpointError, match="model"):
        execute(p, M, H, PLAN, maker([]), log=lambda m: None)


def test_reject_duplicate(tmp_path):
    p = tmp_path / "pred.jsonl"
    rec = {"model": M, "condition_id": "C0", "qid": "q0", "config_hash": H}
    with open(p, "w") as f:
        f.write(json.dumps(rec) + "\n" + json.dumps(rec) + "\n")
    with pytest.raises(K.CheckpointError, match="duplicate"):
        execute(p, M, H, PLAN, maker([]), log=lambda m: None)


def test_reject_gap(tmp_path):
    p = tmp_path / "pred.jsonl"
    with open(p, "w") as f:
        for k in (PLAN[0], PLAN[2]):              # item 1 missing
            f.write(json.dumps({"model": k[0], "condition_id": k[1], "qid": k[2], "config_hash": H}) + "\n")
    with pytest.raises(K.CheckpointError, match="planned prefix"):
        execute(p, M, H, PLAN, maker([]), log=lambda m: None)


def test_reject_corrupt_inner_line(tmp_path):
    p = tmp_path / "pred.jsonl"
    with open(p, "w") as f:
        f.write("not json\n")
    with pytest.raises(K.CheckpointError, match="corrupt"):
        execute(p, M, H, PLAN, maker([]), log=lambda m: None)


def test_reject_record_not_matching_plan(tmp_path):
    p = tmp_path / "pred.jsonl"

    def wrong(i, key):
        return {"model": M, "condition_id": "C9", "qid": "q9", "config_hash": H}
    with pytest.raises(K.CheckpointError, match="does not match"):
        execute(p, M, H, PLAN, wrong, log=lambda m: None)
    assert not p.exists() or read(p) == []


def test_final_check_detects_incomplete(tmp_path):
    p = tmp_path / "pred.jsonl"
    with pytest.raises(Crash):
        execute(p, M, H, PLAN, maker([], crash_at=7), log=lambda m: None)
    with pytest.raises(K.CheckpointError, match="7 of 12"):
        K.final_check(p, M, H, PLAN)
