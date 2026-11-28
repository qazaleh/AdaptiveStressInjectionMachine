"""Incremental prediction storage with strict resume.

One JSONL file per model. Each line is one completed prediction carrying (model, condition_id, qid, config_hash).
On resume the file is validated before anything runs:
  - every record must carry the current config hash and model (else: refuse);
  - no key may appear twice (else: refuse);
  - completed keys must be exactly the first N keys of the planned order (else: refuse; a gap would be a silent skip);
  - an incomplete final line (crash during a write; no trailing newline) is moved to a .partial
    file and logged; its prediction is then recomputed, so nothing is skipped.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


class CheckpointError(RuntimeError):
    pass


def plan(model: str, conditions: list[dict], questions: list[dict]) -> list[tuple[str, str, str]]:
    return [(model, c["condition_id"], q["qid"]) for c in conditions for q in questions]


def load(path: Path, model: str, cfg_hash: str, planned: list[tuple[str, str, str]], log=print) -> int:
    """Validate the checkpoint and return the number of completed planned items (always a prefix)."""
    path = Path(path)
    if not path.exists():
        return 0
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        cut = raw.rfind(b"\n") + 1
        tail = raw[cut:]  # never confirmed by a newline -> treated as not written, recomputed
        part = path.with_suffix(path.suffix + ".partial")
        with open(part, "ab") as f:
            f.write(tail + b"\n")
        with open(path, "r+b") as f:
            f.truncate(cut)
        log(f"incomplete final line ({len(tail)} bytes) moved to {part.name}; that prediction will be recomputed")
    keys = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                raise CheckpointError(f"{path}:{n}: corrupt line inside the file") from e
            if r.get("config_hash") != cfg_hash:
                raise CheckpointError(f"{path}:{n}: produced with config {r.get('config_hash', '?')[:12]}, "
                                      f"current is {cfg_hash[:12]}; refusing to mix configurations")
            if r.get("model") != model:
                raise CheckpointError(f"{path}:{n}: model {r.get('model')} != {model}")
            keys.append((r["model"], r["condition_id"], r["qid"]))
    if len(keys) != len(set(keys)):
        dup = [k for k in set(keys) if keys.count(k) > 1][:3]
        raise CheckpointError(f"{path}: duplicate predictions {dup}")
    if len(keys) > len(planned) or keys != planned[:len(keys)]:
        bad = next((i for i, (a, b) in enumerate(zip(keys, planned)) if a != b), min(len(keys), len(planned)))
        raise CheckpointError(f"{path}: completed predictions are not the planned prefix (first mismatch at {bad})")
    return len(keys)


def append(path: Path, record: dict) -> None:
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with open(path, "a") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def final_check(path: Path, model: str, cfg_hash: str, planned) -> None:
    n = load(path, model, cfg_hash, planned)
    if n != len(planned):
        raise CheckpointError(f"{path}: {n} of {len(planned)} predictions present")
