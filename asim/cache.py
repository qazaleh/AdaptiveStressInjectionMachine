"""Persistent SQLite cache of model calls (one file per model).

Key = sha256(model id, revision, dtype, call kind, generation params, rendered prompt).
Every result stores the rendered prompt (zlib-compressed) so that prompts and responses are
auditable after the fact. Because all experiments read through this cache, identical calls
shared between experiments are executed exactly once, and interrupted runs resume for free.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import zlib
from pathlib import Path


def make_key(model_sig: dict, kind: str, params: dict, prompt: str) -> str:
    blob = json.dumps({"m": model_sig, "k": kind, "p": params, "x": prompt}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


class ResultCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS results (key TEXT PRIMARY KEY, kind TEXT, prompt BLOB, "
            "payload TEXT, created REAL)")
        self.conn.commit()
        self.hits = 0
        self.misses = 0

    def get_many(self, keys: list[str]) -> dict:
        out = {}
        uniq = list(dict.fromkeys(keys))
        for i in range(0, len(uniq), 900):
            chunk = uniq[i:i + 900]
            q = f"SELECT key, payload FROM results WHERE key IN ({','.join('?' * len(chunk))})"
            for k, p in self.conn.execute(q, chunk):
                out[k] = json.loads(p)
        self.hits += sum(1 for k in keys if k in out)
        self.misses += sum(1 for k in keys if k not in out)
        return out

    def put_many(self, rows: list[tuple[str, str, str, dict]]):
        """rows: (key, kind, prompt, payload)."""
        now = time.time()
        with self._lock:
            self.conn.executemany(
                "INSERT OR REPLACE INTO results VALUES (?,?,?,?,?)",
                [(k, kind, zlib.compress(prompt.encode()), json.dumps(payload), now)
                 for k, kind, prompt, payload in rows])
            self.conn.commit()

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM results").fetchone()[0]

    def prompt_for(self, key: str) -> str | None:
        row = self.conn.execute("SELECT prompt FROM results WHERE key=?", (key,)).fetchone()
        return zlib.decompress(row[0]).decode() if row else None

    def close(self):
        self.conn.close()
