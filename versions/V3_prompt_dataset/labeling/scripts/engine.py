"""API execution: credential loading, SQLite label cache, budget guard, rate limit, retries with backoff.

Guarantees:
- a completed evaluation (same model, rubric version, replicate number and text hash) is never paid for twice;
- every API attempt is logged with its token usage and estimated cost, including failed attempts;
- a failed call never produces a score (status != "ok", label NULL);
- no call starts if its worst-case cost could push total spend past the budget;
- the API key is never printed or logged (all log text is scrubbed).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import openai

import evaluator as E
import lconfig as C

SECRET_RE = re.compile(r"sk-[A-Za-z0-9_\-*]{6,}")


def scrub(s) -> str:
    s = str(s)
    key = os.environ.get("OPENAI_API_KEY")
    if key and len(key) >= 8:
        s = s.replace(key, "[REDACTED]")
    return SECRET_RE.sub("[REDACTED]", s)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_log_lock = threading.Lock()


def log(msg: str, echo: bool = True) -> None:
    line = f"[{now()}] {scrub(msg)}"
    with _log_lock:
        C.log_file().parent.mkdir(parents=True, exist_ok=True)
        with open(C.log_file(), "a") as f:
            f.write(line + "\n")
    if echo:
        print(line, flush=True)


def load_key(env_file=None) -> bool:
    """Load OPENAI_API_KEY from the environment or the git-ignored .env (must be chmod 600). Never prints it."""
    if os.environ.get("OPENAI_API_KEY"):
        return True
    env_file = env_file or C.ENV_FILE
    if not env_file.exists():
        return False
    mode = env_file.stat().st_mode & 0o777
    if mode & 0o077:
        raise PermissionError(f"{env_file} must have permissions 600 (found {oct(mode)})")
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line.startswith("OPENAI_API_KEY="):
            val = line.split("=", 1)[1].strip().strip('"').strip("'")
            if val:
                os.environ["OPENAI_API_KEY"] = val
                return True
    return False


def make_client():
    return openai.OpenAI(max_retries=0, timeout=60.0)   # retries are handled here, with logging


def text_hash(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def cache_key(model: str, rubric: str, replicate: int, th: str) -> str:
    return hashlib.sha256(f"{model}|{rubric}|{replicate}|{th}".encode()).hexdigest()


# ---- cost --------------------------------------------------------------------------------------
def cost_usd(usage: dict, mode: str = "upper") -> float:
    """mode='upper': uncached input at the cache-write rate (conservative); 'standard': at the input rate."""
    p = C.PRICING
    inp = usage.get("input_tokens", 0) or 0
    cached = usage.get("cached_tokens", 0) or 0
    out = usage.get("output_tokens", 0) or 0
    unc_rate = p["cache_write"] if mode == "upper" else p["input"]
    return ((inp - cached) * unc_rate + cached * p["cached_input"] + out * p["output"]) / 1e6


def worst_case_cost(text: str, max_out: int) -> float:
    est_in = (len(E.INSTRUCTIONS) + len(text)) / 2.5 + 50      # generous chars->tokens upper estimate
    return (est_in * C.PRICING["cache_write"] + max_out * C.PRICING["output"]) / 1e6


class Budget:
    def __init__(self, limit: float, spent: float):
        self.limit, self.spent, self.reserved = limit, spent, 0.0
        self.lock = threading.Lock()
        self.exhausted = False

    def reserve(self, amount: float) -> bool:
        with self.lock:
            if self.spent + self.reserved + amount > self.limit:
                self.exhausted = True
                return False
            self.reserved += amount
            return True

    def settle(self, reserved: float, actual: float) -> None:
        with self.lock:
            self.reserved -= reserved
            self.spent += actual


class RateLimiter:
    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm if rpm else 0.0
        self.next = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        if not self.interval:
            return
        with self.lock:
            t = time.monotonic()
            slot = max(self.next, t)
            self.next = slot + self.interval
        if slot > t:
            time.sleep(slot - t)


# ---- cache -------------------------------------------------------------------------------------
class Cache:
    def __init__(self, path=None):
        path = path or C.cache_db()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.executescript("""
            CREATE TABLE IF NOT EXISTS labels(
              cache_key TEXT PRIMARY KEY, text_hash TEXT, model TEXT, rubric_version TEXT, replicate INTEGER,
              status TEXT, label TEXT, warnings TEXT, resolved_model TEXT, response_id TEXT, usage TEXT,
              cost_usd REAL, error TEXT, ts TEXT, attempts INTEGER, phase TEXT);
            CREATE TABLE IF NOT EXISTS calls(
              id INTEGER PRIMARY KEY AUTOINCREMENT, cache_key TEXT, phase TEXT, ts TEXT, outcome TEXT,
              usage TEXT, cost_usd REAL, cost_std_usd REAL, error TEXT);
            CREATE TABLE IF NOT EXISTS item_map(
              item_id TEXT, item_kind TEXT, replicate INTEGER, cache_key TEXT, text_hash TEXT,
              PRIMARY KEY(item_id, replicate));
            """)
            self.db.commit()

    def map_items(self, items) -> None:
        with self.lock:
            self.db.executemany(
                "INSERT OR REPLACE INTO item_map VALUES (?,?,?,?,?)",
                [(i["item_id"], i["item_kind"], i["replicate"], i["cache_key"], i["text_hash"]) for i in items])
            self.db.commit()

    def ok_keys(self) -> set:
        with self.lock:
            return {r[0] for r in self.db.execute("SELECT cache_key FROM labels WHERE status='ok'")}

    def put_label(self, ck, th, replicate, phase, res) -> None:
        with self.lock:
            self.db.execute(
                "INSERT OR REPLACE INTO labels VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ck, th, C.MODEL, E.RUBRIC_VERSION, replicate, res["status"],
                 json.dumps(res["label"]) if res["label"] is not None else None,
                 json.dumps(res["warnings"]), res["resolved_model"], res["response_id"],
                 json.dumps(res["usage"]), res["cost_usd"], scrub(res["error"]) if res["error"] else None,
                 res["ts"], res["attempts"], phase))
            self.db.commit()

    def log_call(self, ck, phase, outcome, usage, error) -> None:
        with self.lock:
            self.db.execute(
                "INSERT INTO calls(cache_key, phase, ts, outcome, usage, cost_usd, cost_std_usd, error) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (ck, phase, now(), outcome, json.dumps(usage), cost_usd(usage), cost_usd(usage, "standard"),
                 scrub(error) if error else None))
            self.db.commit()

    def total_cost(self) -> float:
        with self.lock:
            return self.db.execute("SELECT COALESCE(SUM(cost_usd),0) FROM calls").fetchone()[0]

    def usage_by_phase(self) -> dict:
        out = {}
        with self.lock:
            rows = self.db.execute("SELECT phase, outcome, usage, cost_usd, cost_std_usd FROM calls").fetchall()
        for phase, outcome, usage, cu, cs in rows:
            u = json.loads(usage) if usage else {}
            d = out.setdefault(phase, {"api_calls": 0, "ok_calls": 0, "failed_calls": 0, "input_tokens": 0,
                                       "cached_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
                                       "cost_usd_upper": 0.0, "cost_usd_standard": 0.0})
            d["api_calls"] += 1
            d["ok_calls" if outcome == "ok" else "failed_calls"] += 1
            for k in ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens"):
                d[k] += u.get(k, 0) or 0
            d["cost_usd_upper"] += cu or 0.0
            d["cost_usd_standard"] += cs or 0.0
        return out

    def labels_for(self, replicate=None) -> dict:
        """item_id -> label row (dict) for mapped items."""
        q = ("SELECT m.item_id, m.item_kind, m.replicate, l.* FROM item_map m LEFT JOIN labels l "
             "ON m.cache_key = l.cache_key")
        with self.lock:
            cur = self.db.execute(q)
            cols = [c[0] for c in cur.description]
            rows = cur.fetchall()
        out = {}
        for r in rows:
            d = dict(zip(cols, r))
            if replicate is not None and d["replicate"] != replicate:
                continue
            out[(d["item_id"], d["replicate"])] = d
        return out


# ---- one call ----------------------------------------------------------------------------------
RETRYABLE = (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError,
             openai.InternalServerError)
FATAL = (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError)


class FatalAPIError(RuntimeError):
    pass


class BudgetExhausted(RuntimeError):
    pass


def request_kwargs(text: str, max_out: int) -> dict:
    return dict(model=C.MODEL, instructions=E.INSTRUCTIONS, input=E.build_input(text),
                reasoning={"effort": C.REASONING_EFFORT}, text={"format": E.FORMAT},
                max_output_tokens=max_out, store=False, prompt_cache_key=E.PROMPT_CACHE_KEY)


def usage_dict(resp) -> dict:
    u = getattr(resp, "usage", None)
    if u is None:
        return {}
    d = u.model_dump() if hasattr(u, "model_dump") else dict(u)
    return {"input_tokens": d.get("input_tokens") or 0,
            "cached_tokens": (d.get("input_tokens_details") or {}).get("cached_tokens") or 0,
            "output_tokens": d.get("output_tokens") or 0,
            "reasoning_tokens": (d.get("output_tokens_details") or {}).get("reasoning_tokens") or 0}


def refusal_text(resp):
    for item in getattr(resp, "output", None) or []:
        for c in getattr(item, "content", None) or []:
            if getattr(c, "type", None) == "refusal":
                return getattr(c, "refusal", "refused")
    return None


def _retry_after(e) -> float | None:
    try:
        v = e.response.headers.get("retry-after")
        return float(v) if v else None
    except Exception:
        return None


def call_one(client, text, ck, phase, cache, budget, limiter, sleep=time.sleep) -> dict:
    """Evaluate one text. Returns a result dict; raises FatalAPIError / BudgetExhausted to stop the run."""
    usage_total = {"input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
    res = {"status": "failed", "label": None, "warnings": [], "resolved_model": None, "response_id": None,
           "usage": usage_total, "cost_usd": 0.0, "error": None, "ts": now(), "attempts": 0}
    max_out, parse_retry_used, trunc_retry_used = C.MAX_OUTPUT_TOKENS, False, False
    attempt = 0
    while attempt < C.MAX_ATTEMPTS:
        attempt += 1
        res["attempts"] = attempt
        reserve = worst_case_cost(text, max_out)
        if not budget.reserve(reserve):
            res["error"] = "budget limit reached before this call"
            res["status"] = "not_run_budget"
            raise BudgetExhausted(res["error"])
        limiter.wait()
        usage = {}
        try:
            resp = client.responses.create(**request_kwargs(text, max_out))
            usage = usage_dict(resp)
            for k in usage_total:
                usage_total[k] += usage.get(k, 0)
            res["resolved_model"] = getattr(resp, "model", None)
            res["response_id"] = getattr(resp, "id", None)
            status = getattr(resp, "status", "completed")
            if status == "incomplete":
                reason = getattr(getattr(resp, "incomplete_details", None), "reason", None)
                raise ValueError(f"incomplete response: {reason}")
            ref = refusal_text(resp)
            if ref:
                res["status"], res["error"] = "refused", f"refusal: {ref[:200]}"
                cache.log_call(ck, phase, "refused", usage, res["error"])
                break
            label, warnings = E.validate_label(resp.output_text)
            res.update(status="ok", label=label, warnings=warnings, error=None, ts=now())
            cache.log_call(ck, phase, "ok", usage, None)
            break
        except FATAL as e:
            cache.log_call(ck, phase, "fatal", usage, repr(e))
            res["error"] = f"{type(e).__name__}: {scrub(e)}"
            raise FatalAPIError(res["error"]) from None
        except RETRYABLE as e:
            cache.log_call(ck, phase, "retryable_error", usage, repr(e))
            res["error"] = f"{type(e).__name__}: {scrub(e)}"
            wait = _retry_after(e) or min(60.0, 2.0 ** attempt) * (0.5 + random.random())
            sleep(wait)
        except openai.APIStatusError as e:      # 400/422 etc.: not retryable, item fails
            cache.log_call(ck, phase, "api_error", usage, repr(e))
            res["error"] = f"{type(e).__name__}: {scrub(e)}"
            break
        except ValueError as e:                 # schema / truncation problems: one retry each
            cache.log_call(ck, phase, "invalid_output", usage, str(e))
            res["error"] = f"invalid output: {scrub(e)}"
            if "incomplete" in str(e) and "max_output_tokens" in str(e) and not trunc_retry_used:
                trunc_retry_used, max_out = True, C.RETRY_MAX_OUTPUT_TOKENS
                continue
            if not parse_retry_used and "incomplete" not in str(e):
                parse_retry_used = True
                continue
            break
        finally:
            budget.settle(reserve, cost_usd(usage))
    res["usage"] = usage_total
    res["cost_usd"] = cost_usd(usage_total)
    return res


# ---- many calls --------------------------------------------------------------------------------
def prepare(items) -> list:
    for it in items:
        it["text_hash"] = text_hash(it["text"])
        it["cache_key"] = cache_key(C.MODEL, E.RUBRIC_VERSION, it["replicate"], it["text_hash"])
    return items


def run_items(client, items, phase, cache, budget, workers=None, rpm=None, sleep=time.sleep) -> dict:
    items = prepare(items)
    cache.map_items(items)
    done = cache.ok_keys()
    todo, seen = [], set()
    for it in items:
        if it["cache_key"] in done or it["cache_key"] in seen:
            continue
        seen.add(it["cache_key"])
        todo.append(it)
    summary = {"phase": phase, "items": len(items), "unique_texts": len({i["cache_key"] for i in items}),
               "already_cached": len({i["cache_key"] for i in items} & done), "to_call": len(todo),
               "ok": 0, "failed": 0, "not_run": 0, "stopped": None}
    log(f"[{phase}] {summary['items']} items, {summary['unique_texts']} unique, "
        f"{summary['already_cached']} cached, {len(todo)} to call; spent so far ${budget.spent:.4f}")
    if not todo:
        return summary
    stop = threading.Event()
    lock = threading.Lock()
    state = {"consecutive_fail": 0, "n": 0}
    limiter = RateLimiter(C.MAX_RPM if rpm is None else rpm)

    def task(it):
        if stop.is_set():
            return "not_run"
        try:
            res = call_one(client, it["text"], it["cache_key"], phase, cache, budget, limiter, sleep=sleep)
        except BudgetExhausted:
            with lock:
                summary["stopped"] = summary["stopped"] or "budget limit reached"
            stop.set()
            return "not_run"
        except FatalAPIError as e:
            with lock:
                summary["stopped"] = summary["stopped"] or f"fatal API error: {e}"
            stop.set()
            return "failed"
        cache.put_label(it["cache_key"], it["text_hash"], it["replicate"], phase, res)
        with lock:
            state["n"] += 1
            if res["status"] == "ok":
                state["consecutive_fail"] = 0
            else:
                state["consecutive_fail"] += 1
                log(f"[{phase}] item {it['item_id']} failed: {res['error']}", echo=False)
                if state["consecutive_fail"] >= C.CIRCUIT_BREAKER:
                    summary["stopped"] = summary["stopped"] or (
                        f"circuit breaker: {C.CIRCUIT_BREAKER} consecutive failures; last: {res['error']}")
                    stop.set()
            if state["n"] % 500 == 0:
                log(f"[{phase}] {state['n']}/{len(todo)} done; spent ${budget.spent:.4f}")
        return "ok" if res["status"] == "ok" else "failed"

    with ThreadPoolExecutor(max_workers=workers or C.WORKERS) as ex:
        for outcome in ex.map(task, todo):
            summary[outcome] += 1
    log(f"[{phase}] finished: ok={summary['ok']} failed={summary['failed']} not_run={summary['not_run']} "
        f"stopped={summary['stopped']}; spent ${budget.spent:.4f}")
    return summary
