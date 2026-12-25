"""Groq key rotation for live bench runs (bench code only; the library is unchanged).

The owner's rate limiter (utils/rate_limiter.py, pasted in the project thread on
2026-12-23): a per-key rolling-24h token ledger persisted to disk, rotation to the next key
when one is near its budget or Groq says its daily allowance is used up (429 TPD/RPD),
401 keys taken out of rotation, and backoff with jitter for per-minute 429s.

Changes from the pasted file, and why:
- stdlib ``logging`` instead of loguru (loguru is not a counterfix dependency, and CI
  imports bench scripts);
- the ledger lives in ``bench/cache/groq/`` (git-ignored) instead of ``data/``;
- ``RotatingGroqCaller`` (at the end) plugs it into counterfix: a ModelCaller that sends
  each call through ``call_groq`` on a per-key counterfix caller, so a judge spec
  ``groq:MODEL`` uses every key in ``GROQ_API_KEYS``. Per-minute waits stay with
  counterfix's RateLimitedCaller (one per key); a daily limit it reports rotates the key.

Keys come from ``GROQ_API_KEYS`` (comma-separated) or ``GROQ_API_KEY``; they are never
printed, only their hash prefixes.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import random
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, TypeVar

logger = logging.getLogger("bench.groq_keys")

T = TypeVar("T")

_DIR = Path(__file__).resolve().parent / "cache" / "groq"
_KEY_MARKER_PATH = _DIR / "groq_active_key.hash"

# Per-key rolling-24h budget (the owner's default; GROQ_DAILY_TOKEN_BUDGET overrides).
# Groq applies limits per organisation, so keys of one account share one pool.
DEFAULT_DAILY_BUDGET = int(os.getenv("GROQ_DAILY_TOKEN_BUDGET", "170000"))


def _atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON via a temp file + atomic rename; retried while Windows holds the file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f)
    delay = 0.05
    for _ in range(10):  # ~5 s of patience in total
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(delay)
            delay = min(delay * 2, 1.0)
    logger.warning(f"{path.name} stayed locked by another program; writing it in place instead.")
    with open(path, "w") as f:
        json.dump(data, f)
    with contextlib.suppress(OSError):
        tmp.unlink()


class GroqRateLimiter:
    """Token usage per API key in a rolling window, persisted to disk (one file per key
    hash), with rotation to the next key when the active one would exceed its budget."""

    _instance: GroqRateLimiter | None = None  # the ledger without a model (tests, old callers)
    _instances: ClassVar[dict[str, GroqRateLimiter]] = {}
    _lock = threading.RLock()

    def __init__(
        self,
        daily_token_budget: int = DEFAULT_DAILY_BUDGET,
        window_hours: float = 24.0,
        model: str = "",
    ):
        # Groq's limits are per model: one ledger per model, so a model that used up its day
        # does not stop another (2026-12-23: qwen3.8-27b's daily limit blocked gpt-oss-120b)
        self.model = model
        self.daily_token_budget = daily_token_budget
        self.window_seconds = window_hours * 3600
        self._keys: list[str] = self._load_key_list()
        self._active_idx: int = 0
        self._events: dict[str, list[tuple[float, int]]] = {}
        self._dead: set[str] = set()  # keys Groq rejected with 401, skipped for this process
        self._cool: dict[str, float] = {}  # key hash -> time its per-minute 429 wears off
        for key in self._keys:
            h = self._hash_of(key)
            self._events[h] = self._load(h)
        self._restore_active_index()

    @classmethod
    def get(cls, model: str = "") -> GroqRateLimiter:
        with cls._lock:
            if not model:
                if cls._instance is None:
                    cls._instance = cls()
                limiter = cls._instance
            else:
                if model not in cls._instances:
                    cls._instances[model] = cls(model=model)
                limiter = cls._instances[model]
            limiter._maybe_reset_for_key_change()
            return limiter

    @staticmethod
    def _load_key_list() -> list[str]:
        multi = os.getenv("GROQ_API_KEYS", "")
        if multi.strip():
            keys = [k.strip() for k in multi.split(",") if k.strip()]
            if keys:
                return list(dict.fromkeys(keys))
        single = os.getenv("GROQ_API_KEY", "").strip()
        return [single] if single else []

    @staticmethod
    def _hash_of(key: str) -> str:
        return hashlib.sha256(key.encode()).hexdigest()[:16]

    @staticmethod
    def _current_key_hash() -> str:
        return hashlib.sha256(os.getenv("GROQ_API_KEY", "").encode()).hexdigest()[:16]

    def has_keys(self) -> bool:
        return any(self._hash_of(k) not in self._dead for k in self._keys)

    def mark_invalid(self, key: str) -> bool:
        """Take a key Groq rejected (401) out of rotation and switch to the next live key.
        Returns False when no live key is left."""
        with self._lock:
            h = self._hash_of(key)
            if h not in self._dead:
                self._dead.add(h)
                logger.error(f"[RATE_LIMITER] Key {h} rejected by Groq (invalid/revoked).")
            if self._keys and self.active_key_hash() == h:
                for offset in range(1, len(self._keys)):
                    idx = (self._active_idx + offset) % len(self._keys)
                    cand = self._hash_of(self._keys[idx])
                    if cand not in self._dead:
                        self._active_idx = idx
                        self._write_marker(cand)
                        logger.info(f"[RATE_LIMITER] Switched to key {cand}.")
                        break
            return self.has_keys()

    @staticmethod
    def estimate_tokens(prompt_text: str, max_output_tokens: int = 0) -> int:
        """Estimate input plus maximum output tokens for budget reservation."""
        input_tokens = max(1, (len(prompt_text) + 3) // 4)
        return input_tokens + max(0, int(max_output_tokens))

    def active_key(self) -> str:
        return self._keys[self._active_idx] if self._keys else ""

    def active_key_hash(self) -> str:
        return self._hash_of(self.active_key()) if self._keys else ""

    def _usage_path(self, key_hash: str) -> Path:
        slug = "".join(c if c.isalnum() else "-" for c in self.model)
        return _DIR / (
            f"groq_usage_{key_hash}_{slug}.json" if slug else f"groq_usage_{key_hash}.json"
        )

    @staticmethod
    def _write_marker(key_hash: str) -> None:
        try:
            _KEY_MARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
            _KEY_MARKER_PATH.write_text(key_hash)
        except OSError:
            pass

    def _restore_active_index(self) -> None:
        if not self._keys:
            return
        if _KEY_MARKER_PATH.exists():
            old_hash = _KEY_MARKER_PATH.read_text().strip()
            for i, k in enumerate(self._keys):
                if self._hash_of(k) == old_hash:
                    self._active_idx = i
                    return
        self._write_marker(self._hash_of(self._keys[0]))

    def _maybe_reset_for_key_change(self) -> None:
        """Single-key manual-swap path only; multi-key mode rotates in reserve()."""
        if len(self._keys) > 1:
            return
        current_hash = self._current_key_hash()
        old_hash = _KEY_MARKER_PATH.read_text().strip() if _KEY_MARKER_PATH.exists() else None
        if old_hash == current_hash:
            return
        self._keys = self._load_key_list()
        self._active_idx = 0
        h = self.active_key_hash() or current_hash
        usage_path = self._usage_path(h)
        if usage_path.exists():
            try:
                usage_path.unlink()
                logger.info(f"[RATE_LIMITER] GROQ_API_KEY changed: reset {usage_path.name}.")
            except OSError as e:
                logger.warning(f"[RATE_LIMITER] Could not reset {usage_path.name}: {e}")
        self._write_marker(current_hash)
        self._events[h] = []

    def _load(self, key_hash: str) -> list[tuple[float, int]]:
        path = self._usage_path(key_hash)
        if path.exists():
            try:
                with open(path) as f:
                    data = json.load(f)
                return [(e["ts"], e["tokens"]) for e in data]
            except Exception:
                logger.warning(f"Could not parse {path.name}; starting with empty usage history.")
        return []

    def _save(self, key_hash: str) -> None:
        try:
            _atomic_write_json(
                self._usage_path(key_hash),
                [{"ts": ts, "tokens": tok} for ts, tok in self._events.get(key_hash, [])],
            )
        except Exception as e:
            logger.warning(f"Could not persist rate limiter usage: {e}")

    def _prune(self, key_hash: str) -> None:
        cutoff = time.time() - self.window_seconds
        self._events[key_hash] = [
            (ts, tok) for ts, tok in self._events.get(key_hash, []) if ts >= cutoff
        ]

    def _used(self, key_hash: str) -> int:
        self._prune(key_hash)
        return sum(tok for _, tok in self._events.get(key_hash, []))

    def reserve(self, estimated_tokens: int) -> None:
        with self._lock:
            self._maybe_reset_for_key_change()
            while True:
                if not self.has_keys():
                    raise RuntimeError("[RATE_LIMITER] No valid GROQ_API_KEY / GROQ_API_KEYS.")
                h = self.active_key_hash()
                used = self._used(h)
                now = time.time()
                if (
                    h not in self._dead
                    and self._cool.get(h, 0.0) <= now
                    and used + estimated_tokens <= self.daily_token_budget
                ):
                    self._events.setdefault(h, []).append((time.time(), estimated_tokens))
                    self._save(h)
                    return
                rotated = False
                for offset in range(1, len(self._keys)):
                    idx = (self._active_idx + offset) % len(self._keys)
                    cand_hash = self._hash_of(self._keys[idx])
                    if cand_hash in self._dead or self._cool.get(cand_hash, 0.0) > now:
                        continue
                    if self._used(cand_hash) + estimated_tokens <= self.daily_token_budget:
                        self._active_idx = idx
                        self._write_marker(cand_hash)
                        logger.info(f"[RATE_LIMITER] Key {h} exhausted: rotated to {cand_hash}.")
                        rotated = True
                        break
                if rotated:
                    continue
                cooling = [
                    until
                    for k in self._keys
                    if (kh := self._hash_of(k)) not in self._dead
                    and (until := self._cool.get(kh, 0.0)) > now
                    and self._used(kh) + estimated_tokens <= self.daily_token_budget
                ]
                if cooling:  # keys with budget are only waiting out a per-minute limit
                    wait = min(max(0.5, min(cooling) - now), 300.0)
                    logger.info(
                        f"[RATE_LIMITER] Every key is at its per-minute limit: {wait:.0f}s."
                    )
                    self._lock.release()
                    try:
                        time.sleep(wait)
                    finally:
                        self._lock.acquire()
                    continue
                if h in self._dead:  # only dead keys left with budget: nothing to wait for
                    raise RuntimeError("[RATE_LIMITER] Every remaining key is invalid.")
                events = self._events.get(h, [])
                oldest_ts = min(ts for ts, _ in events) if events else time.time()
                wait = min(max(1.0, (oldest_ts + self.window_seconds) - time.time()), 300.0)
                logger.warning(
                    f"[RATE_LIMITER] All key(s) near budget ({used}/{self.daily_token_budget} "
                    f"on the active key); need {estimated_tokens}. Sleeping {wait:.0f}s."
                )
                time.sleep(wait)

    def record_actual(self, key: str, estimated: int, actual: int) -> None:
        """Replace the reserved estimate with the tokens Groq actually billed."""
        if not actual or actual <= 0:
            return
        with self._lock:
            h = self._hash_of(key)
            events = self._events.setdefault(h, [])
            for i in range(len(events) - 1, -1, -1):  # the latest reservation of this size
                if events[i][1] == estimated:
                    events[i] = (events[i][0], int(actual))
                    break
            else:
                events.append((time.time(), max(0, int(actual) - int(estimated))))
            self._save(h)

    def cool(self, key: str, seconds: float, estimated: int) -> None:
        """Groq said this key is at its per-minute limit: give back the reservation (no
        tokens were billed) and pass calls to other keys until the limit wears off."""
        with self._lock:
            h = self._hash_of(key)
            self._cool[h] = max(self._cool.get(h, 0.0), time.time() + max(seconds, 1.0))
            events = self._events.get(h, [])
            for i in range(len(events) - 1, -1, -1):
                if events[i][1] == estimated:
                    del events[i]
                    self._save(h)
                    break

    def mark_exhausted(self, key: str, retry_after_s: float = 0.0) -> None:
        """Groq said this key's daily allowance is used up: fill its ledger so reserve()
        rotates. The top-up frees up no earlier than Groq said it would."""
        with self._lock:
            h = self._hash_of(key)
            missing = self.daily_token_budget - self._used(h)
            if missing > 0:
                events = self._events.setdefault(h, [])
                now = time.time()
                earliest = now - self.window_seconds + retry_after_s + 60
                ts = max(min((t for t, _ in events), default=earliest), earliest)
                events.append((min(ts, now), missing))
                self._save(h)
            logger.warning(f"[RATE_LIMITER] Key {h} hit Groq's daily limit: rotating.")

    def remaining_budget(self) -> int:
        return max(0, self.daily_token_budget - self._used(self.active_key_hash()))


def call_with_backoff(fn: Callable[[], T], max_retries: int = 5, base_wait: float = 3.0) -> T:
    """Exponential backoff with jitter for a per-minute 429; anything else is re-raised."""
    last_exc: Exception = RuntimeError("call_with_backoff: no attempts made")
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:
            last_exc = e
            msg = str(e)
            if "429" not in msg and "rate" not in msg.lower():
                raise
            if is_daily_limit_error(e):
                raise  # waiting seconds cannot fix a per-day limit; call_groq() rotates keys
            wait = base_wait * (2**attempt) + random.uniform(0, 1.5)
            logger.warning(f"[RATE_LIMIT] attempt {attempt + 1}/{max_retries}: {wait:.1f}s")
            time.sleep(wait)
    raise last_exc


_usage = threading.local()


def report_usage(tokens: int) -> None:
    """Called inside fn(); call_groq() then books the real token count."""
    _usage.tokens = int(tokens)


def is_daily_limit_error(exc: Exception) -> bool:
    """True for Groq's per-day limits (tokens or requests per day), not per-minute ones.
    counterfix's own DailyLimitError counts too: RateLimitedCaller raises it for exactly
    these 429s, and its message keeps Groq's text."""
    from counterfix.core.caller import DailyLimitError

    if isinstance(exc, DailyLimitError):
        return True
    msg = str(exc)
    return ("429" in msg or "rate_limit" in msg) and any(
        t in msg for t in ("tokens per day", "(TPD)", "requests per day", "(RPD)")
    )


def retry_after_seconds(exc: Exception) -> float:
    """Parse Groq's 'Please try again in 1h2m3.5s' hint; 0 if absent."""
    import re

    m = re.search(r"try again in ((?:\d+h)?(?:\d+m)?(?:[\d.]+s)?)", str(exc))
    if not m or not m.group(1):
        return 0.0
    total = 0.0
    for val, unit in re.findall(r"([\d.]+)([hms])", m.group(1)):
        total += float(val) * {"h": 3600, "m": 60, "s": 1}[unit]
    return total


def is_auth_error(exc: Exception) -> bool:
    """True for Groq's 401 'Invalid API Key' (never fixed by retrying the same key)."""
    msg = str(exc)
    return "Error code: 401" in msg or "invalid_api_key" in msg or "Invalid API Key" in msg


def call_groq(
    estimated_tokens: int, fn: Callable[[str], T], max_retries: int = 5, model: str = ""
) -> T:
    """reserve() budget and call fn(api_key). At a per-minute 429 the key rests until Groq's
    "try again in" time and the call moves to the next key at once (no request is spent
    waiting on a busy key); at a 401 or the daily limit the key leaves the rotation. A
    passing 5xx is retried up to ``max_retries`` times on the next key."""
    from counterfix.core.caller import _rate_limited, _server_error

    limiter = GroqRateLimiter.get(model)
    tried = server = 0
    while True:
        limiter.reserve(estimated_tokens)
        key = limiter.active_key()
        _usage.tokens = 0
        try:
            out = fn(key)
            limiter.record_actual(key, estimated_tokens, getattr(_usage, "tokens", 0))
            return out
        except Exception as e:
            if is_auth_error(e):
                tried += 1
                if tried > len(limiter._keys) or not limiter.mark_invalid(key):
                    raise
            elif is_daily_limit_error(e):
                tried += 1
                if tried > len(limiter._keys):
                    raise
                limiter.mark_exhausted(key, retry_after_seconds(e))
            elif _rate_limited(e):  # per minute: rest this key, go on with another
                limiter.cool(key, retry_after_seconds(e) or 10.0, estimated_tokens)
            elif _server_error(e) and server < max_retries:
                server += 1
                limiter.cool(key, 5.0 * server, estimated_tokens)
            else:
                raise


class RotatingGroqCaller:
    """A counterfix ModelCaller for ``groq:MODEL`` that spreads calls over every key in
    ``GROQ_API_KEYS`` through :func:`call_groq`. One RateLimitedCaller per key keeps
    counterfix's per-minute pacing; its DailyLimitError rotates to the next key."""

    def __init__(self, model: str, *, timeout: float | None = None) -> None:
        from counterfix.core.caller import RateLimitedCaller
        from counterfix.core.presets import make_caller, rpm_for

        spec = f"groq:{model}"
        self.model, self.provider, self.name = model, "groq", spec
        self._callers: dict[str, Any] = {}
        saved = os.environ.get("GROQ_API_KEY")
        try:  # make_client reads the key from the environment when it builds the client
            for key in GroqRateLimiter._load_key_list():
                os.environ["GROQ_API_KEY"] = key
                # retries=0: a 429 or 5xx comes straight back, so call_groq() moves to
                # another key instead of this one re-sending after a wait
                self._callers[key] = RateLimitedCaller(
                    make_caller(spec, timeout=timeout), rpm_for(spec), retries=0
                )
        finally:
            if saved is None:
                os.environ.pop("GROQ_API_KEY", None)
            else:
                os.environ["GROQ_API_KEY"] = saved

    @property
    def keys(self) -> int:
        return len(self._callers)

    def complete(self, messages: Any, **params: Any) -> Any:
        text = "\n".join(
            str(m.get("content") if isinstance(m, dict) else m.content) for m in messages
        )
        estimate = GroqRateLimiter.estimate_tokens(text, params.get("max_tokens") or 1024)

        def send(key: str) -> Any:
            record = self._callers[key].complete(messages, **params)
            usage = record.usage
            if usage is not None:
                report_usage((usage.prompt_tokens or 0) + (usage.completion_tokens or 0))
            return record

        return call_groq(estimate, send, model=self.model)


def groq_configured() -> bool:
    """A Groq key in .env: one in GROQ_API_KEY, or a list in GROQ_API_KEYS."""
    return bool(os.environ.get("GROQ_API_KEY") or os.environ.get("GROQ_API_KEYS", "").strip())


def make_rate_limited(spec: str, timeout: float | None = None) -> Any:
    """A paced caller for every bench script; for groq: with keys in GROQ_API_KEYS, one that
    rotates them (its name is still ``groq:MODEL``, so cached verdicts keep matching)."""
    from counterfix.core.caller import RateLimitedCaller
    from counterfix.core.presets import make_caller, rpm_for

    if spec.startswith("groq:") and os.environ.get("GROQ_API_KEYS", "").strip():
        return RotatingGroqCaller(spec.split(":", 1)[1], timeout=timeout)
    return RateLimitedCaller(make_caller(spec, timeout=timeout), rpm_for(spec))
