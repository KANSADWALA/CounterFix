"""bench/_groq_keys.py: the owner's Groq key rotation, run offline with fake per-key callers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from bench import _groq_keys as gk

from counterfix import CallRecord, Message
from counterfix.core.caller import DailyLimitError
from counterfix.core.record import Usage


@pytest.fixture
def keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    monkeypatch.setattr(gk, "_DIR", tmp_path)
    monkeypatch.setattr(gk, "_KEY_MARKER_PATH", tmp_path / "active.hash")
    monkeypatch.setattr(gk.GroqRateLimiter, "_instance", None)
    monkeypatch.setattr(gk.time, "sleep", lambda s: None)
    names = ["key-a", "key-b", "key-c"]
    monkeypatch.setenv("GROQ_API_KEYS", ",".join(names))
    return names


class Fake:
    def __init__(self, key: str, log: list[str], fail: dict[str, Exception]) -> None:
        self.key, self.log, self.fail = key, log, fail

    def complete(self, messages: Any, **params: Any) -> CallRecord:
        self.log.append(self.key)
        if self.key in self.fail:
            raise self.fail[self.key]
        return CallRecord(
            model="m",
            messages=messages,
            response_text="ok",
            finish_reason="stop",
            usage=Usage(prompt_tokens=10, completion_tokens=5),
        )


def caller(keys: list[str], fail: dict[str, Exception]) -> tuple[gk.RotatingGroqCaller, list[str]]:
    log: list[str] = []
    c = gk.RotatingGroqCaller.__new__(gk.RotatingGroqCaller)
    c.model, c.provider, c.name = "m", "groq", "groq:m"
    c._callers = {k: Fake(k, log, fail) for k in keys}
    return c, log


ASK = [Message(role="user", content="Hi")]


def test_a_key_at_its_daily_limit_hands_the_call_to_the_next(keys: list[str]) -> None:
    c, log = caller(keys, {"key-a": DailyLimitError("groq:m: the daily limit is used up (RPD)")})
    assert c.complete(ASK).response_text == "ok"
    assert c.complete(ASK).response_text == "ok"
    assert log == ["key-a", "key-b", "key-b"]  # key-a is not asked again


def test_a_rejected_key_is_skipped_and_the_real_usage_is_booked(keys: list[str]) -> None:
    c, log = caller(keys, {"key-a": RuntimeError("Error code: 401 - Invalid API Key")})
    c.complete(ASK, max_tokens=100)
    assert log == ["key-a", "key-b"]
    limiter = gk.GroqRateLimiter.get()
    assert limiter._used(limiter._hash_of("key-b")) == 15  # what Groq billed, not the estimate


def test_when_every_key_is_used_up_it_waits_for_one_to_free_up(
    keys: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner's design: sleep (in steps of at most 5 minutes) until a key's 24 hours
    roll over, rather than fail the run."""

    class Waited(Exception):
        pass

    def sleep(seconds: float) -> None:
        assert 1 <= seconds <= 300
        raise Waited

    gone = DailyLimitError("the daily limit is used up (RPD)")
    c, log = caller(keys, dict.fromkeys(keys, gone))
    monkeypatch.setattr(gk.time, "sleep", sleep)
    with pytest.raises(Waited):
        c.complete(ASK)
    assert sorted(set(log)) == keys


def test_the_ledger_survives_a_restart(keys: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    c, _ = caller(keys, {})
    c.complete(ASK)
    monkeypatch.setattr(gk.GroqRateLimiter, "_instance", None)
    limiter = gk.GroqRateLimiter.get()
    assert limiter._used(limiter._hash_of("key-a")) == 15


def test_another_error_is_not_retried_on_other_keys(keys: list[str]) -> None:
    c, log = caller(keys, {"key-a": ValueError("bad request")})
    with pytest.raises(ValueError):
        c.complete(ASK)
    assert log == ["key-a"]


def test_the_bench_builds_a_rotating_judge_with_only_the_key_list(
    keys: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from bench import fix_seed

    monkeypatch.delenv("GROQ_API_KEY", raising=False)  # .env may hold only GROQ_API_KEYS
    judge = fix_seed.make_panel(["groq:openai/gpt-oss-20b"])
    assert judge.judge.caller.keys == 3


def test_the_bench_target_rotates_keys_too(
    keys: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from bench import fix_seed

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert fix_seed.make_rate_limited("groq:openai/gpt-oss-120b", timeout=120).keys == 3
