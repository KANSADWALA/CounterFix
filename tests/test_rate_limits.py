"""RateLimitedCaller: daily quota against per-minute limits, for Gemini and Groq.

Gemini's OpenAI-compatible endpoint answers errors as a JSON list, and openai 3.x then leaves
the provider's message out of ``str(exc)`` ("Error code: 429"). Before the fix, a Gemini daily
quota was retried up to 6 times with 15 s waits. Every test uses a fake server on 127.0.0.1
with the real openai SDK (``max_retries=0``, so every request counted is counterfix's own);
waits are recorded, not slept.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from counterfix.core import caller as caller_mod
from counterfix.core.caller import (
    DailyLimitError,
    OpenAICompatibleCaller,
    RateLimitedCaller,
    is_daily_limit,
    retry_after,
)

openai = pytest.importorskip("openai")
MESSAGES = [{"role": "user", "content": "hi"}]
OK = {
    "id": "x",
    "object": "chat.completion",
    "created": 0,
    "model": "m",
    "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}
    ],
}


METRIC = "generativelanguage.googleapis.com/generate_content_free_tier_requests"


def gemini_429(quota_id: str, retry_delay: str = "41s", message: str | None = None) -> bytes:
    """Gemini's real shape: a list, QuotaFailure violations, RetryInfo. The message text does
    not say "per day"; only the structured quotaId does."""
    msg = message or (
        "You exceeded your current quota, please check your plan and billing details. "
        "Quota exceeded for metric: generativelanguage.googleapis.com/"
        "generate_content_free_tier_requests, limit: 500, model: gemini-3.5-flash-lite"
    )
    return json.dumps([{"error": {
        "code": 429, "message": msg, "status": "RESOURCE_EXHAUSTED",
        "details": [
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{
                "quotaMetric": METRIC,
                "quotaId": quota_id, "quotaValue": "500"}]},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay},
        ]}}]).encode()  # fmt: skip


GEMINI_DAILY = gemini_429("GenerateRequestsPerDayPerProjectPerModel-FreeTier")
GEMINI_MINUTE = gemini_429("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "2s")
GEMINI_500 = json.dumps(
    [{"error": {"code": 500, "message": "An internal error has occurred.", "status": "INTERNAL"}}]
).encode()
GROQ_DAILY = json.dumps({"error": {
    "message": "Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_x` service "
    "tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199990, Requested 500. "
    "Please try again in 3m2.5s.", "type": "tokens",
    "code": "rate_limit_exceeded"}}).encode()  # fmt: skip
GROQ_MINUTE = json.dumps({"error": {
    "message": "Rate limit reached for model `qwen/qwen3.8-27b` on tokens per minute (TPM): "
    "Limit 6000, Used 5990, Requested 500. Please try again in 1.5s.", "type": "tokens",
    "code": "rate_limit_exceeded"}}).encode()  # fmt: skip


class Server:
    """Answers from a script of (status, body, content-type); the last entry repeats."""

    def __init__(self) -> None:
        self.script: list[tuple[int, bytes, str]] = [(200, json.dumps(OK).encode(), "json")]
        self.count = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                status, body, kind = outer.script[min(outer.count, len(outer.script) - 1)]
                outer.count += 1
                self.send_response(status)
                self.send_header(
                    "Content-Type", "application/json" if kind == "json" else "text/html"
                )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server() -> Iterator[Server]:
    s = Server()
    yield s
    s.close()


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record RateLimitedCaller's waits instead of sleeping them."""
    seen: list[float] = []
    monkeypatch.setattr(caller_mod.time, "sleep", seen.append)
    return seen


def make(server: Server, **kw: Any) -> RateLimitedCaller:
    client = openai.OpenAI(base_url=server.url, api_key="fake-test-key", max_retries=0)
    return RateLimitedCaller(OpenAICompatibleCaller(client, "m"), 0, **kw)


def raised(server: Server, script: list[tuple[int, bytes, str]]) -> Exception:
    """The real SDK exception for a scripted reply."""
    server.script, server.count = script, 0
    client = openai.OpenAI(base_url=server.url, api_key="fake-test-key", max_retries=0)
    with pytest.raises(Exception) as caught:
        client.chat.completions.create(model="m", messages=MESSAGES)
    server.count = 0
    return caught.value


# --- Gemini --------------------------------------------------------------------------


def test_gemini_daily_quota_stops_at_once(server: Server, waits: list[float]) -> None:
    server.script = [(429, GEMINI_DAILY, "json")]
    rl = make(server)
    with pytest.raises(DailyLimitError) as caught:
        rl.complete(MESSAGES)
    assert server.count == 1 and waits == []  # no retry, no wait
    assert "You exceeded your current quota" in str(caught.value)  # the provider's message
    assert "fake-test-key" not in str(caught.value)
    assert isinstance(caught.value.__cause__, openai.RateLimitError)  # context kept


def test_after_a_daily_quota_nothing_more_is_sent(server: Server, waits: list[float]) -> None:
    server.script = [(429, GEMINI_DAILY, "json"), (200, json.dumps(OK).encode(), "json")]
    rl = make(server)
    for _ in range(5):  # what fix() or a judge would do next: every call refused unsent
        with pytest.raises(DailyLimitError):
            rl.complete(MESSAGES)
    assert server.count == 1


def test_why_it_was_missed_before(server: Server) -> None:
    exc = raised(server, [(429, GEMINI_DAILY, "json")])
    assert caller_mod._DAILY.search(str(exc)) is None  # the old check read str(exc) only
    assert str(exc).startswith("Error code: 429")
    assert is_daily_limit(exc) is True  # the body's quotaId says PerDay


def test_gemini_per_minute_429_waits_retry_delay_then_succeeds(
    server: Server, waits: list[float]
) -> None:
    server.script = [(429, GEMINI_MINUTE, "json"), (200, json.dumps(OK).encode(), "json")]
    record = make(server).complete(MESSAGES)
    assert record.response_text == "ok" and server.count == 2
    assert waits == pytest.approx([3.0], abs=0.1)  # RetryInfo retryDelay "2s" + 1 s margin


def test_gemini_retry_delay_is_read_from_the_body(server: Server) -> None:
    exc = raised(server, [(429, GEMINI_MINUTE, "json")])
    assert retry_after(exc) == 2.0 and is_daily_limit(exc) is False


def test_structured_quota_ids_decide_over_the_text(server: Server) -> None:
    body = gemini_429("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "1s",
                      message="Quota exceeded; see your daily usage dashboard")  # fmt: skip
    exc = raised(server, [(429, body, "json")])
    assert is_daily_limit(exc) is False  # "daily" in the text, but the quota is per minute


def test_gemini_500_is_retried_twice_then_raised(server: Server, waits: list[float]) -> None:
    server.script = [(500, GEMINI_500, "json")]
    with pytest.raises(openai.InternalServerError):
        make(server).complete(MESSAGES)
    assert server.count == 3 and waits == pytest.approx([5.0, 10.0], abs=0.1)  # server_retries = 2


# --- bodies that are odd or missing ---------------------------------------------------


@pytest.mark.parametrize(
    "body,kind",
    [(b"<html>Too Many Requests</html>", "html"), (b"", "json"), (b"[not json", "json")],
    ids=["html", "empty", "broken-json"],
)
def test_odd_429_bodies_are_temporary_and_bounded(
    server: Server, waits: list[float], body: bytes, kind: str
) -> None:
    server.script = [(429, body, kind)]
    with pytest.raises(openai.RateLimitError):
        make(server, retries=2).complete(MESSAGES)
    assert server.count == 3 and waits == pytest.approx(
        [15.0, 30.0], abs=0.1
    )  # retries + 1, the usual backoff


def test_an_exception_with_no_body_at_all() -> None:
    assert is_daily_limit(RuntimeError("429: tokens per day exhausted")) is True
    assert is_daily_limit(RuntimeError("429 Too Many Requests")) is False
    assert retry_after(RuntimeError("429 Too Many Requests")) is None


# --- Groq: unchanged ---------------------------------------------------------------------


def test_groq_daily_limit_still_stops_at_once(server: Server, waits: list[float]) -> None:
    server.script = [(429, GROQ_DAILY, "json")]
    with pytest.raises(DailyLimitError) as caught:
        make(server).complete(MESSAGES)
    assert server.count == 1 and waits == [] and "(TPD)" in str(caught.value)


def test_groq_per_minute_limit_still_waits_and_retries(server: Server, waits: list[float]) -> None:
    server.script = [(429, GROQ_MINUTE, "json"), (200, json.dumps(OK).encode(), "json")]
    assert make(server).complete(MESSAGES).response_text == "ok"
    assert server.count == 2 and waits == pytest.approx([2.5], abs=0.1)  # "try again in 1.5s" + 1 s


# --- the budget --------------------------------------------------------------------------


def test_retries_never_exceed_the_budget(server: Server, waits: list[float]) -> None:
    server.script = [(429, GEMINI_MINUTE, "json")]
    with pytest.raises(openai.RateLimitError):
        make(server, retries=3).complete(MESSAGES)
    assert server.count == 4 and len(waits) == 3  # retries + 1 requests, never more


def test_a_shared_caller_is_refused_on_every_thread(server: Server, waits: list[float]) -> None:
    server.script = [(429, GEMINI_DAILY, "json")]
    rl = make(server)
    with pytest.raises(DailyLimitError):
        rl.complete(MESSAGES)
    errors: list[BaseException] = []

    def call() -> None:
        try:
            rl.complete(MESSAGES)
        except BaseException as exc:  # recorded and checked below
            errors.append(exc)

    threads = [threading.Thread(target=call) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(errors) == 4 and all(isinstance(e, DailyLimitError) for e in errors)
    assert server.count == 1


def test_a_key_echoed_by_the_provider_is_masked_in_the_daily_limit_message(
    server: Server, waits: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    key = "AIza" + "-fake-key-echoed-by-the-server-123456"  # split: not a key-shaped literal
    monkeypatch.setenv("GEMINI_API_KEY", key)
    echoed = gemini_429(
        "GenerateRequestsPerDayPerProjectPerModel-FreeTier", message=f"quota for {key} exhausted"
    )
    server.script = [(429, echoed, "json")]
    rl = make(server)
    for _ in range(2):  # the first error and the stored one for later calls
        with pytest.raises(DailyLimitError) as caught:
            rl.complete(MESSAGES)
        assert key not in str(caught.value) and "<GEMINI_API_KEY>" in str(caught.value)
