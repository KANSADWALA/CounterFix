"""fix() when the provider's daily quota runs out: at the start, during the plain retry, or
during a change. Nothing more is sent after the quota error, nothing is called verified, and
``stopped`` says whether anything had been tested. Fake server on 127.0.0.1, real openai SDK.
"""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest

import counterfix
from counterfix.core.record import CallRecord
from test_rate_limits import GEMINI_DAILY, OK, Server, make

pytest.importorskip("openai")

TRUNCATED = json.dumps(
    {
        **OK,
        "choices": [
            {
                "index": 0,
                "finish_reason": "length",
                "message": {"role": "assistant", "content": "Alabama\nAlaska"},
            }
        ],
    }
).encode()


@pytest.fixture
def server(waits: list[float]) -> Iterator[Server]:
    s = Server()
    yield s
    s.close()


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    from counterfix.core import caller as caller_mod

    seen: list[float] = []
    monkeypatch.setattr(caller_mod.time, "sleep", seen.append)
    return seen


def truncated_record() -> CallRecord:
    return CallRecord(
        messages=[{"role": "user", "content": "List the 50 US states, one per line."}],
        response_text="Alabama\nAlaska",
        finish_reason="length",
        model="m",
        provider="gemini",
        params={"max_tokens": 10},
    )


def run_fix(server: Server, answered: int) -> counterfix.FixResult:
    server.script = [(200, TRUNCATED, "json")] * answered + [(429, GEMINI_DAILY, "json")]
    return counterfix.fix(truncated_record(), judge=False, caller=make(server), max_runs=12)


def test_quota_gone_at_the_start_nothing_is_tested(server: Server) -> None:
    res = run_fix(server, answered=0)
    assert server.count == 1  # the one 429, nothing after it
    assert res.fix is None and res.status != "verified"
    assert res.unreachable and "daily limit" in res.unreachable
    assert res.stopped == "stopped: the model could not be called, so no fix was tested"


@pytest.mark.parametrize("answered", [3, 8], ids=["during-plain-retry", "during-a-change"])
def test_quota_gone_part_way_stops_and_says_the_search_is_incomplete(
    server: Server, answered: int
) -> None:
    res = run_fix(server, answered=answered)
    assert server.count == answered + 1  # every answered run, the 429, and nothing after it
    assert res.fix is None and res.status != "verified"
    attempts = [a for a in (res.retry, *res.attempts) if a is not None]
    assert all(a.status != "verified" for a in attempts)
    assert res.unreachable and "daily limit" in res.unreachable
    assert res.stopped.startswith("stopped: the model could no longer be called")
    assert "no fix was tested" not in res.stopped
    assert "fake-test-key" not in res.stopped + res.unreachable
