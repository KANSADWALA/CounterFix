"""The LiteLLM callback against the real LiteLLM, offline (``mock_response``: no network).

One diagnosis per call (sync, async, streamed), none for a failed call (the user's exception
passes through unchanged), one even if the handler is registered twice, and no key or auth
header on the record. Skipped when LiteLLM is not installed.

LiteLLM keeps every handler it has used in its own lists (``_async_success_callback``,
``success_callback``...): assigning ``litellm.callbacks`` again does not remove an older one.
Each test therefore starts from empty lists (``fresh_litellm``), or a handler from an earlier
test would still be called.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

import counterfix
from counterfix import Config

litellm = pytest.importorskip("litellm")

MESSAGES = [{"role": "user", "content": "Return JSON only with key a."}]
BROKEN = '{"a": 1'  # cut-off JSON: a format break the live checks find


REGISTRIES = ("callbacks", "success_callback", "_async_success_callback", "failure_callback",
              "_async_failure_callback", "input_callback", "_async_input_callback")  # fmt: skip


def fresh_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in REGISTRIES:
        if hasattr(litellm, name):
            monkeypatch.setattr(litellm, name, [])


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    fresh_litellm(monkeypatch)
    got: list[Any] = []
    handler = counterfix.litellm_callback(config=Config(on_diagnosis=lambda r, d: got.append(r)))
    monkeypatch.setattr(litellm, "callbacks", [handler])
    return got


def settle(got: list[Any], expected: int) -> None:
    """LiteLLM may log success on a worker thread: wait for the events, then a little more
    so a duplicate would have arrived too."""
    deadline = time.monotonic() + 5
    while len(got) < expected and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(0.5)


def test_one_diagnosis_per_sync_call(seen: list[Any]) -> None:
    litellm.completion(model="gpt-4o-mini", messages=MESSAGES, mock_response=BROKEN, max_tokens=16)
    settle(seen, 1)
    assert len(seen) == 1
    assert seen[0].provider == "litellm" and seen[0].model == "gpt-4o-mini"
    assert seen[0].response_text == BROKEN and seen[0].max_tokens == 16


def test_one_diagnosis_per_async_call(seen: list[Any]) -> None:
    async def go() -> None:
        await litellm.acompletion(model="gpt-4o-mini", messages=MESSAGES, mock_response=BROKEN)
        deadline = time.monotonic() + 5
        while not seen and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.5)

    asyncio.run(go())
    assert len(seen) == 1


def test_one_diagnosis_per_streamed_call_with_the_whole_answer(seen: list[Any]) -> None:
    stream = litellm.completion(
        model="gpt-4o-mini", messages=MESSAGES, mock_response=BROKEN, stream=True
    )
    text = "".join((c.choices[0].delta.content or "") for c in stream)
    settle(seen, 1)
    assert text == BROKEN and len(seen) == 1
    assert seen[0].response_text == BROKEN  # assembled from the chunks, not the last chunk


def test_one_diagnosis_per_async_streamed_call(seen: list[Any]) -> None:
    async def go() -> None:
        stream = await litellm.acompletion(
            model="gpt-4o-mini", messages=MESSAGES, mock_response=BROKEN, stream=True
        )
        async for _ in stream:
            pass
        deadline = time.monotonic() + 5
        while not seen and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.5)

    asyncio.run(go())
    assert len(seen) == 1


def test_a_failed_call_passes_through_and_is_not_diagnosed(seen: list[Any]) -> None:
    error = litellm.RateLimitError("rate limited", llm_provider="openai", model="gpt-4o-mini")
    with pytest.raises(litellm.RateLimitError):
        litellm.completion(model="gpt-4o-mini", messages=MESSAGES, mock_response=error)
    time.sleep(0.5)
    assert seen == []


def test_registered_twice_still_one_diagnosis(monkeypatch: pytest.MonkeyPatch) -> None:
    fresh_litellm(monkeypatch)
    got: list[Any] = []
    handler = counterfix.litellm_callback(config=Config(on_diagnosis=lambda r, d: got.append(r)))
    monkeypatch.setattr(litellm, "callbacks", [handler, handler])
    monkeypatch.setattr(litellm, "success_callback", [handler])
    litellm.completion(model="gpt-4o-mini", messages=MESSAGES, mock_response="ok")
    settle(got, 1)
    assert len(got) == 1


def test_no_key_or_auth_header_reaches_the_record(seen: list[Any]) -> None:
    litellm.completion(
        model="gpt-4o-mini",
        messages=MESSAGES,
        mock_response=BROKEN,
        api_key="sk-test-not-a-real-key-123",
        extra_headers={"Authorization": "Bearer sk-test-header-456"},
    )
    settle(seen, 1)
    dumped = seen[0].model_dump_json()
    assert "sk-test-not-a-real-key-123" not in dumped and "sk-test-header-456" not in dumped
