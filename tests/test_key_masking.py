"""A key a server echoes in an error must not reach counterfix's own messages, results,
reports or logs: the whole key, a key cut short, or a long run of it. Key formats as the
providers issue them (made up here, and split in the source so that no line looks like a
real key to a secret scanner). Exceptions raised by the SDK itself, and the SDK
exception kept as ``__cause__``, are the SDK's and are left as they are (SECURITY.md)."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Sequence
from typing import Any

import pytest

from counterfix.core.caller import DailyLimitError, OpenAICompatibleCaller, RateLimitedCaller
from counterfix.core.config import Config
from counterfix.core.detector import SkipCheck, run_detectors
from counterfix.core.presets import redact
from counterfix.core.record import CallRecord, Message
from counterfix.core.types import FailureType

ECHO_MIN = 12  # counterfix.core.presets.ECHO_MIN: a run this long of a key is masked

KEYS = {
    "GROQ_API_KEY": "gsk_" + "Ab3dEf6hIj9kLm2nOp5qRs8tUv1wXy4zAb7dEf0hIj3kLm6nOp9q",
    "GEMINI_API_KEY": "AIza" + "SyA-1b2C3d4E5f_6G7h8I9j0K-LmNoPqRsT",
    "OPENAI_API_KEY": "sk-proj-" + "Zz9_Yy8-Xx7Ww6Vv5Uu4Tt3Ss2Rr1Qq0Pp9Oo8Nn7Mm6Ll5",
    "OPENROUTER_API_KEY": "sk-or-v1-" + "0123456789abcdef" * 4,
    "ANTHROPIC_API_KEY": "sk-ant-api03-" + "aBcDeFgHiJkLmNoPqRsTuVwXyZ_-" * 3,
}


@pytest.fixture(autouse=True)
def keys(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, str]]:
    for name, value in KEYS.items():
        monkeypatch.setenv(name, value)
    yield KEYS


def leaks(text: str) -> list[str]:
    """Every key with a run of ECHO_MIN or more of its characters still in ``text``."""
    found = []
    for name, value in KEYS.items():
        parts = {value[i : i + ECHO_MIN] for i in range(len(value) - ECHO_MIN + 1)}
        if any(p in text for p in parts):
            found.append(name)
    return found


@pytest.mark.parametrize("name", list(KEYS))
def test_every_key_format_is_masked_whole_and_in_part(name: str) -> None:
    key = KEYS[name]
    cut = len(key) // 2
    changed = key[:cut] + ("X" if key[cut] != "X" else "Y") + key[cut + 1 :]
    for echo in (
        f"Invalid API key: {key}",  # whole
        f'{{"error": {{"message": "bad key {key}"}}}}',  # inside JSON text
        f"key={key[:-3]}",  # cut short at the end
        f"key=...{key[5:]}",  # cut short at the start
        f"key {changed} rejected",  # one character changed
        f"{key}{key}",  # twice, run together
    ):
        masked = redact(echo)
        assert not leaks(masked) and f"<{name}>" in masked, echo


def test_a_provider_style_short_preview_is_left_and_short_values_are_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = KEYS["GROQ_API_KEY"]
    preview = f"Invalid API Key {key[:8]}...{key[-4:]}"  # how providers print a key
    assert redact(preview) == preview  # 12 characters of 56, never ECHO_MIN in a row
    monkeypatch.setenv("GROQ_API_KEY", "short")
    assert redact("short text") == "short text"  # values under 8 characters are not masked


def test_a_key_passed_in_code_is_not_known_to_redact() -> None:
    other = "gsk_" + "NotInTheEnvironment000000000000000000000000000000000000"
    assert redact(f"bad key {other}") == f"bad key {other}"  # documented in SECURITY.md


class Gemini429(Exception):
    status_code = 429

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.body = {
            "error": {
                "code": 429,
                "message": message,
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
                        ],
                    }
                ],
            }
        }


class Raising:
    name = "fake:model"

    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def complete(self, messages: Sequence[Message | dict[str, Any]], **params: Any) -> CallRecord:
        raise self.exc


@pytest.mark.parametrize("at", [0, 150, 175, 180])
def test_daily_limit_message_is_masked_before_the_cut_and_keeps_the_cause(at: int) -> None:
    key = KEYS["GEMINI_API_KEY"]
    message = "q" * at + f" key {key} quota exceeded"
    original = Gemini429(message)
    caller = RateLimitedCaller(Raising(original), 0)
    with pytest.raises(DailyLimitError) as info:
        caller.complete([Message(role="user", content="hi")])
    text = str(info.value)
    assert not leaks(text)
    assert info.value.__cause__ is original  # the SDK's exception, unchanged
    assert key in str(info.value.__cause__)  # which is why SECURITY.md says so
    with pytest.raises(DailyLimitError) as again:  # later calls: the same masked message
        caller.complete([Message(role="user", content="hi")])
    assert str(again.value) == text and again.value.__cause__ is None


def test_a_partial_key_in_a_daily_limit_message_is_masked() -> None:
    key = KEYS["GROQ_API_KEY"]
    exc = Gemini429(f"Rate limit reached on tokens per day (TPD) for key {key[:30]}")
    with pytest.raises(DailyLimitError) as info:
        RateLimitedCaller(Raising(exc), 0).complete([Message(role="user", content="hi")])
    assert not leaks(str(info.value))


class Echoing:
    """A detector whose model calls fail with the key in the error text."""

    covers = (FailureType.PROMPT_FRAGILITY,)

    def __init__(self, name: str, exc: Exception) -> None:
        self.name, self.exc = name, exc

    def check(self, record: CallRecord, config: Config) -> list[Any]:
        raise self.exc


def test_detector_skips_errors_and_logs_are_masked(caplog: pytest.LogCaptureFixture) -> None:
    key = KEYS["OPENAI_API_KEY"]
    record = CallRecord(messages=[Message(role="user", content="hi")], response_text="ok")
    with caplog.at_level(logging.WARNING, logger="counterfix"):
        diagnosis = run_detectors(
            record,
            [
                Echoing("skip", SkipCheck(f"could not re-ask the model: bad key {key}")),
                Echoing("boom", RuntimeError(f"401 Incorrect API key {key[:-2]}")),
            ],
            Config(),
        )
    assert not leaks(diagnosis.model_dump_json()) and not leaks(caplog.text)
    assert "<OPENAI_API_KEY>" in diagnosis.skipped["skip"] + diagnosis.errors["boom"]


def test_evaluate_records_and_their_saved_file_are_masked(tmp_path: Any) -> None:
    from counterfix.evals.runner import evaluate

    key = KEYS["GROQ_API_KEY"]
    rows = [{"id": "q1", "question": "Capital of France?", "answer": "Paris"}]
    result = evaluate(rows, model=Raising(RuntimeError(f"500 upstream said key={key}")))
    path = result.save(tmp_path / "result.json")
    assert not leaks(path.read_text(encoding="utf-8")) and not leaks(result.text())
    assert not leaks(json.dumps(result.model_dump(mode="json"), default=str))


def test_speed_fix_attempt_errors_are_masked() -> None:
    from counterfix.runtime.perf import speed_fix

    key = KEYS["GEMINI_API_KEY"]
    record = CallRecord(
        provider="x",
        model="slow",
        messages=[Message(role="user", content="Explain tides.")],
        response_text="Tides are...",
        finish_reason="stop",
        latency_ms=8000,
    )
    result = speed_fix(record, 3000, caller=Raising(RuntimeError(f"bad key {key}")), max_runs=4)
    assert not leaks(result.model_dump_json())
    tried = [result.retry, *result.attempts]
    assert any("<GEMINI_API_KEY>" in e for a in tried if a is not None for e in a.errors)


def test_the_openai_caller_path_masks_an_echoed_key_in_fix_results() -> None:
    """End to end through the real OpenAI SDK against a fake server that echoes the key in
    a 500: fix() keeps the attempt's error, masked."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    openai = pytest.importorskip("openai")
    from counterfix import fix

    key = KEYS["GROQ_API_KEY"]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"error": {"message": f"upstream rejected key {key}"}}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        client = openai.OpenAI(
            base_url=f"http://127.0.0.1:{httpd.server_address[1]}/v1",
            api_key="test-key-not-real",
            max_retries=0,
        )
        caller = OpenAICompatibleCaller(client, "m")
        record = CallRecord(
            messages=[Message(role="user", content="Say hi.")],
            response_text="Say",
            finish_reason="length",
            params={"max_tokens": 1},
        )
        result = fix(record, caller=RateLimitedCaller(caller, 0), judge=False, max_runs=4)
    finally:
        httpd.shutdown()
        httpd.server_close()
    dumped = result.model_dump_json()
    assert not leaks(dumped) and not leaks(result.text() if hasattr(result, "text") else "")
    assert "<GROQ_API_KEY>" in dumped
