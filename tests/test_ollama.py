"""Ollama as the target model, offline: a fake of Ollama's OpenAI-compatible endpoint on
127.0.0.1, the real openai SDK, and counterfix's ``ollama`` preset pointed at the fake.

Shapes follow Ollama's /v1 layer: ``system_fingerprint: fp_ollama``, finish_reason
``length`` at max_tokens, SSE chunks ending in ``[DONE]``, and errors as
``{"error": {"message", "type"}}`` (404 ``not_found_error`` for a model that was never
pulled, 500 ``api_error`` when the runner dies). No model is downloaded and nothing leaves
127.0.0.1.
"""

from __future__ import annotations

import json
import socket
import threading
import time
import types
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

import counterfix
from counterfix.core import caller as caller_mod, presets
from counterfix.core.caller import RateLimitedCaller
from counterfix.integrations.openai_compat import provider_from_url

openai = pytest.importorskip("openai")

STATES = "\n".join(f"State {i}" for i in range(1, 51))
ASK = [{"role": "user", "content": "List all 50 US states, one per line."}]


def completion(model: str, text: str, finish: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "system_fingerprint": "fp_ollama",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 40, "total_tokens": 60},
    }


class FakeOllama:
    """Model names pick the behaviour: ``qwen2.5:3b`` answers in full only with
    max_tokens >= 200 (else it stops at "length"), ``never-pulled`` is a 404, ``runner-dies``
    a 500, ``slow`` sleeps ``delay`` seconds."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.delay = 0.0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def _send(self, status: int, body: bytes, kind: str = "application/json") -> None:
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", kind)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except ConnectionError:  # broken pipe, reset, or aborted (Windows: 10053)
                    pass  # the client timed out and left: expected in the timeout tests

            def do_GET(self) -> None:
                outer.requests.append({"method": "GET", "path": self.path})
                models = [{"id": "qwen2.5:3b", "object": "model", "owned_by": "library"}]
                self._send(200, json.dumps({"object": "list", "data": models}).encode())

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(
                    {"method": "POST", "body": body, "auth": self.headers.get("Authorization"),
                     "encoding": self.headers.get("Accept-Encoding")}
                )  # fmt: skip
                model = body.get("model")
                if model == "never-pulled":
                    err = {"message": f'model "{model}" not found, try pulling it first',
                           "type": "not_found_error", "param": None, "code": None}  # fmt: skip
                    return self._send(404, json.dumps({"error": err}).encode())
                if model == "runner-dies":
                    err = {"message": "llama runner process has terminated: exit status 2",
                           "type": "api_error", "param": None, "code": None}  # fmt: skip
                    return self._send(500, json.dumps({"error": err}).encode())
                if model == "slow":
                    time.sleep(outer.delay)
                limit = body.get("max_tokens") or 10_000
                text, finish = (STATES, "stop") if limit >= 200 else (STATES[:60], "length")
                if body.get("stream"):
                    return self._stream(model, text, finish)
                return self._send(200, json.dumps(completion(model, text, finish)).encode())

            def _stream(self, model: str, text: str, finish: str) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                pieces = [text[i : i + 20] for i in range(0, len(text), 20)]
                for i, piece in enumerate(pieces):
                    last = i == len(pieces) - 1
                    chunk = {
                        "id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0,
                        "model": model, "system_fingerprint": "fp_ollama",
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": piece},
                                     "finish_reason": finish if last else None}],
                    }  # fmt: skip
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @property
    def posts(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["method"] == "POST"]

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def ollama(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeOllama]:
    """The fake, with the ``ollama`` preset pointed at it (as test_bench_harness does)."""
    fake = FakeOllama()
    monkeypatch.setitem(presets.PRESETS, "ollama", (fake.url, None, "qwen2.5:3b"))
    yield fake
    fake.close()


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record RateLimitedCaller's waits. Only caller.py's view of ``time`` is replaced: the
    SDK's own retry sleeps and the fake server's delays stay real."""
    seen: list[float] = []
    fake_time = types.SimpleNamespace(
        sleep=seen.append, monotonic=time.monotonic, perf_counter=time.perf_counter
    )
    monkeypatch.setattr(caller_mod, "time", fake_time)
    return seen


# --- the preset -------------------------------------------------------------------


def test_the_real_preset_is_local_keyless_and_unpaced(monkeypatch: pytest.MonkeyPatch) -> None:
    base, key_var, model = presets.PRESETS["ollama"]
    assert base == "http://localhost:11434/v1" and key_var is None and model == "qwen2.5:3b"
    assert presets.rpm_for("ollama:qwen2.5:3b") == 0.0  # local: no pacing
    assert provider_from_url(base) == "ollama"
    assert provider_from_url("http://127.0.0.1:11434/v1") == "ollama"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = presets.make_client("ollama")  # no key needed, nothing is sent
    assert str(client.base_url).startswith("http://localhost:11434/v1")
    assert client.api_key == "ollama"
    assert dict(client._custom_headers).get("Accept-Encoding") == "gzip, deflate"


def test_preset_client_sends_no_real_key_and_lists_the_model(ollama: FakeOllama) -> None:
    client = presets.make_client("ollama")
    assert [m.id for m in client.models.list()] == ["qwen2.5:3b"]
    record = presets.make_caller("ollama:qwen2.5:3b").complete(ASK, max_tokens=512)
    assert record.response_text == STATES and record.finish_reason == "stop"
    assert record.provider == "ollama" and record.model == "qwen2.5:3b"
    assert ollama.posts[0]["auth"] == "Bearer ollama"
    assert ollama.posts[0]["encoding"] == "gzip, deflate"


# --- guard(): sync, async, streamed --------------------------------------------------


def test_guard_clean_call_and_truncation(ollama: FakeOllama) -> None:
    g = counterfix.guard(presets.make_client("ollama"))
    ok = g.chat.completions.create(model="qwen2.5:3b", messages=ASK, max_tokens=512)
    d_ok = counterfix.get_diagnosis(ok)
    assert d_ok is not None and d_ok.ok and ok.choices[0].finish_reason == "stop"
    cut = g.chat.completions.create(model="qwen2.5:3b", messages=ASK, max_tokens=40)
    d_cut = counterfix.get_diagnosis(cut)
    assert d_cut is not None and d_cut.top is not None and d_cut.top.failure_type.value == "F1"
    assert len(ollama.posts) == 2  # one request per call: diagnosing sends nothing


def test_guard_async_client(ollama: FakeOllama) -> None:
    import asyncio

    async def go() -> Any:
        client = openai.AsyncOpenAI(base_url=ollama.url, api_key="ollama", max_retries=0)
        g = counterfix.guard(client)
        r = await g.chat.completions.create(model="qwen2.5:3b", messages=ASK, max_tokens=40)
        await client.close()
        return r

    r = asyncio.run(go())
    d = counterfix.get_diagnosis(r)
    assert d is not None and d.top is not None and d.top.failure_type.value == "F1"
    assert len(ollama.posts) == 1


def test_guard_streamed_truncation(ollama: FakeOllama) -> None:
    g = counterfix.guard(presets.make_client("ollama"))
    stream = g.chat.completions.create(model="qwen2.5:3b", messages=ASK, max_tokens=40, stream=True)
    text = "".join((c.choices[0].delta.content or "") for c in stream if c.choices)
    assert text == STATES[:60]
    d = stream.diagnosis
    assert d is not None and d.top is not None and d.top.failure_type.value == "F1"


# --- fix() ------------------------------------------------------------------------


def test_fix_verifies_raising_max_tokens_within_the_budget(ollama: FakeOllama) -> None:
    g = counterfix.guard(presets.make_client("ollama"))
    cut = g.chat.completions.create(model="qwen2.5:3b", messages=ASK, max_tokens=40)
    before = len(ollama.posts)
    caller = RateLimitedCaller(presets.make_caller("ollama:qwen2.5:3b"), 0)
    res = counterfix.fix(cut, judge=False, caller=caller, max_runs=12)
    sent = len(ollama.posts) - before
    assert res.status == "verified" and res.fix is not None
    assert res.fix.name.startswith("raise_max_tokens")
    assert res.retry is not None and res.retry.passed == 0  # the plain retry never passes
    assert sent == res.calls <= 12  # every re-run counted, none hidden, budget kept


def test_fix_never_verifies_when_nothing_changes(ollama: FakeOllama) -> None:
    """A model whose answers stay cut whatever max_tokens says: no change may be verified."""
    record = counterfix.CallRecord(
        messages=ASK, response_text=STATES[:60], finish_reason="length",
        model="slow", provider="ollama", params={"max_tokens": 40},
    )  # fmt: skip

    class Ignores:  # a caller whose answers stay cut whatever max_tokens says
        name, model, provider = "ignores", "slow", "ollama"

        def complete(self, messages: Any, **params: Any) -> Any:
            return presets.make_caller("ollama:slow").complete(messages, max_tokens=40)

    res = counterfix.fix(record, judge=False, caller=Ignores(), max_runs=12)
    assert res.status != "verified" and res.fix is None
    assert len(ollama.posts) == res.calls <= 12


# --- errors -----------------------------------------------------------------------


def test_a_model_never_pulled_passes_through_and_is_not_retried(ollama: FakeOllama) -> None:
    g = counterfix.guard(presets.make_client("ollama"))
    with pytest.raises(openai.NotFoundError) as caught:
        g.chat.completions.create(model="never-pulled", messages=ASK, max_tokens=20)
    assert "try pulling it first" in str(caught.value.body)
    assert len(ollama.posts) == 1  # 404: neither the SDK nor counterfix retries


def test_fix_on_a_model_never_pulled_stops_untested(ollama: FakeOllama, waits: list[float]) -> None:
    record = counterfix.CallRecord(
        messages=ASK, response_text=STATES[:60], finish_reason="length",
        model="never-pulled", provider="ollama", params={"max_tokens": 40},
    )  # fmt: skip
    caller = RateLimitedCaller(presets.make_caller("ollama:never-pulled"), 0)
    res = counterfix.fix(record, judge=False, caller=caller, max_runs=12)
    assert res.fix is None and res.status != "verified"
    assert res.unreachable and "NotFoundError" in res.unreachable
    assert res.stopped == "stopped: the model could not be called, so no fix was tested"
    assert len(ollama.posts) == 1 and waits == []


def test_a_dying_runner_is_retried_a_bounded_number_of_times(
    ollama: FakeOllama, waits: list[float]
) -> None:
    caller = RateLimitedCaller(presets.make_caller("ollama:runner-dies"), 0)
    with pytest.raises(openai.InternalServerError):
        caller.complete(ASK, max_tokens=20)
    # counterfix: 1 try + 2 retries; the preset SDK client: 1 retry of each -> at most 6
    assert len(ollama.posts) == 6
    assert waits == pytest.approx([5.0, 10.0], abs=0.1)


def test_ollama_not_running_fails_fast_and_bounded(
    monkeypatch: pytest.MonkeyPatch, waits: list[float]
) -> None:
    with socket.socket() as s:  # a port nobody listens on
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setitem(presets.PRESETS, "ollama", (f"http://127.0.0.1:{port}/v1", None, "m"))
    caller = RateLimitedCaller(presets.make_caller("ollama:m"), 0)
    with pytest.raises(openai.APIConnectionError):
        caller.complete(ASK, max_tokens=20)
    assert waits == pytest.approx([5.0, 10.0], abs=0.1)  # two short retries, then raised


def test_a_slow_model_times_out_and_is_not_retried_by_counterfix(
    ollama: FakeOllama, waits: list[float]
) -> None:
    ollama.delay = 1.5
    caller = RateLimitedCaller(presets.make_caller("ollama:slow", timeout=0.5), 0)
    with pytest.raises(openai.APITimeoutError):
        caller.complete(ASK, max_tokens=20)
    assert len(ollama.posts) == 2  # the SDK's one retry; counterfix adds none
    assert waits == []


@pytest.mark.parametrize("error", [BrokenPipeError, ConnectionResetError, ConnectionAbortedError])
def test_the_fake_drops_a_reply_to_a_client_that_left(
    ollama: FakeOllama, error: type[ConnectionError]
) -> None:
    """A client that timed out has closed its socket, so the fake's reply cannot be
    written. On Windows that is ConnectionAbortedError (WinError 10053), which the
    server used to print as "Exception occurred during processing of request"."""

    class Gone:
        def write(self, data: bytes) -> int:
            raise error("the client left")

        def flush(self) -> None:
            pass

    handler: Any = object.__new__(ollama.httpd.RequestHandlerClass)
    handler.request_version, handler.command = "HTTP/1.1", "POST"
    handler.requestline = "POST /v1/chat/completions HTTP/1.1"
    handler.wfile = Gone()
    handler._send(200, b"{}")  # dropped quietly, nothing raised


def test_the_fake_still_raises_other_write_errors(ollama: FakeOllama) -> None:
    class Broken:
        def write(self, data: bytes) -> int:
            raise OSError("disk on fire")

        def flush(self) -> None:
            pass

    handler: Any = object.__new__(ollama.httpd.RequestHandlerClass)
    handler.request_version, handler.command = "HTTP/1.1", "POST"
    handler.requestline = "POST /v1/chat/completions HTTP/1.1"
    handler.wfile = Broken()
    with pytest.raises(OSError, match="disk on fire"):
        handler._send(200, b"{}")


def test_ollama_host_moves_discovery_but_not_the_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Known gap, kept visible: ``counterfix setup`` and judge auto-detection look for models
    at OLLAMA_HOST, but the ``ollama:`` preset always calls localhost:11434. For another host,
    use the spec ``MODEL@http://HOST:11434/v1`` (documented in docs/providers.md)."""
    from counterfix.judges import auto

    seen: list[str] = []

    def fake_urlopen(url: str, timeout: float) -> Any:
        seen.append(url)
        raise OSError("nothing listening")

    monkeypatch.setenv("OLLAMA_HOST", "http://gpu-box:11434")
    monkeypatch.setattr(auto.urllib.request, "urlopen", fake_urlopen)
    assert auto.ollama_models() == [] and seen == ["http://gpu-box:11434/api/tags"]
    assert str(presets.make_client("ollama").base_url).startswith("http://localhost:11434/v1")
