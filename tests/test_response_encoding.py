"""Compressed responses on the clients counterfix builds (Stage C Phase 1 regression).

openai >= 3 (and anthropic >= 2) use httpx2, which offers ``br`` whenever any brotli is
installed but needs brotli >= 1.2 to decode it: with brotli 1.1.0 every brotli reply failed with
``TypeError: process() takes no keyword arguments``. counterfix now asks for gzip/deflate only on
the clients it builds. Every test runs against a fake server on 127.0.0.1; none needs a key.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest

from _fake_encodings import TEXT, EncodingServer, real_brotli_is_old, simulate_old_brotli
from counterfix._internal.encoding import ACCEPT_ENCODING, with_accept_encoding
from counterfix.core import presets

openai = pytest.importorskip("openai")
MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.fixture
def server() -> Iterator[EncodingServer]:
    s = EncodingServer()
    yield s
    s.close()


@pytest.fixture
def preset(server: EncodingServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> str:
    """A preset pointed at the fake server, with no key variable. The working folder is an
    empty temporary one, because caller_for loads ./.env: a real .env is never read."""
    monkeypatch.setitem(presets.PRESETS, "groq", (server.url + "/v1", None, "m"))
    monkeypatch.chdir(tmp_path)
    return "groq"


def _chat(client: Any, **kw: Any) -> str:
    return str(client.chat.completions.create(model="m", messages=MESSAGES, **kw)
               .choices[0].message.content)  # fmt: skip


def _uses_httpx2(client: Any) -> bool:
    """Whether this SDK client sends through httpx2 (openai >= 3, anthropic >= 2) rather than
    httpx (anthropic < 2). Checked on the client's own HTTP client, not on module names."""
    try:
        import httpx2
    except ImportError:
        return False
    return isinstance(client._client, httpx2.Client)


# --- the helper -----------------------------------------------------------------------


def test_with_accept_encoding_adds_gzip_deflate_and_keeps_a_callers_choice() -> None:
    assert ACCEPT_ENCODING == "gzip, deflate"
    assert with_accept_encoding() == {"Accept-Encoding": "gzip, deflate"}
    both = {"X-Team": "t", "Accept-Encoding": "gzip, deflate"}
    assert with_accept_encoding({"X-Team": "t"}) == both
    for theirs in ({"accept-encoding": "identity"}, {"ACCEPT-ENCODING": "br"}):
        assert with_accept_encoding(theirs) == theirs  # any letter case: kept, not doubled
    original = {"X-Team": "t"}
    with_accept_encoding(original)
    assert original == {"X-Team": "t"}  # never changed in place


# --- the Phase 1 failure: old behaviour fails, counterfix's clients do not ---------------


def test_old_brotli_breaks_the_sdk_default_but_not_counterfix_clients(
    server: EncodingServer, preset: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.br = simulate_old_brotli(monkeypatch)
    sdk_default = openai.OpenAI(base_url=server.url + "/v1", api_key="k", max_retries=0)
    with pytest.raises(TypeError, match="process"):  # what Phase 1 run-1 hit on all 30 cases
        _chat(sdk_default)
    assert "br" in (server.last_accept_encoding or "")
    assert _chat(presets.make_client(preset, max_retries=0)) == TEXT  # the fix
    assert server.last_accept_encoding == "gzip, deflate"


def test_the_installed_brotli_as_it_is(server: EncodingServer, preset: str) -> None:
    """No simulation: the brotli actually installed (1.1.0 in the cuda env reproduces the exact
    Phase 1 message; none in r2-full; 1.2+ elsewhere)."""
    pytest.importorskip("httpx2")
    old = real_brotli_is_old()
    if old is None:
        pytest.skip("brotli is not installed: httpx2 never offers br here")
    import brotli

    server.br = brotli.compress
    sdk_default = openai.OpenAI(base_url=server.url + "/v1", api_key="k", max_retries=0)
    if old:
        with pytest.raises(TypeError, match=r"^process\(\) takes no keyword arguments$"):
            _chat(sdk_default)
    else:
        assert _chat(sdk_default) == TEXT
    assert _chat(presets.make_client(preset, max_retries=0)) == TEXT
    assert server.last_accept_encoding == "gzip, deflate"


# --- every client counterfix builds, every encoding it asks for ------------------------


def _builders(
    server: EncodingServer, preset: str, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    from counterfix.core.caller import AnthropicCaller, OpenAICompatibleCaller

    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-test-key")  # fake; the server ignores it
    monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)  # MODEL@http: no key, no warning
    out: dict[str, Any] = {
        "make_client": lambda: presets.make_caller(f"{preset}:m"),
        "MODEL@http spec": lambda: presets.caller_for(f"m@{server.url}/v1"),
        "sync twin of AsyncOpenAI": lambda: OpenAICompatibleCaller(
            openai.AsyncOpenAI(base_url=server.url + "/v1", api_key="k", max_retries=0), "m"
        ),
    }
    if _has("anthropic"):
        import anthropic

        out["anthropic:MODEL spec"] = lambda: presets.caller_for("anthropic:m")
        out["sync twin of AsyncAnthropic"] = lambda: AnthropicCaller(
            anthropic.AsyncAnthropic(base_url=server.url, api_key="k", max_retries=0), "m"
        )
    return out


def _has(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is not None


@pytest.mark.parametrize("coding", ["honour", "identity", "gzip", "deflate"])
def test_every_counterfix_client_decodes_what_it_asks_for(
    server: EncodingServer, preset: str, monkeypatch: pytest.MonkeyPatch, coding: str
) -> None:
    server.br = simulate_old_brotli(monkeypatch)  # the worst case: an old brotli installed
    server.mode = coding
    for name, build in _builders(server, preset, monkeypatch).items():
        record = build().complete(MESSAGES)
        assert record.response_text == TEXT, name
        assert server.last_accept_encoding == "gzip, deflate", name


def test_streaming_sync_async_and_with_options_keep_the_header(
    server: EncodingServer, preset: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.br = simulate_old_brotli(monkeypatch)
    client = presets.make_client(preset, max_retries=0)
    chunks = client.chat.completions.create(model="m", messages=MESSAGES, stream=True)
    assert "".join(c.choices[0].delta.content or "" for c in chunks) == TEXT
    assert server.last_accept_encoding == "gzip, deflate"
    assert _chat(client.with_options(timeout=5)) == TEXT
    assert server.last_accept_encoding == "gzip, deflate"
    # a user's async client, old behaviour: fails; counterfix's sync twin of it: works
    user_async = openai.AsyncOpenAI(base_url=server.url + "/v1", api_key="k", max_retries=0)

    async def call() -> Any:
        return await user_async.chat.completions.create(model="m", messages=MESSAGES)

    with pytest.raises(TypeError, match="process"):
        asyncio.run(call())
    from counterfix.core.caller import OpenAICompatibleCaller

    assert OpenAICompatibleCaller(user_async, "m").complete(MESSAGES).response_text == TEXT
    assert server.last_accept_encoding == "gzip, deflate"


def test_anthropic_paths(
    server: EncodingServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    anthropic = pytest.importorskip("anthropic")
    server.br = simulate_old_brotli(monkeypatch)
    sdk_default = anthropic.Anthropic(base_url=server.url, api_key="k", max_retries=0)

    def msg(c: Any) -> str:
        return str(c.messages.create(model="m", max_tokens=5, messages=MESSAGES).content[0].text)

    if _uses_httpx2(sdk_default):  # anthropic >= 2: affected like openai (wrapped by the SDK)
        with pytest.raises(Exception) as caught:
            msg(sdk_default)
        chain, exc = [], caught.value
        while exc is not None:
            chain.append(exc)
            exc = exc.__cause__ or exc.__context__
        assert any(isinstance(e, TypeError) and "process" in str(e) for e in chain)
    elif _has("brotli"):  # anthropic < 2 uses httpx: its decoder takes no keywords, not affected
        import brotli

        server.br = brotli.compress  # real brotli: the httpx decoder is the real one
        assert msg(sdk_default) == TEXT
        server.br = simulate_old_brotli(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-test-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
    monkeypatch.chdir(tmp_path)  # caller_for loads ./.env: never the real one
    assert presets.caller_for("anthropic:m").complete(MESSAGES).response_text == TEXT
    assert server.last_accept_encoding == "gzip, deflate"


# --- what the fix does not change ------------------------------------------------------


def test_a_callers_own_encoding_and_headers_are_kept_on_the_sync_twin(
    server: EncodingServer,
) -> None:
    from counterfix.core.caller import OpenAICompatibleCaller

    user_async = openai.AsyncOpenAI(
        base_url=server.url + "/v1",
        api_key="k",
        max_retries=0,
        default_headers={"Accept-Encoding": "identity", "X-Team": "t"},
    )
    assert OpenAICompatibleCaller(user_async, "m").complete(MESSAGES).response_text == TEXT
    assert server.requests[-1]["accept-encoding"] == "identity"
    assert server.requests[-1]["x-team"] == "t"


def test_a_caller_supplied_sync_client_is_used_unchanged(server: EncodingServer) -> None:
    from counterfix.core.caller import OpenAICompatibleCaller

    user = openai.OpenAI(base_url=server.url + "/v1", api_key="k", max_retries=0)
    before = dict(user._custom_headers)
    caller = OpenAICompatibleCaller(user, "m")
    assert caller.client is user and dict(user._custom_headers) == before
    assert caller.complete(MESSAGES).response_text == TEXT
    # the user's client sends its own SDK's default offer: counterfix did not change it
    assert server.last_accept_encoding == _sdk_default_offer()


def _sdk_default_offer() -> str:
    try:
        from httpx2._client import ACCEPT_ENCODING as offer
    except ImportError:  # pragma: no cover - an SDK on httpx
        from httpx._client import ACCEPT_ENCODING as offer  # type: ignore[attr-defined,no-redef]
    return str(offer)


def test_preset_clients_still_do_not_follow_redirects(server: EncodingServer, preset: str) -> None:
    server.redirect = True
    with pytest.raises(openai.APIStatusError):
        _chat(presets.make_client(preset, max_retries=0))
    assert len(server.requests) == 1  # the 307 was not followed


def test_limitation_a_server_that_ignores_the_header_can_still_send_brotli(
    server: EncodingServer, preset: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Documented, not fixed: Accept-Encoding is a request. A server that sends brotli although
    the client asked for gzip/deflate still fails with an old brotli (brotli >= 1.2 fixes it)."""
    server.br = simulate_old_brotli(monkeypatch)
    server.mode = "br"
    with pytest.raises(TypeError, match="process"):
        _chat(presets.make_client(preset, max_retries=0))
    assert server.last_accept_encoding == "gzip, deflate"
