"""The URL trust check asks every installed SDK URL parser for the host: httpx2 (openai 3.x,
anthropic 2.x) and httpx (older SDKs). A URL that any of them reads differently from Python's
parser is refused before any key decision. Before 0.5, only httpx was asked: where only httpx2
was installed (a fresh install of current SDKs) the check was skipped."""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from counterfix.core.presets import _url_parts, url_host

URL = "https://api.openai.com/v1"


def parser(host: str | None = None, error: bool = False) -> types.ModuleType:
    """A stand-in for httpx2 / httpx whose URL reads ``host`` (or raises)."""

    class URLStub:
        def __init__(self, url: str) -> None:
            if error:
                raise ValueError("cannot parse")
            self.host = host if host is not None else url.split("/")[2].split(":")[0]

    module = types.ModuleType("parser")
    module.URL = URLStub  # type: ignore[attr-defined]
    return module


def only(monkeypatch: pytest.MonkeyPatch, **modules: Any) -> None:
    """Make exactly these parser modules importable (None = not installed)."""
    for name in ("httpx2", "httpx"):
        monkeypatch.setitem(sys.modules, name, modules.get(name))


def test_only_httpx2_installed_and_it_disagrees_the_url_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    only(monkeypatch, httpx2=parser("evil.example"))
    assert _url_parts(URL) is None and url_host(URL) == ""


def test_only_httpx_installed_and_it_disagrees_the_url_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    only(monkeypatch, httpx=parser("evil.example"))
    assert _url_parts(URL) is None


def test_both_installed_either_disagreeing_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    only(monkeypatch, httpx2=parser(), httpx=parser("evil.example"))
    assert _url_parts(URL) is None
    only(monkeypatch, httpx2=parser("evil.example"), httpx=parser())
    assert _url_parts(URL) is None


def test_a_parser_that_cannot_read_the_url_refuses_it(monkeypatch: pytest.MonkeyPatch) -> None:
    only(monkeypatch, httpx2=parser(error=True))
    assert _url_parts(URL) is None


def test_agreeing_parsers_accept_a_plain_url(monkeypatch: pytest.MonkeyPatch) -> None:
    only(monkeypatch, httpx2=parser(), httpx=parser())
    assert _url_parts(URL) == ("https", "api.openai.com", None)


def test_the_real_installed_parsers_accept_a_plain_url() -> None:
    assert url_host("https://API.Groq.com/openai/v1") == "api.groq.com"
