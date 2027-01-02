"""The daily check of the default OpenRouter models, against made-up model lists."""

from __future__ import annotations

import io
import json
from typing import Any

import pytest
from bench import check_openrouter_models as check

from counterfix.core.presets import PRESETS

MODEL = PRESETS["openrouter"][2]
GOOD: dict[str, Any] = {
    "id": MODEL,
    "pricing": {"prompt": "0", "completion": "0"},
    "supported_parameters": ["max_tokens", "temperature", "response_format"],
    "architecture": {"output_modalities": ["text"]},
    "context_length": 131072,
    "expiration_date": None,
}


def opener(*entries: Any, others: int = 30) -> Any:
    data = [{"id": f"maker/m{i}", "pricing": {}} for i in range(others)] + list(entries)
    return lambda url, timeout: io.BytesIO(json.dumps({"data": data}).encode())


def test_a_listed_free_model_is_fine(capsys: pytest.CaptureFixture[str]) -> None:
    assert check.main(opener(GOOD), wait=0) == 0
    assert f"ok: {MODEL}" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("change", "says"),
    [
        ({"id": "maker/other"}, "no longer listed"),
        ({"pricing": {"prompt": "0.0000001", "completion": "0"}}, "is not free"),
        ({"pricing": {"prompt": "0", "completion": "0.1"}}, "is not free"),
        ({"pricing": {"prompt": "0", "completion": "0", "request": "0.1"}}, "is not free"),
        ({"pricing": {}}, "is not free"),
        ({"supported_parameters": ["max_tokens", "temperature"]}, "response_format"),
        ({"architecture": {"output_modalities": ["image"]}}, "does not answer in text"),
        ({"context_length": 4096}, "4096 tokens"),
        ({"expiration_date": "2027-02-01"}, "removed on 2027-02-01"),
    ],
)
def test_a_real_problem_fails(
    change: dict[str, Any], says: str, capsys: pytest.CaptureFixture[str]
) -> None:
    spare = {**GOOD, "id": "maker/spare:free"}
    assert check.main(opener({**GOOD, **change}, spare), wait=0) == 1
    out = capsys.readouterr().out
    assert "::error::" in out and says in out
    assert "free models that would do:" in out and "maker/spare:free" in out


def test_an_outage_is_a_warning_not_a_removed_model(capsys: pytest.CaptureFixture[str]) -> None:
    tries = []

    def down(url: str, timeout: float) -> Any:
        tries.append(url)
        raise TimeoutError("no answer")

    for broken in (down, opener(others=0), lambda url, timeout: io.BytesIO(b"<html>")):
        assert check.main(broken, wait=0) == 0
        out = capsys.readouterr().out
        assert "::warning::" in out and "::error::" not in out
    assert len(tries) == 4


def test_a_short_outage_is_retried() -> None:
    answers = [TimeoutError("no answer"), None]

    def flaky(url: str, timeout: float) -> Any:
        problem = answers.pop(0)
        if problem:
            raise problem
        return opener(GOOD)(url, timeout)

    assert MODEL in check.fetch(flaky, wait=0)
