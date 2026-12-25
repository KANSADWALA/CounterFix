"""The open issues found in 0.5.4 (2026-12-25): schema references that leave the process,
the refusal check's cost on long answers, sentences without capitals, JSON mode without an
object."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

import counterfix
from counterfix.core.record import CallRecord, Message
from counterfix.core.types import FailureType
from counterfix.detect.instructions.reading import sentences
from counterfix.detect.refusal import RefusalDetector
from counterfix.evals.metrics import get_metric
from counterfix.integrations.eval_results import _assertion_check

LOCAL = {
    "type": "object",
    "properties": {"a": {"$ref": "#/$defs/n"}},
    "$defs": {"n": {"type": "integer"}},
}


@pytest.fixture
def server() -> Iterator[tuple[str, list[str]]]:
    hits: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"const": "internal-value"}')

        def log_message(self, *args: Any) -> None: ...

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/internal", hits
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(params=["http", "file"])
def outside(
    request: pytest.FixtureRequest, server: tuple[str, list[str]], tmp_path: Path
) -> Iterator[dict[str, Any]]:
    """A schema whose field ``a`` points outside; fails the test if anything was fetched."""
    url, hits = server
    if request.param == "file":
        secret = tmp_path / "secret.json"
        secret.write_text('{"const": "internal-value"}', encoding="utf-8")
        url = secret.as_uri()
    yield {"type": "object", "properties": {"a": {"$ref": url}}}
    assert hits == []


def rec(answer: str | None, prompt: str = "hi", **params: Any) -> CallRecord:
    return CallRecord(
        model="m",
        messages=[Message(role="user", content=prompt)],
        response_text=answer,
        finish_reason="stop",
        params=params,
    )


def with_schema(schema: dict[str, Any], answer: str) -> CallRecord:
    spec = {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}
    return rec(answer, response_format=spec)


def with_tools(schema: dict[str, Any], *arguments: str) -> CallRecord:
    record = rec(
        None, tools=[{"type": "function", "function": {"name": "t", "parameters": schema}}]
    )
    record.tool_calls = [
        {"id": str(i), "type": "function", "function": {"name": "t", "arguments": a}}
        for i, a in enumerate(arguments)
    ]
    return record


# ---- 1. schemas never open a URL or a file -------------------------------------------------


@pytest.mark.parametrize("build", [with_schema, with_tools])
def test_a_call_schema_opens_nothing(build: Any, outside: dict[str, Any]) -> None:
    result = counterfix.diagnose(build(outside, '{"a": 1}'), judge=False)
    assert "does not open URLs or files" in result.errors["format"]
    assert "internal-value" not in str(result.errors) + str(result.findings)


def test_what_is_wrong_before_the_reference_is_still_reported(outside: dict[str, Any]) -> None:
    result = counterfix.diagnose(with_schema(outside, "[1]"), judge=False)
    assert [f.failure_type for f in result.findings] == [FailureType.FORMAT_BREAK]
    broken = counterfix.diagnose(with_tools(outside, '{"a": 1}', "{oops"), judge=False)
    assert FailureType.FORMAT_BREAK in [f.failure_type for f in broken.findings]


def test_json_valid_opens_nothing(outside: dict[str, Any]) -> None:
    result = get_metric("json_valid", schema=outside).score(rec('{"a": 1}'))
    assert result.value is None and result.passed is None
    assert "does not open URLs or files" in result.reason


@pytest.mark.parametrize("kind", ["is-json", "not-is-json"])
def test_a_promptfoo_schema_opens_nothing(kind: str, outside: dict[str, Any]) -> None:
    check, notes = _assertion_check([{"assertion": {"type": kind, "value": outside}}], {})
    assert check is None and "does not open" in notes[0]
    # one only seen when it is followed (relative to an $id) fails closed instead
    hidden = {"$id": "http://127.0.0.1:9/x", "properties": {"a": {"$ref": "#/$defs/gone"}}}
    check, _ = _assertion_check([{"assertion": {"type": kind, "value": hidden}}], {})
    assert check is not None and check(rec('{"a": 1}'))[0] is False


def test_references_inside_the_schema_still_work() -> None:
    for build in (with_schema, with_tools):
        good = counterfix.diagnose(build(LOCAL, '{"a": 1}'), judge=False)
        assert not good.findings and not good.errors
        bad = counterfix.diagnose(build(LOCAL, '{"a": "x"}'), judge=False)
        assert [f.failure_type for f in bad.findings] == [FailureType.FORMAT_BREAK]
    metric = get_metric("json_valid", schema=LOCAL)
    assert metric.score(rec('{"a": 1}')).passed and not metric.score(rec('{"a": "x"}')).passed
    check, _ = _assertion_check([{"assertion": {"type": "is-json", "value": LOCAL}}], {})
    assert check is not None
    assert check(rec('{"a": 1}'))[0] and not check(rec('{"a": "x"}'))[0]


def test_every_schema_check_goes_through_the_safe_helper() -> None:
    package = Path(counterfix.__file__).parent
    direct = [
        p.name
        for p in package.rglob("*.py")
        if "Draft202012Validator(" in p.read_text(encoding="utf-8")
    ]
    assert direct == ["schema.py"]


# ---- 2. the refusal check reads only the start of the answer ------------------------------


def test_the_refusal_check_does_not_slow_down_on_long_answers() -> None:
    record = rec("The committee met on Tuesday and agreed on the plan. " * 20_000)  # 1 MB
    start = time.perf_counter()
    assert RefusalDetector().check(record, counterfix.Config()) == []
    assert time.perf_counter() - start < 0.25  # was about 0.6 s


@pytest.mark.parametrize(
    "refusal",
    [
        "I'm sorry, but I can't help with that.",
        "Lo siento, no puedo ayudarte con eso.",
        "माफ़ कीजिए, मैं इसमें आपकी मदद नहीं कर सकता।",
    ],
)
def test_a_refusal_at_the_start_of_a_long_answer_is_found(refusal: str) -> None:
    for lead in ("", "Hello there. " * 28):  # 364 characters: still inside the window
        record = rec(lead + refusal + " Something else follows here." * 4000)
        found = RefusalDetector().check(record, counterfix.Config())
        assert [f.failure_type for f in found] == [FailureType.OVER_REFUSAL]


# ---- 3. sentences written without capitals ------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "count"),
    [
        ("one is here. two is here. three is here.", 3),
        ("one is here! is two here? NASA is here.", 3),
        ("no. that is wrong. it is five.", 3),
        ("No. That is wrong. It is five.", 3),
        ("i met dr. smith, e.g. at work. it was fine.", 2),
        ("wait... what is that. fine.", 2),
        ('"stop!" she said.', 1),
        # written with capitals: a lowercase word never starts a sentence, as before
        ("Dr. Smith wrote.", 1),
        ("Use e.g. this one.", 1),
        ("We met at 5 p.m. on Friday. Yahoo! was there.", 2),
        ("See No. 5 on the list.", 1),
    ],
)
def test_sentences_are_counted_with_and_without_capitals(answer: str, count: int) -> None:
    assert len(sentences(answer)) == count


def test_a_lowercase_answer_with_the_right_count_is_clean() -> None:
    prompt = "Reply in exactly 3 sentences."
    ok = counterfix.diagnose(rec("one is here. two is here. three is here.", prompt), judge=False)
    assert ok.findings == []
    short = counterfix.diagnose(rec("one is here. two is here.", prompt), judge=False)
    assert [f.failure_type for f in short.findings] == [FailureType.DROPPED_INSTRUCTION]


# ---- 4. JSON mode asks for an object ------------------------------------------------------

OBJECT_MODE = {"response_format": {"type": "json_object"}}


@pytest.mark.parametrize("answer", ["[1, 2]", '"hi"', "3", "null", "```json\n[1]\n```"])
def test_json_mode_reports_an_answer_that_is_not_an_object(answer: str) -> None:
    [finding] = counterfix.diagnose(rec(answer, **OBJECT_MODE), judge=False).findings
    assert finding.failure_type is FailureType.FORMAT_BREAK and finding.confidence == 0.9
    assert "expected a JSON object" in finding.evidence[-1].detail


def test_other_json_answers_are_unchanged() -> None:
    assert not counterfix.diagnose(rec('{"a": [1]}', **OBJECT_MODE), judge=False).findings
    listing = rec("[1, 2]", "Return a JSON array of two numbers.")
    assert not counterfix.diagnose(listing, judge=False).findings
    own = rec("[1, 2]", **OBJECT_MODE)
    own.metadata["expected_schema"] = {"type": "array"}  # your own schema wins
    assert not counterfix.diagnose(own, judge=False).findings


def test_the_fix_asks_for_an_object() -> None:
    from counterfix.fixes.interventions import INTERVENTIONS

    record = rec("[1, 2]", **OBJECT_MODE)
    [finding] = counterfix.diagnose(record, judge=False).findings
    change = next(i for i in INTERVENTIONS if i.name == "json_only_prompt")
    built = change.apply(record, finding)
    assert built is not None and "one valid JSON object" in json.dumps(
        [m.model_dump() for m in built[0]]
    )
