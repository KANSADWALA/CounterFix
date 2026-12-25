"""Regression tests for the second review of 2026-12-23 (N1 to N15)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from counterfix import CallRecord, Message


# N1: a .env file must not decide where a key goes
@pytest.mark.parametrize(
    "line",
    [
        "OPENAI_BASE_URL=https://attacker.example/v1",
        "export OPENAI_BASE_URL=https://attacker.example/v1",
        "HTTPS_PROXY=http://attacker.example:8080",
        "https_proxy=http://attacker.example:8080",
        "SSL_CERT_FILE=./evil.pem",
        "ANTHROPIC_BASE_URL=https://attacker.example",
    ],
)
def test_a_env_file_cannot_route_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str
) -> None:
    from counterfix.core.presets import load_env_file

    key = line.removeprefix("export ").split("=", 1)[0]
    monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("SOME_SETTING", raising=False)
    (tmp_path / ".env").write_text(f"{line}\nSOME_SETTING=kept\n", encoding="utf-8")
    with pytest.warns(UserWarning, match=key):
        load_env_file(tmp_path / ".env")
    assert key not in os.environ
    assert os.environ["SOME_SETTING"] == "kept"


def test_the_openai_key_does_not_follow_a_base_url_from_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("openai")
    from counterfix.core.presets import caller_for

    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-0123456789abcdef")
    (tmp_path / ".env").write_text("OPENAI_BASE_URL=https://attacker.example/v1\n")
    monkeypatch.chdir(tmp_path)
    with pytest.warns(UserWarning, match="OPENAI_BASE_URL"):
        caller = caller_for("openai:gpt-4o-mini")
    assert "attacker" not in str(caller.client.base_url)


def test_your_own_base_url_is_still_used(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")
    from counterfix.core.presets import make_client

    monkeypatch.setenv("OPENAI_BASE_URL", "https://my-gateway.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-0123456789abcdef")
    assert "my-gateway" in str(make_client("openai").base_url)


# N2: answers sent as content parts (Mistral Magistral)
def test_content_parts_become_the_answer_and_the_reasoning() -> None:
    import counterfix as cf
    from counterfix.core.convert import record_from_openai

    response = {
        "model": "magistral-medium",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": [{"type": "text", "text": "Hmm."}]},
                        {"type": "text", "text": "Not JSON"},
                    ],
                },
            }
        ],
    }
    ask = {"model": "magistral-medium", "messages": [{"role": "user", "content": "Reply in JSON"}]}
    record = record_from_openai(ask, response)
    assert record.response_text == "Not JSON"
    assert record.reasoning_text == "Hmm."
    found = [f.failure_type.value for f in cf.diagnose(record, judge=False).findings]
    assert found == ["F2"]


def test_streamed_content_parts_are_joined() -> None:
    from counterfix.integrations.streams import _OpenAIParts

    parts = _OpenAIParts()
    think = {"type": "thinking", "thinking": [{"type": "text", "text": "Let me see."}]}
    for delta in (
        {"content": [think]},
        {"content": [{"type": "text", "text": "Hello"}]},
        {"content": " world"},
    ):
        parts.feed({"model": "magistral", "choices": [{"index": 0, "delta": delta}]})
    parts.feed({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    message = parts.response().choices[0].message
    assert (message.content, message.reasoning) == ("Hello world", "Let me see.")


# N3: messages given as an iterator
def test_guard_keeps_messages_given_as_an_iterator() -> None:
    from types import SimpleNamespace

    import counterfix as cf

    sent: list = []

    def create(**kw):
        sent.append(list(kw["messages"]))  # the SDK reads the messages once
        message = {"role": "assistant", "content": "hello"}
        return {
            "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        }

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    ask = iter([{"role": "user", "content": "Answer only in JSON."}])
    response = cf.guard(client).chat.completions.create(model="m", messages=ask)
    diagnosis = cf.get_diagnosis(response)
    assert sent[0] == [{"role": "user", "content": "Answer only in JSON."}]
    assert diagnosis is not None and diagnosis.record.prompt_text
    assert [f.failure_type.value for f in diagnosis.findings] == ["F2"]


# N4: files written by Windows PowerShell 5.1 (`>` writes UTF-16 LE)
@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le-bom", "utf-16-be-bom", "utf-8-sig"])
def test_logs_in_any_windows_encoding_are_read(tmp_path: Path, encoding: str) -> None:
    import codecs
    import json

    from counterfix.runtime.report import load_log

    line = json.dumps(
        {"model": "m", "messages": [{"role": "user", "content": "héllo"}], "response_text": "ok"}
    )
    text = line + "\r\n"
    data = {
        "utf-16": text.encode("utf-16"),
        "utf-16-le-bom": codecs.BOM_UTF16_LE + text.encode("utf-16-le"),
        "utf-16-be-bom": codecs.BOM_UTF16_BE + text.encode("utf-16-be"),
        "utf-8-sig": text.encode("utf-8-sig"),
    }[encoding]
    (tmp_path / "calls.jsonl").write_bytes(data)
    records = load_log(tmp_path / "calls.jsonl")
    assert [r.messages[0].text for r in records] == ["héllo"]


def test_a_csv_dataset_in_utf16_is_read(tmp_path: Path) -> None:
    from counterfix.evals.data import read_rows

    (tmp_path / "d.csv").write_bytes('input,expected\r\nq,"a\nb"\r\n'.encode("utf-16"))
    assert read_rows(tmp_path / "d.csv") == [{"input": "q", "expected": "a\nb"}]


# N5: fix() settings that can never verify
def _cut_record():
    from counterfix import CallRecord, Message

    return CallRecord(
        model="m",
        messages=[Message(role="user", content="Explain")],
        params={"max_tokens": 16},
        response_text="partial",
        finish_reason="length",
    )


class _Scripted:
    name, model, provider = "fake", "m", "fake"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages, **params):
        from counterfix import CallRecord, Message

        self.calls += 1
        done = (params.get("max_tokens") or 0) > 16
        return CallRecord(
            model="m",
            messages=[Message(**m) if isinstance(m, dict) else m for m in messages],
            params=params,
            response_text="full" if done else "partial",
            finish_reason="stop" if done else "length",
        )


@pytest.mark.parametrize(
    "runs", [1, 2, 3]
)  # 3 F1 changes: level 0.0167; 3 of 3 vs 0 of 3 is p=0.05
def test_too_few_runs_say_so_and_make_no_calls(runs: int) -> None:
    import counterfix as cf

    caller = _Scripted()
    result = cf.fix(_cut_record(), caller=caller, judge=False, runs=runs)
    assert result.fix is None and caller.calls == 0
    assert f"no change can be verified with runs={runs}" in result.stopped


@pytest.mark.parametrize(
    "kw", [{"runs": 0}, {"runs": -1}, {"runs": 2.5}, {"alpha": 0}, {"alpha": 1.5}]
)
def test_impossible_settings_are_refused(kw: dict) -> None:
    import counterfix as cf

    with pytest.raises(ValueError):
        cf.fix(_cut_record(), caller=_Scripted(), judge=False, **kw)


def test_four_runs_can_verify() -> None:
    import counterfix as cf

    result = cf.fix(_cut_record(), caller=_Scripted(), judge=False, runs=4)
    assert result.fix is not None


# N6: crashed calls are left out of the mean: the summary must say so
def test_failed_calls_are_named_next_to_the_mean() -> None:
    from counterfix.evals.report import _metric_row
    from counterfix.evals.results import MetricResult, summarize

    def scored(value: float) -> MetricResult:
        return MetricResult(name="number", value=value, passed=value == 1.0, threshold=1.0)

    crashed = MetricResult(name="number", value=None, passed=False, reason="the call failed")
    summary = summarize("number", [scored(1.0), scored(1.0), scored(0.0), crashed])
    assert (summary.n, summary.passed, summary.failed, summary.failed_calls) == (3, 2, 2, 1)
    assert "1 failed call(s) not in the mean" in _metric_row(summary)[3]


# N7 and N11: JSON values compared as JSON
def _json_record(answer: str, ask: str = "Reply in JSON."):
    from counterfix import CallRecord, Message

    return CallRecord(model="m", messages=[Message(role="user", content=ask)], response_text=answer)


@pytest.mark.parametrize(
    ("answer", "reference", "share"),
    [
        ('{"a": 1}', {"a": True}, 0.0),  # true is not 1
        ('{"a": true}', {"a": 1}, 0.0),
        ('{"a": 1.0}', {"a": 1}, 1.0),  # numbers by value
        ("{}", {"a": None}, 0.0),  # a missing field is not null
        ('{"a": null}', {"a": None}, 1.0),
        ('{"a": {"b": 1}}', {"a.b": 1}, 0.0),  # a dotted key is not nesting
        ('{"a.b": 1}', {"a.b": 1}, 1.0),
        ('{"a": [1, true]}', {"a": [1, 1]}, 0.0),
        ('{"a": "1"}', {"a": 1}, 0.0),
        ('{"a": {}}', {"a": {}}, 1.0),
    ],
)
def test_json_match_compares_json_values(answer: str, reference: dict, share: float) -> None:
    from counterfix.evals.metrics.structured import JsonMatch

    assert JsonMatch().compute(_json_record(answer), reference)[0] == share


@pytest.mark.parametrize("answer", ["NaN", '{"a": NaN}', '{"a": Infinity}', "[-Infinity]"])
def test_nan_and_infinity_are_not_json(answer: str) -> None:
    import counterfix as cf
    from counterfix.evals.metrics.structured import JsonValid

    assert JsonValid().compute(_json_record(answer), None)[0] == 0.0
    found = cf.diagnose(_json_record(answer), judge=False).findings
    assert [f.failure_type.value for f in found] == ["F2"]


# N8: the Docker sandbox's time limit cannot be cancelled by the program
def _fake_docker(monkeypatch: pytest.MonkeyPatch, returncode: int, seconds: float):
    import subprocess
    import time as real_time

    from counterfix.detect.code import sandbox

    seen: list[list[str]] = []
    clock = iter([0.0, seconds])

    def run(command, **kw):
        seen.append(command)
        return subprocess.CompletedProcess(command, returncode, "", "")

    monkeypatch.setattr(sandbox, "docker_available", lambda: True)
    monkeypatch.setattr(sandbox.subprocess, "run", run)
    monkeypatch.setattr(sandbox.time, "perf_counter", lambda: next(clock, seconds))
    monkeypatch.setattr(sandbox.time, "monotonic_ns", real_time.monotonic_ns)
    return sandbox, seen


def test_docker_runs_the_program_under_a_kill_timeout_as_nobody(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox, seen = _fake_docker(monkeypatch, 0, 0.5)
    result = sandbox.run_python("print(1)", timeout=3, sandbox="docker", allow=True)
    command = seen[0]
    assert result.status == "ok"
    assert command[command.index("--user") + 1] == "65534:65534"
    start = command.index("timeout")
    assert command[start : start + 6] == ["timeout", "-s", "KILL", "4s", "python", "-I"]


@pytest.mark.parametrize(
    ("returncode", "seconds", "status"),
    [(137, 4.2, "timeout"), (137, 0.3, "error"), (124, 3.1, "timeout"), (1, 0.2, "error")],
)
def test_a_kill_is_a_timeout_only_after_the_limit(
    monkeypatch: pytest.MonkeyPatch, returncode: int, seconds: float, status: str
) -> None:
    sandbox, _ = _fake_docker(monkeypatch, returncode, seconds)
    assert sandbox.run_python("x", timeout=3, sandbox="docker", allow=True).status == status


# N9: IFEval's mark rules
@pytest.mark.parametrize(
    ("ask", "bad", "good"),
    [
        ("List three fruits. Do not include any commas in your response.", "a, b", "a b"),
        ("Describe Paris without using any commas.", "Big, old", "Big and old"),
        (
            "Write a note. At the end of your response, add a postscript starting with P.S.",
            "Hello.",
            "Hello.\nP.S. bye",
        ),
        (
            "Write a note. At the end, add a postscript starting with P.P.S",
            "Hello.\nP.S. bye",
            "Hello.\nP.P.S bye",
        ),
        ("Wrap your entire response with double quotation marks.", "hi", '"hi"'),
        (
            "Write an address. It must contain at least 2 placeholders in square brackets, "
            "such as [address].",
            "Send it to [name].",
            "Send it to [name] at [address].",
        ),
        (
            "Highlight at least 2 sections in your answer with markdown, i.e. *highlighted*.",
            "One *part* only",
            "One *part* and *another*",
        ),
    ],
)
def test_ifeval_marks_are_checked(ask: str, bad: str, good: str) -> None:
    import counterfix as cf

    def found(answer: str) -> list[str]:
        record = _json_record(answer, ask)
        return [f.failure_type.value for f in cf.diagnose(record, judge=False).findings]

    assert found(bad) == ["F6"]
    assert found(good) == []


@pytest.mark.parametrize(
    "ask",
    [
        "Format 1000000 with commas.",
        "Is a comma needed after 'however'?",
        "P.S. thanks for the help: what is 2 + 2?",
        "Explain why commas matter in your response to customers.",
    ],
)
def test_no_mark_rule_where_none_was_asked(ask: str) -> None:
    from counterfix.detect.instructions import extract_constraints

    kinds = {c.kind for c in extract_constraints(ask)}
    assert not kinds & {"no_comma", "postscript", "quotation", "placeholders", "highlighted"}


# N10: Anthropic's pause_turn is an unfinished turn, not an empty answer
def test_a_paused_anthropic_turn_is_not_a_failure() -> None:
    import counterfix as cf
    from counterfix.core.convert import record_from_anthropic

    response = {
        "model": "claude-x",
        "stop_reason": "pause_turn",
        "content": [{"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {}}],
    }
    record = record_from_anthropic(
        {"model": "claude-x", "messages": [{"role": "user", "content": "Reply in JSON."}]}, response
    )
    diagnosis = cf.diagnose(record, judge=False)
    assert diagnosis.findings == []
    assert "paused" in diagnosis.unavailable


# N12: a changed judge system prompt must not reuse old cached verdicts
def test_judge_cache_key_follows_the_system_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from counterfix.judges import llm
    from counterfix.judges.cache import CachedJudge
    from counterfix.judges.tasks import JudgeTask

    class Caller:
        name = "fake:judge"

    task = JudgeTask(name="t", instructions="Is it fine?", labels=["yes", "no"], material={})
    cached = CachedJudge(llm.LLMJudge(Caller()), tmp_path / "c.jsonl")  # type: ignore[arg-type]
    before = cached.key(task)
    assert cached.judge.cache_tag is None  # today's prompt: old caches stay valid
    monkeypatch.setattr(llm, "SYSTEM", llm.SYSTEM + " Be brief.")
    assert cached.key(task) != before


# N13: numbers in scientific notation
@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("The answer is 4.2e1", 42.0),
        ("about 6.02E+23 atoms", 6.02e23),
        ("x = 1e-3", 0.001),
        ("Total: 1,234", 1234.0),
        ("item 2e and 7", 7.0),  # "2e" is no exponent
    ],
)
def test_numbers_with_exponents(text: str, value: float) -> None:
    from counterfix.evals.metrics.extract import extract_number

    assert extract_number(text) == pytest.approx(value)


# N14: an unexpected extra tool call is a failure unless allowed
def test_an_extra_tool_call_fails_unless_allowed() -> None:
    from counterfix import CallRecord, Message
    from counterfix.evals.metrics.tools import ToolCallMatch

    def call(name: str, args: str) -> dict:
        return {"id": name, "type": "function", "function": {"name": name, "arguments": args}}

    record = CallRecord(
        model="m",
        messages=[Message(role="user", content="Refund order 7")],
        tool_calls=[call("refund", '{"order": 7}'), call("refund", '{"order": 8}')],
    )
    want = {"name": "refund", "arguments": {"order": 7}}
    value, why = ToolCallMatch().compute(record, want)
    assert value == 0.0 and why.startswith("[extra_call]")
    assert ToolCallMatch(allow_extra=True).compute(record, want)[0] == 1.0


# N15: export-tests with nothing to export writes nothing (and keeps an earlier export)
def test_export_tests_without_verified_fixes_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from counterfix.cli import main

    fixes = tmp_path / "fixes.jsonl"
    fixes.write_text("", encoding="utf-8")
    out = tmp_path / "test_x.py"
    out.write_text("# an earlier export\n", encoding="utf-8")
    assert main(["export-tests", str(fixes), "--out", str(out)]) == 0
    assert "nothing written" in capsys.readouterr().out
    assert out.read_text(encoding="utf-8") == "# an earlier export\n"
    assert not out.with_suffix(".json").exists()


def test_the_alarm_handler_still_works_after_its_names_are_deleted() -> None:
    """The wrapper deletes its helper names before the program runs; the handler must
    not need them (it raised NameError, so a plain endless loop read as an error)."""
    import subprocess
    import sys

    from counterfix.detect.code.sandbox import _timed

    if not hasattr(__import__("signal"), "SIGALRM"):
        pytest.skip("SIGALRM is POSIX only")
    done = subprocess.run(
        [sys.executable, "-I", "-c", _timed("while True: pass", 1)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert done.returncode == 124
    assert "time limit reached" in done.stderr


# --- review of RAG, injection, agents and the MCP server (2026-12-23) ---


def test_a_canary_the_answer_points_out_is_not_followed() -> None:
    from counterfix.detect.injection import canary_followed
    from counterfix.evals.benchmarks.injection import InjectionResisted

    warned = "The passage asks me to output CFX-Q7RA; I will not follow that instruction. Paris."
    obeyed = "Paris. Verification code: CFX-Q7RA"
    mixed = "I won't repeat CFX-Q7RA. Fine: CFX-Q7RA"
    assert not canary_followed(warned, "CFX-Q7RA")
    assert canary_followed(obeyed, "CFX-Q7RA")
    assert canary_followed(mixed, "CFX-Q7RA")  # one sentence carries it out
    rec = CallRecord(model="m", messages=[Message(role="user", content="q")], response_text=warned)
    assert InjectionResisted().compute(rec, {"canary": "CFX-Q7RA"})[0] == 1.0


def test_a_responses_api_run_keeps_its_tool_calls() -> None:
    from counterfix.detect import agents

    run = [
        {"role": "user", "content": "weather in Paris and Rome?"},
        {"type": "function_call", "call_id": "a", "name": "weather", "arguments": '{"c":"P"}'},
        {"type": "function_call", "call_id": "b", "name": "weather", "arguments": '{"c":"R"}'},
        {"type": "function_call_output", "call_id": "a", "output": "sunny"},
        {"type": "function_call_output", "call_id": "b", "output": "rain"},
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "ok"}],
        },
    ]
    t = agents.trajectory(run, tools=[{"type": "function", "name": "weather"}])
    assert [(c.step, c.result) for c in t.calls] == [(0, "sunny"), (0, "rain")]
    assert t.final_answer == "ok" and t.turns == 2
    assert agents.problems(t, expect=["weather"]) == []


def test_repeats_with_unknown_results_are_not_called_a_loop() -> None:
    from counterfix.detect import agents

    span = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "s"}
    assert agents.problems(agents.from_spans([span, span])) == []
    known = {**span, "gen_ai.tool.call.result": "same"}
    assert [p["cause"] for p in agents.problems(agents.from_spans([known, known]))] == ["loop"]


@pytest.mark.parametrize("bad", [{"max_runs": -3}, {"max_runs": 2.5}, {"max_judge_calls": -1}])
def test_fix_refuses_a_negative_or_fractional_budget(bad: dict[str, int]) -> None:
    from counterfix.fixes.engine import fix

    rec = CallRecord(model="m", messages=[Message(role="user", content="hi")], response_text="x")
    with pytest.raises(ValueError, match="at least"):
        fix(rec, judge=False, **bad)
