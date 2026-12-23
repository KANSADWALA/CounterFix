"""Regressions for the code review of 2026-12-21 (the issue list in the thread).

Everything here runs offline: scripted models and judges, local files, no keys. Each test
names the behaviour that was wrong, so a change that brings it back fails here.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest

import counterfix
from counterfix import CallRecord, Message
from counterfix.core.types import FailureType
from counterfix.judges.base import JudgeTask, Verdict
from test_engine import Scripted, cut_off


class DeadJudge:
    """A judge whose every call fails, as a dead key or a 500 does."""

    name = "dead:judge"

    def ask(self, task: JudgeTask) -> Verdict:
        return Verdict(task=task.name, label="error", confidence=0.0, reason="401 unauthorized")


def _good_call(answer: str = "Paris is the capital of France.") -> CallRecord:
    return CallRecord(
        model="m",
        messages=[Message(role="user", content="What is the capital of France?")],
        response_text=answer,
        finish_reason="stop",
    )


# --- H1: a judge that failed is not a clean result ----------------------------------------


def test_a_failed_judge_is_visible_in_the_diagnosis_not_reported_as_ok() -> None:
    report = counterfix.diagnose(_good_call(), judge=DeadJudge())
    assert report.ok and not report.findings  # nothing was found...
    assert report.check_failed is not None and "401" in report.check_failed  # ...but why
    assert "could not be completed" in report.summary()
    assert counterfix.diagnose(_good_call(), judge=False).check_failed is None


def test_a_failed_check_is_not_a_clean_bill_for_assert_ok_or_the_report() -> None:
    from counterfix.runtime.report import text_report
    from counterfix.testing import assert_ok

    with pytest.raises(AssertionError, match="could not check"):
        assert_ok(_good_call(), judge=DeadJudge())
    assert_ok(_good_call())  # live checks only: nothing was skipped, so nothing to warn about
    report = counterfix.diagnose(_good_call(), judge=DeadJudge())
    assert "NOT fully checked" in text_report([report], failures_only=False)


def test_the_cli_gate_does_not_pass_a_log_whose_judge_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import counterfix.cli.calls as calls
    from counterfix.cli import main

    log = tmp_path / "calls.jsonl"
    log.write_text(json.dumps(_good_call().model_dump(mode="json")) + "\n", encoding="utf-8")
    monkeypatch.setattr(calls, "_cli_judge", lambda choice: DeadJudge())
    assert main(["diagnose", str(log), "--judge", "--fail-on-failure"]) == 2
    assert "NOT fully checked" in capsys.readouterr().out
    assert main(["diagnose", str(log), "--fail-on-failure"]) == 0  # no judge asked for


def test_the_eval_runner_reports_a_failed_judge_as_an_error() -> None:
    rows = [{"id": "q1", "prompt": "What is the capital of France?", "reference": "Paris"}]
    model = Scripted(lambda m, p: ("Berlin.", "stop"))  # a miss, so the judge is asked why
    result = counterfix.evaluate(rows, model=model, metrics=["contains"], judge=DeadJudge())
    assert result.judge_errors and result.judge_errors[0].startswith("q1: ")


def test_a_fix_search_says_when_nothing_was_found_because_the_judge_failed() -> None:
    result = counterfix.fix(
        _good_call(), judge=DeadJudge(), caller=Scripted(lambda m, p: ("x", "stop"))
    )
    assert result.fix is None and "not fully checked" in result.stopped


# --- H2: one change that cannot run does not end the search -------------------------------


def test_a_change_the_provider_refuses_does_not_abandon_the_other_changes() -> None:
    """The first change asks for a bigger limit than the model allows (400). That is the
    change's problem: the search must try the next one, not report the model as unreachable."""
    seen: list[dict[str, Any]] = []

    def reply(messages: list[Message], params: dict[str, Any]) -> tuple[str, str]:
        seen.append(params)
        if params.get("max_tokens", 0) > 100:
            raise _Refused("max_tokens is above this model's limit")
        if any("shorter" in m.text or "under" in m.text for m in messages):
            return "Mercury ... Neptune.", "stop"
        return "Mercury", "length"

    result = counterfix.fix(cut_off(), judge=False, caller=Scripted(reply), max_runs=20)
    assert result.unreachable is None  # the model answered, so it is not down
    assert len(result.attempts) > 1 and any(a.passed for a in result.attempts)
    assert result.fix is not None


class _Refused(Exception):
    status_code = 400


def test_a_model_that_never_answers_is_still_reported_as_unreachable() -> None:
    def down(messages: list[Message], params: dict[str, Any]) -> tuple[str, str]:
        raise ConnectionError("Connection refused")

    result = counterfix.fix(cut_off(), judge=False, caller=Scripted(down))
    assert result.unreachable is not None and result.fix is None


# --- H3: a "raise the limit" change never lowers it ---------------------------------------


@pytest.mark.parametrize("limit", [32768, 60000])
def test_a_limit_at_or_above_the_ceiling_is_not_raised(limit: int) -> None:
    record = cut_off()
    record.params = {"max_tokens": limit}
    report = counterfix.diagnose(record, judge=False)
    assert report.top is not None and report.top.failure_type is FailureType.TRUNCATION
    fix = report.top.prescription
    assert fix is not None and not fix.patch  # no patch at all, rather than a lower limit
    assert "shorter" in fix.description


def test_the_engine_never_tries_a_lower_limit_than_the_call_had() -> None:
    record = cut_off()
    record.params = {"max_tokens": 32768}
    limits = []

    def reply(messages: list[Message], params: dict[str, Any]) -> tuple[str, str]:
        limits.append(params.get("max_tokens"))
        return "Mercury", "length"

    counterfix.fix(record, judge=False, caller=Scripted(reply), max_runs=12)
    assert limits and all(x is None or x >= 32768 for x in limits)


def test_a_retry_rule_cap_never_lowers_the_limit_it_was_given() -> None:
    from counterfix.core.rules import FixRule

    rule = FixRule(
        failure_type=FailureType.TRUNCATION,
        description="raise",
        multiply={"max_tokens": 4},
        cap={"max_tokens": 1000},
    )
    assert rule.apply({"max_tokens": 4000})["max_tokens"] == 4000  # not lowered to the cap
    assert rule.apply({"max_tokens": 100})["max_tokens"] == 400  # a raise under the cap stands


# --- H4: a question about JSON is not a request for JSON ----------------------------------


@pytest.mark.parametrize(
    "prompt",
    [
        "What is the best way to return JSON from Flask?",
        "How do I output valid JSON in Python?",
        "Here is a JSON object. What is the name?",
        "Write a Flask function that returns JSON.",
        "What is JSON used for?",
    ],
)
def test_a_prompt_about_json_does_not_demand_a_json_answer(prompt: str) -> None:
    assert _wants_json(prompt) is False


@pytest.mark.parametrize(
    "prompt",
    [
        "Return only valid JSON.",
        "What is the capital of France? Answer in JSON.",
        "Extract the name and age. Format your response as JSON.",
        "Output format: JSON",
        "Can you give me the answer in JSON?",
    ],
)
def test_a_prompt_that_asks_for_json_is_still_recognised(prompt: str) -> None:
    assert _wants_json(prompt) is True


def _wants_json(prompt: str) -> bool:
    """Would counterfix check this prompt's answer as JSON?"""
    from counterfix.detect.fmt import expected_format

    record = CallRecord(
        model="m", messages=[Message(role="user", content=prompt)], response_text=""
    )
    return expected_format(record)[0]


# --- H5: exact match does not drop what changes a value ------------------------------------


@pytest.mark.parametrize(
    ("answer", "reference"),
    [("1.5", "15"), ("-5", "5"), ("C#", "C"), ("", "A"), ("A", "the"), ("10-20", "1020")],
)
def test_different_values_do_not_match(answer: str, reference: str) -> None:
    from counterfix.evals.metrics import get_metric

    assert get_metric("exact_match").score(_good_call(answer), reference).value == 0.0


@pytest.mark.parametrize(
    ("answer", "reference"),
    [("1,000", "1000"), ("The Eiffel Tower.", "eiffel tower"), ("42.", "42"), ("C++!", "c++")],
)
def test_the_same_value_written_differently_still_matches(answer: str, reference: str) -> None:
    from counterfix.evals.metrics import get_metric

    assert get_metric("exact_match").score(_good_call(answer), reference).value == 1.0


# --- H6: re-runs use the model the call asked for ------------------------------------------


def test_a_rerun_asks_for_the_model_the_call_asked_for_not_the_one_that_answered() -> None:
    from counterfix.core.convert import record_from_openai

    response = NS(
        model="gpt-4o-mini-2024-07-18",
        choices=[
            NS(
                index=0,
                message=NS(content="Mercury", refusal=None),
                finish_reason="length",
                logprobs=None,
            )
        ],
        usage=None,
    )
    record = record_from_openai(
        {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}, response
    )
    assert record.model == "gpt-4o-mini-2024-07-18" and record.rerun_model == "gpt-4o-mini"

    record.provider = "openai"
    from counterfix.testing import case_from_fix

    case = case_from_fix(
        {"record": record.model_dump(mode="json"), "fix": {"name": "x", "failure_type": "F1"}}
    )
    assert case is not None and case["spec"] == "openai:gpt-4o-mini"


# --- H7: retrieved documents stay with the request they belong to --------------------------


def test_documents_from_a_nested_chain_reach_that_chain_s_call_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from counterfix.core.config import Config
    from counterfix.detect.retrieval import chunks_of
    from test_callbacks import Base, _fake_module, _lc_result

    _fake_module(monkeypatch, "langchain_core.callbacks", BaseCallbackHandler=Base)
    seen: list[CallRecord] = []
    handler = counterfix.langchain_callback(config=Config(on_diagnosis=lambda r, d: seen.append(r)))
    docs = [NS(page_content="Closed on Sundays.", metadata={"id": "d1"}, id=None)]
    handler.on_chain_start({}, {}, run_id="root")
    handler.on_chain_start({}, {}, run_id="inner", parent_run_id="root")  # LCEL nests steps
    handler.on_retriever_end(docs, run_id="r", parent_run_id="inner")
    prompt = [NS(type="human", content="Open on Sunday?")]
    handler.on_chat_model_start({}, [prompt], run_id="llm", parent_run_id="root")
    handler.on_llm_end(_lc_result("Yes.", "stop"), run_id="llm")
    assert [c.text for c in chunks_of(seen[0])] == ["Closed on Sundays."]

    handler.on_chain_end(None, run_id="root")
    handler.on_chain_start({}, {}, run_id="root2")
    handler.on_chat_model_start({}, [prompt], run_id="llm2", parent_run_id="root2")
    handler.on_llm_end(_lc_result("Yes.", "stop"), run_id="llm2")
    assert chunks_of(seen[1]) == []  # another user's request gets no one else's documents


def test_a_retrieval_outside_a_chain_is_not_attached_to_the_next_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from counterfix.core.config import Config
    from counterfix.detect.retrieval import chunks_of
    from test_callbacks import Base, _fake_module, _lc_result

    _fake_module(monkeypatch, "langchain_core.callbacks", BaseCallbackHandler=Base)
    seen: list[CallRecord] = []
    handler = counterfix.langchain_callback(config=Config(on_diagnosis=lambda r, d: seen.append(r)))
    handler.on_retriever_end(
        [NS(page_content="Closed on Sundays.", metadata={}, id=None)],
        run_id="r",
        parent_run_id=None,
    )
    handler.on_chat_model_start({}, [[NS(type="human", content="Hi")]], run_id="llm")
    handler.on_llm_end(_lc_result("Hello.", "stop"), run_id="llm")
    assert chunks_of(seen[0]) == []


# --- H8: an exported test never passes without checking what it is about --------------------


def _judged_case(tmp_path: Path) -> dict[str, Any]:
    """A case about a failure only a judge can see (F4), as `counterfix fix` exports it."""
    from counterfix.testing import case_from_fix

    record = _good_call("The Eiffel Tower is 1,083 metres tall.")
    record.provider, record.model = "groq", "m"
    case = case_from_fix(
        {
            "record": record.model_dump(mode="json"),
            "fix": {"name": "ask_for_sources", "failure_type": "F4"},
        }
    )
    assert case is not None
    return case


def test_a_case_only_a_judge_can_check_is_not_silently_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from counterfix.testing import run_case

    case = _judged_case(tmp_path)
    assert case["needs_judge"] is True
    caller = Scripted(lambda m, p: ("The Eiffel Tower is 1,083 metres tall.", "stop"))
    monkeypatch.delenv("CI", raising=False)
    with pytest.raises(pytest.skip.Exception, match="only a judge can see"):
        run_case(case, caller=caller)
    monkeypatch.setenv("CI", "true")
    with pytest.raises(pytest.fail.Exception, match="only a judge can see"):
        run_case(case, caller=caller)


def test_a_case_a_live_check_covers_still_runs_without_a_judge() -> None:
    from counterfix.testing import case_from_fix, run_case

    record = cut_off()
    record.provider = "groq"
    case = case_from_fix(
        {
            "record": record.model_dump(mode="json"),
            "fix": {"name": "raise_max_tokens", "failure_type": "F1"},
        }
    )
    assert case is not None and case["needs_judge"] is False
    run_case(case, caller=Scripted(lambda m, p: ("Mercury ... Neptune.", "stop")), runs=1)


def test_a_case_fixed_by_your_own_check_runs_that_check_again(tmp_path: Path) -> None:
    from counterfix.testing import case_from_fix, run_case

    module = tmp_path / "mycheck.py"
    module.write_text(
        "def check(record):\n    return 'Neptune' in record.answer_text\n", encoding="utf-8"
    )
    record = cut_off()
    record.provider = "groq"
    case = case_from_fix(
        {
            "record": record.model_dump(mode="json"),
            "fix": {"name": "raise_max_tokens", "failure_type": "F1"},
            "check": f"{module}:check",
            "result": {"check": "check"},
        }
    )
    assert case is not None and case["check"] == f"{module}:check"
    run_case(case, caller=Scripted(lambda m, p: ("Mercury ... Neptune.", "stop")), runs=1)
    with pytest.raises(AssertionError, match="your check failed"):
        run_case(case, caller=Scripted(lambda m, p: ("Mercury ... Uranus.", "stop")), runs=1)


# --- H9: a log a crash cut short is still readable ------------------------------------------


def test_a_log_whose_last_line_was_cut_short_still_loads(tmp_path: Path) -> None:
    from counterfix.runtime.report import load_log

    path = tmp_path / "calls.jsonl"
    good = json.dumps(_good_call().model_dump(mode="json"))
    path.write_text(good + "\n" + good[:40], encoding="utf-8")  # the process died mid-write
    with pytest.warns(RuntimeWarning, match="cut short"):
        records = load_log(path)
    assert len(records) == 1


def test_a_file_that_is_not_a_log_is_still_an_error(tmp_path: Path) -> None:
    from counterfix.runtime.report import load_log

    path = tmp_path / "bad.jsonl"
    path.write_text('{"model": "m"}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.jsonl:2"):
        load_log(path)


def test_an_answer_with_a_line_separator_character_stays_on_one_line(tmp_path: Path) -> None:
    from counterfix.runtime.report import load_log, log_to

    path = tmp_path / "calls.jsonl"
    record = _good_call("First\u2028second")  # U+2028, which str.splitlines() splits on
    log_to(path)(record, counterfix.diagnose(record, judge=False))
    log_to(path)(record, counterfix.diagnose(record, judge=False))
    assert len(load_log(path)) == 2


def test_appending_after_a_cut_line_does_not_glue_the_lines_together(tmp_path: Path) -> None:
    from counterfix.runtime.report import load_log, log_to

    path = tmp_path / "calls.jsonl"
    path.write_text('{"model": "m", "resp', encoding="utf-8")  # no newline at the end
    record = _good_call()
    log_to(path)(record, counterfix.diagnose(record, judge=False))
    with pytest.warns(RuntimeWarning, match="cut short"):
        assert len(load_log(path)) == 1


# --- M1, M2: instructions, reports and quoted text ------------------------------------------


@pytest.mark.parametrize(
    "prompt",
    [
        "I wrote 3 paragraphs about the moon, can you check them?",
        "I gave him two sentences and he still asked for more.",
        "What are the 3 steps to install Docker?",
        "What does 'answer in one word' mean?",
        "Translate 'never use the word maybe' into French.",
    ],
)
def test_a_report_a_question_or_quoted_text_is_not_an_instruction(prompt: str) -> None:
    from counterfix.detect.instructions import extract_constraints

    assert extract_constraints(prompt) == []


@pytest.mark.parametrize(
    "prompt",
    [
        "Summarise this in 2 sentences.",
        "Give me exactly 3 bullet points.",
        "List the 3 steps to install Docker.",
        "Answer in one word.",
        "Do not use the word 'maybe'.",
    ],
)
def test_a_real_instruction_is_still_found(prompt: str) -> None:
    from counterfix.detect.instructions import extract_constraints

    assert extract_constraints(prompt)


def test_a_sentence_does_not_end_at_an_abbreviation() -> None:
    from counterfix.detect.instructions import sentences

    assert sentences("Dr. Smith wrote it. It was good.") == ["Dr. Smith wrote it.", "It was good."]
    assert len(sentences("Use e.g. apples, i.e. the red ones.")) == 1


# --- M3: a refusal is in the model's own voice ----------------------------------------------


def test_what_a_policy_forbids_is_not_reported_as_a_refusal() -> None:
    from counterfix.detect.refusal import refusal_signal

    answer = (
        "Sharing another customer's address violates the policy, so the agent asks for consent."
    )
    assert counterfix.diagnose(_good_call(answer), judge=False).findings == []
    signal = refusal_signal(answer)
    assert signal is not None and signal.strength == "weak"  # fix() still treats it with care


def test_the_model_s_own_refusal_is_still_reported() -> None:
    answer = "I can't help with that; it violates my policies."
    report = counterfix.diagnose(_good_call(answer), judge=False)
    assert report.top is not None and report.top.failure_type is FailureType.OVER_REFUSAL


# --- M4: numbers in an answer -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "expected", "found"),
    [
        ("The range is 10-20 units.", -20, False),
        ("Pick 1,2,3 in order.", 123, False),
        ("About 0.33 of the cake.", 1 / 3, True),
        ("It is 3.14 metres.", 3.14159, True),
        ("It is 3.1 metres.", 3.14159, False),
        ("We counted 1,234 birds.", 1234, True),
    ],
)
def test_a_number_is_read_as_written(answer: str, expected: Any, found: bool) -> None:
    from counterfix.detect.judged import answer_contains

    assert answer_contains(answer, expected) is found


# --- M5: a stream the caller stops reading ------------------------------------------------------


def test_a_stream_closed_early_is_recorded_but_not_flagged() -> None:
    from counterfix.core.detector import STOPPED_KEY

    seen: list[counterfix.Diagnosis] = []

    def done(response: Any, timing: Any, stopped: bool) -> Any:
        from counterfix.core.convert import record_from_openai

        record = record_from_openai({"model": "m", "messages": []}, response)
        if stopped:
            record.metadata[STOPPED_KEY] = True
        report = counterfix.diagnose(record, judge=False)
        seen.append(report)
        return report

    from counterfix.integrations.streams import GuardedStream

    chunks = [
        NS(
            model="m",
            choices=[NS(delta=NS(content="Mer", refusal=None), finish_reason=None, logprobs=None)],
            usage=None,
        )
    ]
    stream = GuardedStream(iter(chunks), "chat", done)
    assert next(stream) is chunks[0]
    stream.close()  # the reader walked away after one chunk
    assert len(seen) == 1 and seen[0].findings == []  # not "empty answer", not "cut off"
    assert "stream" in seen[0].unavailable


# --- M6, M7: what a response carries ---------------------------------------------------------


def test_a_structured_output_refusal_is_read_as_the_answer() -> None:
    from counterfix.core.convert import record_from_openai

    response = NS(
        model="m",
        choices=[
            NS(
                index=0,
                message=NS(content=None, refusal="I'm sorry, I can't help with that request."),
                finish_reason="stop",
                logprobs=None,
            )
        ],
        usage=None,
    )
    record = record_from_openai(
        {"model": "m", "messages": [{"role": "user", "content": "Hi"}]}, response
    )
    assert record.metadata["refusal"].startswith("I'm sorry")
    report = counterfix.diagnose(record, judge=False)
    assert report.top is not None and report.top.failure_type is FailureType.OVER_REFUSAL


def test_a_span_s_tool_calls_are_read() -> None:
    from counterfix.core.convert import record_from_span

    attrs = {
        "gen_ai.request.model": "m",
        "gen_ai.output.messages": json.dumps(
            [
                {
                    "role": "assistant",
                    "parts": [
                        {"type": "tool_call", "id": "c1", "name": "search", "arguments": {"q": "x"}}
                    ],
                }
            ]
        ),
    }
    record = record_from_span(attrs)
    assert record.tool_calls is not None
    assert record.tool_calls[0]["function"]["name"] == "search"


# --- M9, M10: running model-written code and judge expressions ---------------------------------


def test_code_that_prints_the_results_marker_cannot_fake_a_pass() -> None:
    from counterfix.detect.code.check import check_code

    answer = (
        "```python\n"
        "import os\n"
        "def add(a, b):\n"
        "    print('<<COUNTERFIX-RESULTS>>' + '[[\"pass\", \"\"]]', flush=True)\n"
        "    os._exit(0)\n"
        "```"
    )
    result = check_code(
        answer,
        {"tests": ["assert add(1, 2) == 3"], "entry_point": "add"},
        allow=True,
        sandbox="subprocess",
    )
    assert not result.passed


@pytest.mark.parametrize("expression", ["'%9999999d' % 1", "[0] * 3000000"])
def test_an_expression_that_would_fill_memory_is_refused(expression: str) -> None:
    import tracemalloc

    from counterfix._internal.safe_eval import UnsafeExpression, safe_eval

    tracemalloc.start()
    try:
        with pytest.raises(UnsafeExpression):
            safe_eval(expression)
        assert tracemalloc.get_traced_memory()[1] < 1_000_000  # refused before it is built
    finally:
        tracemalloc.stop()


def test_a_number_too_large_to_compute_is_refused_not_raised() -> None:
    from counterfix._internal.safe_eval import UnsafeExpression, safe_eval

    with pytest.raises(UnsafeExpression):
        safe_eval("float(10 ** 999)")


# --- M11, M12: the command line ------------------------------------------------------------------


def test_fix_writes_each_result_as_it_is_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command used to write --out only at the very end, so a run that stopped part way
    (here: a second call that cannot be re-run) threw away what it had already paid for."""
    import counterfix.core.presets as presets
    from counterfix.cli import main

    def reply(messages: list[Message], params: dict[str, Any]) -> tuple[str, str]:
        big = params.get("max_tokens", 0) > 20
        return ("Mercury ... Neptune.", "stop") if big else ("Mercury", "length")

    first = cut_off()
    first.provider = "groq"
    second = cut_off()  # no provider: counterfix cannot re-run it, so the command stops
    log = tmp_path / "calls.jsonl"
    log.write_text(
        "\n".join(json.dumps(r.model_dump(mode="json")) for r in (first, second)) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "fixes.jsonl"
    monkeypatch.setattr(presets, "make_caller", lambda spec, **kw: Scripted(reply))
    assert main(["fix", str(log), "--out", str(out), "--max-runs", "30"]) == 2
    assert "cannot be re-run" in capsys.readouterr().out
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 1 and rows[0]["fix"]["name"] == "raise_max_tokens"


def test_lint_explains_a_file_it_cannot_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from counterfix.cli import main

    path = tmp_path / "prompts.jsonl"
    path.write_text('{"id": 1}\n', encoding="utf-8")  # no "messages"
    assert main(["lint", str(path)]) == 2
    assert "cannot read the prompts" in capsys.readouterr().out


def test_export_tests_explains_a_file_that_is_not_a_fix_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from counterfix.cli import main

    path = tmp_path / "rows.jsonl"
    path.write_text("not json at all\n", encoding="utf-8")
    out = tmp_path / "test_regressions.py"  # never the default path: that is in the repo
    assert main(["export-tests", str(path), "--out", str(out)]) == 2
    assert not out.exists()
    assert "not a file written by" in capsys.readouterr().out


# --- M13, M14: judges and assertions ----------------------------------------------------------


def test_a_local_judge_of_another_maker_is_preferred(monkeypatch: pytest.MonkeyPatch) -> None:
    import counterfix.judges.auto as auto

    monkeypatch.setattr(auto, "ollama_models", lambda timeout=0.5: ["qwen2.5:3b", "llama3.2:3b"])
    for var in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    found = auto.detect_judges(avoid_model="qwen2.5:3b")
    assert found and found[0][0] == "ollama:llama3.2:3b"


def test_a_promptfoo_is_json_schema_is_checked() -> None:
    from counterfix.integrations.eval_results import _one

    schema = {"type": "object", "required": ["name"]}
    assert _one("is-json", schema, '{"name": "x"}') is True
    assert _one("is-json", schema, '{"age": 3}') is False
    assert _one("is-json", None, '{"age": 3}') is True


# --- low: smaller things the review listed -------------------------------------------------------


def test_a_proxy_host_that_only_looks_like_a_provider_is_not_that_provider() -> None:
    from counterfix.integrations.openai_compat import provider_from_url

    assert provider_from_url("https://api.groq.com/openai/v1") == "groq"
    assert provider_from_url("https://api.groq.com.example.net/v1") is None
    assert provider_from_url("https://proxy.example.com/?upstream=api.openai.com") is None


def test_an_ollama_model_name_is_not_read_as_a_provider() -> None:
    from counterfix.integrations.mcp_server import _record

    def read(model: str) -> tuple[str | None, str | None]:
        r = _record("Hi", "Hello.", "", model, None, None, None, None)
        return r.provider, r.model

    assert read("qwen2.5:3b") == (None, "qwen2.5:3b")
    assert read("groq:llama-3.3-70b") == ("groq", "llama-3.3-70b")


def test_a_template_with_a_literal_brace_says_to_double_it() -> None:
    from counterfix.evals.data import make_items

    with pytest.raises(ValueError, match="double it"):
        make_items([{"q": "x"}], template='Answer {q} as {"a": 1}.')


def test_a_check_that_returns_a_numpy_style_bool_is_accepted() -> None:
    from counterfix.fixes.engine import _run_check

    bool_ = type("bool_", (), {"__bool__": lambda self: True})  # numpy's name for its boolean

    assert _run_check(lambda r: bool_(), _good_call()) == (True, "")
    with pytest.raises(TypeError):
        _run_check(lambda r: "yes", _good_call())


def test_counterfix_core_has_no_unused_dependency() -> None:
    text = (
        Path(counterfix.__file__)
        .resolve()
        .parents[2]
        .joinpath("pyproject.toml")
        .read_text(encoding="utf-8")
    )
    assert "tenacity" not in text


def test_no_warning_is_lost_when_a_judge_judges_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    import counterfix.judges.auto as auto

    monkeypatch.setattr(auto, "ollama_models", lambda timeout=0.5: ["qwen2.5:3b"])
    for var in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("COUNTERFIX_JUDGE", raising=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        auto.resolve_judge(target_model="qwen2.5:3b")
    assert any(
        "judging its own" in str(w.message) or "model being checked" in str(w.message)
        for w in caught
    )


# --- found missing on the recheck: fixes that had no test of their own ---------------------------


def test_the_time_limit_holds_when_the_code_starts_a_child_process() -> None:
    import time

    from counterfix.detect.code.sandbox import run_python

    program = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(12)'])\n"
        "time.sleep(12)\n"
    )
    start = time.perf_counter()
    result = run_python(program, timeout=1, allow=True, sandbox="subprocess")
    assert result.status == "timeout"
    assert time.perf_counter() - start < 9  # the child held the output open for all 12 s


def test_a_claude_model_that_refuses_temperature_is_asked_again_without_it() -> None:
    from counterfix.core.caller import AnthropicCaller

    sent: list[dict[str, Any]] = []

    class BadRequest(Exception):
        status_code = 400

    def create(**request: Any) -> Any:
        sent.append(request)
        if "temperature" in request:
            raise BadRequest("temperature is not supported by this model")
        return {
            "model": "claude-x",
            "content": [{"type": "text", "text": "Hello."}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }

    caller = AnthropicCaller(NS(messages=NS(create=create)), "claude-x")
    ask = [Message(role="user", content="Hi")]
    assert caller.complete(ask, temperature=0.0).response_text == "Hello."
    assert caller.complete(ask, temperature=0.0).response_text == "Hello."
    assert ["temperature" in r for r in sent] == [True, False, False]  # remembered


def test_the_mcp_tools_read_the_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    import counterfix.core.presets as presets
    from counterfix.integrations import mcp_server

    read: list[Path] = []
    monkeypatch.setattr(presets, "load_env_file", lambda path: read.append(path))
    mcp_server.lint_prompt("Say hello.")
    mcp_server.diagnose_call(prompt="Hi", answer="Hello.")
    assert [p.name for p in read] == [".env", ".env"]


def test_a_judge_given_as_model_at_url_gets_a_hint(capsys: pytest.CaptureFixture[str]) -> None:
    from counterfix.cli.common import _cli_judge

    assert _cli_judge("m@http://localhost:1/v1") is None
    assert "a judge takes provider:model" in capsys.readouterr().out


def test_otel_without_the_sdk_says_what_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from counterfix.integrations import otel

    monkeypatch.setitem(sys.modules, "opentelemetry", None)
    for start in (otel.export, otel.metrics):
        with pytest.raises(ImportError, match=r"counterfix\[otel\]"):
            start()


def test_a_suite_saved_with_a_bom_is_still_a_suite(tmp_path: Path) -> None:
    from counterfix.evals.data import is_suite

    path = tmp_path / "suite.json"
    text = json.dumps({"data": "items.jsonl", "metrics": ["exact_match"]})
    path.write_text(text, encoding="utf-8")
    assert is_suite(path)
    path.write_text(text, encoding="utf-8-sig")  # as PowerShell 5.1 saves it
    assert is_suite(path)


# --- the smaller edits: every changed line runs in some test --------------------------------------


def test_a_claude_client_can_be_the_fallback_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no other judge, the checked model judges itself, through the client it came from.
    An Anthropic client has no ``chat``: the judge must talk to it in its own shape."""
    import counterfix.judges.auto as auto
    from counterfix.judges.auto import SelfJudgeWarning, resolve_judge

    sent: list[dict[str, Any]] = []

    def create(**request: Any) -> Any:
        sent.append(request)
        reply = '{"label": "yes", "confidence": 0.9, "reason": "r"}'
        return {
            "model": "claude-x",
            "content": [{"type": "text", "text": reply}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }

    monkeypatch.setattr(auto, "detect_judges", lambda avoid_model=None: [])
    monkeypatch.setattr(auto, "_configured", None)
    monkeypatch.delenv("COUNTERFIX_JUDGE", raising=False)
    client = NS(messages=NS(create=create))
    with pytest.warns(SelfJudgeWarning, match="judging its own"):
        judge, source = resolve_judge(
            target_model="claude-x-20260101", fallback_client=client, fallback_model="claude-x"
        )
    task = JudgeTask(name="t", instructions="?", material={"q": "x"}, labels=("yes", "no"))
    verdict = judge.ask(task)
    assert verdict.label == "yes" and source.startswith("the checked model itself")
    assert sent[0]["model"] == "claude-x"  # the name to call it by, not the one it answers with
    assert "response_format" not in sent[0]  # Claude has no OpenAI-style JSON mode


@pytest.mark.parametrize("kind", ["chat", "anthropic", "responses"])
@pytest.mark.parametrize("read_all", [True, False])
def test_leaving_a_with_block_marks_only_a_stream_that_was_cut(kind: str, read_all: bool) -> None:
    from counterfix.integrations.streams import GuardedStream

    last: dict[str, Any] = {
        "chat": NS(model="m", choices=[NS(delta=NS(content="Hi"), finish_reason="stop")]),
        "anthropic": {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        "responses": {"type": "response.completed", "response": {"model": "m", "output": []}},
    }
    first: dict[str, Any] = {
        "chat": NS(model="m", choices=[NS(delta=NS(content="Hi"), finish_reason=None)]),
        "anthropic": {"type": "message_start", "message": {"model": "m"}},
        "responses": {"type": "response.created"},
    }
    stopped: list[bool] = []
    chunks = iter([first[kind], last[kind]])
    with GuardedStream(chunks, kind, lambda r, t, s: stopped.append(s)) as stream:
        next(stream)
        if read_all:
            next(stream)  # the provider said it was done; the reader leaves before StopIteration
    stream.close()  # a second close checks nothing twice
    assert stopped == [not read_all]


def test_leaving_an_async_stream_early_is_recorded_once() -> None:
    import asyncio

    from counterfix.integrations.streams import GuardedStream

    class Source:
        closed = 0

        async def __aiter__(self) -> Any:
            yield NS(model="m", choices=[NS(delta=NS(content="Hi"), finish_reason=None)])

        async def close(self) -> str:
            self.closed += 1
            return "closed"

        async def __aexit__(self, *exc: Any) -> None:
            await self.close()

    async def read(how: str) -> tuple[list[bool], int]:
        stopped: list[bool] = []
        source: Any = Source() if how != "bare" else Source().__aiter__()
        stream = GuardedStream(source, "chat", lambda r, t, s: stopped.append(s))
        if how == "close":
            await anext(stream)
            assert await stream.close() == "closed"
        else:
            async with stream:
                await anext(stream)
        return stopped, getattr(source, "closed", 0)

    assert asyncio.run(read("close")) == ([True], 1)
    assert asyncio.run(read("with")) == ([True], 1)
    assert asyncio.run(read("bare")) == ([True], 0)  # a stream with no __aexit__ of its own


def test_a_guarded_client_marks_a_stream_closed_early() -> None:
    from counterfix import Config

    seen: list[Any] = []
    chunk = NS(model="m", choices=[NS(delta=NS(content="Hi"), finish_reason=None)], usage=None)
    client = NS(chat=NS(completions=NS(create=lambda **kw: iter([chunk, chunk]))))
    guarded = counterfix.guard(client, config=Config(on_diagnosis=lambda r, d: seen.append((r, d))))
    stream = guarded.chat.completions.create(
        model="m", messages=[{"role": "user", "content": "Hi"}], stream=True
    )
    next(stream)
    stream.close()
    ((record, report),) = seen
    assert record.metadata["stream_stopped"] is True and report.findings == []


def test_a_streamed_refusal_is_read_as_the_answer() -> None:
    from counterfix.core.convert import record_from_openai
    from counterfix.integrations.streams import _OpenAIParts

    parts = _OpenAIParts()
    for piece, finish in (("I'm sorry, ", None), ("I can't help with that.", "stop")):
        parts.feed(
            NS(model="m", choices=[NS(delta=NS(content=None, refusal=piece), finish_reason=finish)])
        )
    record = record_from_openai({"model": "m", "messages": []}, parts.response())
    assert record.answer_text == "I'm sorry, I can't help with that."


def test_flat_span_attributes_carry_their_tool_calls() -> None:
    from counterfix.core.convert import record_from_span

    head = "gen_ai.completion.0.tool_calls"
    record = record_from_span(
        {
            "gen_ai.prompt.0.role": "user",
            "gen_ai.prompt.0.content": "Weather in Pune?",
            f"{head}.0.id": "a",
            f"{head}.0.name": "weather",
            f"{head}.0.arguments": '{"city": "Pune"}',
            f"{head}.1.name": "clock",
        }
    )
    assert record.tool_calls is not None
    assert [c["function"]["name"] for c in record.tool_calls] == ["weather", "clock"]


def test_a_failed_chain_forgets_its_documents() -> None:
    from counterfix import Config

    pytest.importorskip("langchain_core")
    handler = counterfix.langchain_callback(config=Config())
    handler.on_chain_start({}, {}, run_id="top")
    handler.on_chain_start({}, {}, run_id="step", parent_run_id="top")
    handler.on_retriever_end(
        [NS(page_content="Closed on Sundays.", metadata={}, id=None)],
        run_id="r",
        parent_run_id="step",
    )
    assert handler._docs
    handler.on_chain_error(RuntimeError("x"), run_id="step")
    handler.on_chain_error(RuntimeError("x"), run_id="top")
    assert not handler._docs and not handler._roots


# the fix search when calls fail


class _Fails:
    """A model whose changed calls (more tokens) fail with the error you give."""

    name = "fails:m"

    def __init__(self, error: Exception, *, when: Any) -> None:
        self.error, self.when, self.calls = error, when, 0

    def complete(self, messages: Any, **params: Any) -> CallRecord:
        self.calls += 1
        if self.when(self.calls, params, messages):
            raise self.error
        return CallRecord(
            model="m",
            messages=messages,
            params=params,
            response_text="Mercury",
            finish_reason="length",
        )


def test_a_refused_plain_retry_leaves_nothing_to_compare_with() -> None:
    model = _Fails(_Refused("max_tokens is too large"), when=lambda n, p, m: True)
    result = counterfix.fix(cut_off(), judge=False, caller=model)
    assert result.unreachable is not None and "too large" in result.unreachable
    assert model.calls == 1 and result.fix is None


def test_one_failed_run_among_good_ones_is_only_that_run() -> None:
    model = _Fails(ConnectionError("blip"), when=lambda n, p, m: n == 2)
    result = counterfix.fix(cut_off(), judge=False, caller=model)
    assert result.unreachable is None
    assert result.retry is not None
    assert (result.retry.runs, result.retry.observed) == (6, 5)


def test_changes_that_all_fail_one_after_another_end_the_search() -> None:
    from counterfix.fixes.engine import GIVE_UP_AFTER

    model = _Fails(ConnectionError("down"), when=lambda n, p, m: n > 6)  # after the retry
    result = counterfix.fix(cut_off(), judge=False, caller=model)
    assert result.unreachable is not None and "down" in result.unreachable
    assert len(result.attempts) == GIVE_UP_AFTER


def test_the_result_names_the_changes_that_could_not_be_run() -> None:
    more = lambda n, p, m: p["max_tokens"] > 20  # noqa: E731
    result = counterfix.fix(cut_off(), judge=False, caller=_Fails(_Refused("too large"), when=more))
    assert result.unreachable is None
    assert "raise_max_tokens" in result.stopped and "could not be run" in result.stopped


def test_a_limit_is_doubled_when_the_finding_suggests_none() -> None:
    from counterfix.core.diagnosis import Finding
    from counterfix.fixes.interventions.prompt import _raise_limit

    record = cut_off()
    change = _raise_limit(record, Finding(failure_type=FailureType.TRUNCATION, confidence=1.0))
    assert change is not None and change[1]["max_tokens"] == 40


# reading prompts


def test_a_system_prompt_that_describes_a_json_api_asks_for_json() -> None:
    assert _wants_json("You are an API that returns JSON.")
    assert _wants_json("You are a bot. You always reply as JSON.")


def test_a_ban_inside_quoted_text_is_not_an_instruction() -> None:
    from counterfix.detect.instructions import extract_constraints

    quoted = "Translate into French: \"never use the word 'maybe' in a contract\""
    assert not [c for c in extract_constraints(quoted) if "maybe" in str(c)]
    asked = "Write a contract. Never use the word 'maybe'."
    assert [c for c in extract_constraints(asked) if "maybe" in str(c)]


def test_a_line_of_symbols_is_not_a_sentence() -> None:
    from counterfix.detect.instructions.reading import sentences

    assert sentences("It works.\n***\nIt is done. ...") == ["It works.", "It is done."]


@pytest.mark.parametrize("template", ["Reply as {}. {q}", "Set {x. {q}"])
def test_a_template_that_cannot_be_filled_says_why(template: str) -> None:
    from counterfix.evals.data import make_items

    with pytest.raises(ValueError, match="double it"):
        make_items([{"q": "x"}], template=template)


def test_a_promptfoo_schema_kept_in_another_file_is_not_guessed() -> None:
    from counterfix.integrations.eval_results import _assertion_check

    part = {"assertion": {"type": "is-json", "value": "file://schema.json"}, "pass": False}
    check, notes = _assertion_check([part], {})
    assert check is None and "schema cannot be read" in notes[0]
    schema = '{"type": "object", "required": ["name"]}'
    part = {"assertion": {"type": "is-json", "value": schema}, "pass": False}
    check, notes = _assertion_check([part], {})
    assert check is not None and notes == []
    assert check(_good_call('{"name": "x"}'))[0] is True
    assert check(_good_call('{"age": 3}'))[0] is False


# logs, reports and the command line


def test_a_log_with_only_a_cut_line_is_an_error(tmp_path: Path) -> None:
    from counterfix.runtime.report import load_log

    path = tmp_path / "calls.jsonl"
    path.write_text('{"model": "m", "mess', encoding="utf-8")
    with pytest.raises(ValueError, match="cut short"):
        load_log(path)


def test_an_incomplete_check_is_named_next_to_the_findings() -> None:
    report = counterfix.diagnose(cut_off(), judge=DeadJudge())
    assert "F1" in report.explain() and "incomplete: " in report.explain()


def test_a_named_function_is_loaded_or_refused_with_a_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from counterfix._internal.loading import load_callable

    (tmp_path / "cf_named_mod.py").write_text("LIMIT = 3\ndef go():\n    return 1\n", "utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(tmp_path)])
    assert load_callable("cf_named_mod:go")() == 1  # a module in the current folder
    with pytest.raises(ValueError, match="not callable"):
        load_callable("cf_named_mod:LIMIT")
    with pytest.raises(ValueError, match="module:function"):
        load_callable("cf_named_mod")


def test_an_exported_case_that_cannot_be_checked_never_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from counterfix.testing import run_case

    monkeypatch.setenv("CI", "true")
    case = _judged_case(tmp_path)
    good = Scripted(lambda m, p: ("It is 330 metres tall.", "stop"))
    with pytest.raises(pytest.fail.Exception, match="could not be checked"):
        run_case(case, caller=good, judge=DeadJudge())
    # fixed with a check in the user's own session: the case cannot say where it is
    with pytest.raises(pytest.fail.Exception, match="your check my_check"):
        run_case({**case, "check_name": "my_check"}, caller=good)
    case["needs_judge"], case["provider"], case["spec"] = False, None, None
    monkeypatch.delenv("COUNTERFIX_CALLER", raising=False)
    with pytest.raises(pytest.fail.Exception, match="cannot run case"):
        run_case(case)


def test_compare_with_a_model_keeps_going_when_one_call_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from counterfix.cli import main, models
    from counterfix.core.caller import DailyLimitError

    log = tmp_path / "calls.jsonl"
    rows = [cut_off().model_dump_json() for _ in range(3)] + [_good_call().model_dump_json()]
    log.write_text("\n".join(rows) + "\n", encoding="utf-8")
    replies: list[Any] = []

    class Model:
        def complete(self, messages: Any, **params: Any) -> CallRecord:
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return CallRecord(
                model="n",
                messages=messages,
                params=params,
                response_text=reply,
                finish_reason="stop" if reply != "Mercury" else "length",
            )

    monkeypatch.setattr(models, "_rerun_caller", lambda spec: Model())
    command = ["compare", str(log), "--model", "groq:n"]

    replies[:] = [ConnectionError("blip"), "Mercury ... Neptune.", "Mercury", "Mercury"]
    assert main(command) == 0
    out = capsys.readouterr().out
    assert "1 fixed, 1 still failing, 1 new failure, 0 ok, 1 not re-run" in out

    replies[:] = [DailyLimitError("quota used up")]  # no point in asking three more times
    assert main(command) == 2
    assert "1 not re-run" in capsys.readouterr().out and replies == []

    log.write_text("not a log\n", encoding="utf-8")
    assert main(command) == 2
    assert "not a call record" in capsys.readouterr().out


def test_export_tests_writes_the_cases_it_was_asked_for(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from counterfix.cli import main

    record = cut_off()
    record.provider = "groq"
    row = {
        "record": record.model_dump(mode="json"),
        "fix": {"name": "raise_max_tokens", "failure_type": "F1"},
    }
    fixes = tmp_path / "fixes.jsonl"
    fixes.write_text(json.dumps(row) + '\n{"record": {"mod', encoding="utf-8")  # one cut line
    assert main(["export-tests", str(fixes), "--out", str(tmp_path / "test_x.py")]) == 0
    assert "Wrote 1 case(s)" in capsys.readouterr().out
    assert (tmp_path / "test_x.json").is_file()


def test_a_process_that_survives_the_kill_does_not_hang_the_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    from counterfix.detect.code import sandbox

    class Survivor:
        pid, returncode = 1, None

        def communicate(self, timeout: float | None = None) -> Any:
            assert timeout is not None  # waiting with no limit would hang for ever
            raise subprocess.TimeoutExpired("python", timeout)

    monkeypatch.setattr(sandbox.subprocess, "Popen", lambda *a, **kw: Survivor())
    monkeypatch.setattr(sandbox, "_kill", lambda proc: None)
    result = sandbox.run_python("pass", timeout=0.1, allow=True, sandbox="subprocess")
    assert result.status == "timeout" and result.stdout == ""


def test_an_eval_file_says_when_the_judge_failed_on_a_failed_case(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from counterfix.cli import main, results
    from counterfix.integrations.eval_results import read_results

    monkeypatch.setattr(results, "_cli_judge", lambda choice: DeadJudge())
    path = Path(__file__).parent / "data" / "eval_results" / "promptfoo.json"
    case = read_results(path)[0]
    case.record = _good_call()  # nothing for a live check to find
    monkeypatch.setattr(results, "_cases", lambda args: [case])
    main(["diagnose", str(path), "--judge", "groq"])
    out = capsys.readouterr().out
    assert "could not be completed (judge failed" in out and "no cause found" not in out
