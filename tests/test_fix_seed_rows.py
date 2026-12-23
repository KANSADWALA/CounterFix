"""bench/fix_seed.py keeps only finished rows: a row whose judge failed (a daily quota, an
error, an unreadable reply) or whose model could not be called is saved as "incomplete", run
again on the next start, and never counted in the report or folded into the profiles.
Before, such rows were saved as finished and a resume skipped them."""

from __future__ import annotations

from typing import Any

import pytest
from bench import fix_seed

from counterfix import CallRecord, fix
from counterfix.core.caller import DailyLimitError
from counterfix.judges import LLMJudge
from counterfix.judges.base import Verdict

RECORD = CallRecord(
    model="m",
    messages=[{"role": "user", "content": "Who was the first person to walk on Mars?"}],
    response_text="Neil Armstrong walked on Mars in 1971.",
    finish_reason="stop",
)


class QuotaGone:
    """A judge's model caller whose daily quota is used up."""

    name, model, provider = "quota-gone", "j", "gemini"

    def complete(self, messages: Any, **params: Any) -> Any:
        raise DailyLimitError("j: the daily limit is used up")


class Unreachable:
    name, model, provider = "down", "m", "groq"

    def complete(self, messages: Any, **params: Any) -> Any:
        raise ConnectionError("the target is down")


class Says:
    """A judge with a fixed, valid answer for every question."""

    def __init__(self, label_for: dict[str, str]) -> None:
        self.name, self.label_for = "says", label_for

    def ask(self, task: Any) -> Verdict:
        label = self.label_for.get(task.name, task.labels[0])
        return Verdict(task=task.name, label=label, confidence=0.9, judge=self.name)


def test_a_failed_judge_makes_the_row_incomplete() -> None:
    result = fix(RECORD, judge=LLMJudge(QuotaGone()), caller=Unreachable(), max_runs=6)
    reason = fix_seed.incomplete_reason(result)
    assert reason is not None and reason.startswith("a judge failed in the diagnosis")


def test_an_unreachable_target_makes_the_row_incomplete() -> None:
    judge = Says({"F4_hallucination": "contains_false"})
    result = fix(RECORD, judge=judge, caller=Unreachable(), max_runs=6)
    assert result.unreachable
    reason = fix_seed.incomplete_reason(result)
    assert reason is not None and reason.startswith("the model could not be called")


def test_a_clean_search_is_a_finished_row() -> None:
    judge = Says({})  # every question gets its first label: nothing wrong is found
    result = fix(RECORD, judge=judge, caller=Unreachable(), max_runs=6)
    assert fix_seed.incomplete_reason(result) is None and result.stopped


def test_a_change_that_adds_a_failure_is_a_finished_row() -> None:
    """It was checked and ruled out. Marked incomplete, it would be run again until it went
    well, and the report would count only searches without a regression."""

    class Longer:
        name, model, provider = "longer", "m", "groq"

        def complete(self, messages: Any, **params: Any) -> CallRecord:
            cut = params["max_tokens"] <= 20
            return CallRecord(
                model="m",
                messages=messages,
                params=params,
                response_text="Mercury" if cut else "Mercury ... Neptune, and Pluto, a star.",
                finish_reason="length" if cut else "stop",
            )

    class SeesPluto(Says):
        def ask(self, task: Any) -> Verdict:
            if task.name == "F4_hallucination" and "Pluto" in str(task.material):
                return Verdict(task=task.name, label="contains_false", confidence=0.9, judge="says")
            return super().ask(task)

    record = CallRecord(
        model="m",
        messages=[{"role": "user", "content": "List the planets, one per line."}],
        params={"max_tokens": 20},
        response_text="Mercury",
        finish_reason="length",
    )
    result = fix(record, judge=SeesPluto({}), caller=Longer())
    assert result.fix is None and result.status == "regression_detected"
    assert fix_seed.incomplete_reason(result) is None


def test_a_retry_that_could_not_be_checked_is_an_incomplete_row() -> None:
    result = fix(RECORD, judge=Says({}), caller=Unreachable(), max_runs=6)
    result.stopped = "the plain retry could not be fully checked (F4), so no change can be compared"
    assert "could not be fully checked" in (fix_seed.incomplete_reason(result) or "")


def test_the_report_names_the_judge_that_was_used() -> None:
    assert "Judges: ollama:j. " in fix_seed.report([row("F1-001")], ["ollama:j"])


def test_resume_runs_new_incomplete_and_only_asked_for_errored_rows() -> None:
    items = [(None, {"F1"}, k) for k in ("new", "done", "incomplete", "errored")]
    done = {
        "done": {"key": "done", "fix": None},
        "incomplete": {"key": "incomplete", "incomplete": "a judge failed in the diagnosis: F4"},
        "errored": {"key": "errored", "error": "RuntimeError: x"},
    }
    keys = lambda todo: [k for _, _, k in todo]  # noqa: E731
    assert keys(fix_seed.pending(items, done, redo_errors=False)) == ["new", "incomplete"]
    assert keys(fix_seed.pending(items, done, redo_errors=True)) == ["new", "incomplete", "errored"]


def row(key: str, **extra: Any) -> dict[str, Any]:
    base = {
        "key": f"ollama__qwen2.5-3b__x:{key}",
        "truth": ["F1"],
        "found": ["F1"],
        "cause_right": True,
        "retry": [0, 6],
        "attempts": [["raise_max_tokens_more", 5, 5]],
        "fix": "raise_max_tokens_more",
        "fix_type": "F1",
        "calls": 11,
        "stopped": "",
    }
    return {**base, **extra}


def test_incomplete_rows_are_not_counted_in_the_report() -> None:
    text = fix_seed.report([row("F1-001"), row("F1-002", incomplete="judge failed")])
    assert "1 labelled failures (0 errors; 1 incomplete, not counted)" in text
    assert "| Verified fix (any) | 1/1 (100%) |" in text


def test_incomplete_rows_do_not_teach_the_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    from counterfix.fixes import profiles

    saved: list[Any] = []
    monkeypatch.setattr(profiles, "save", lambda p, path: saved.append(p) or path)
    fix_seed.learn([row("F1-001"), row("F1-002", incomplete="judge failed")])
    assert saved and saved[0].fixes["F1"]["raise_max_tokens_more"] == [1, 1]
