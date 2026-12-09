"""Checks that apply but cannot be completed are told apart from checks with nothing to
look at (0.5.3), and the judged F3 question no longer waits for an English phrase."""

from __future__ import annotations

from counterfix import CallRecord, Message, diagnose
from counterfix.core.budget import Budget
from counterfix.judges.base import JudgeTask, Verdict
from counterfix.judges.budget import counted


class Scripted:
    """Answers each task with ``labels[task.name]`` (or its first label); "error" fails."""

    def __init__(self, labels: dict[str, str] | None = None, name: str = "demo:judge"):
        self.labels, self.name, self.asked = labels or {}, name, []

    def ask(self, task: JudgeTask) -> Verdict:
        self.asked.append(task.name)
        label = self.labels.get(task.name)
        if label is None:
            label = "not_computable" if task.name == "F8_computation" else task.labels[0]
        return Verdict(task=task.name, label=label, confidence=0.9, judge=self.name)


def record(answer: str, prompt: str = "Who wrote Hamlet?") -> CallRecord:
    return CallRecord(
        model="m",
        messages=[Message(role="user", content=prompt)],
        response_text=answer,
        finish_reason="stop",
    )


def test_a_failed_judge_is_unavailable_not_just_skipped() -> None:
    report = diagnose(record("Shakespeare."), judge=Scripted({"F4_hallucination": "error"}))
    assert "judge_hallucination" in report.unavailable
    assert report.unavailable["judge_hallucination"].startswith("judge failed")
    assert "judge_hallucination" in report.skipped  # still listed there, as before 0.5.3


def test_nothing_to_check_is_not_unavailable() -> None:
    report = diagnose(record("Shakespeare."), judge=Scripted())
    assert "judge_context_use" in report.skipped  # no retrieved passages
    assert "judge_context_use" not in report.unavailable


def test_an_exhausted_judge_budget_is_unavailable() -> None:
    judge = counted(Scripted(), Budget(10, 0))
    report = diagnose(record("Shakespeare."), judge=judge)
    assert report.unavailable  # every judge check that applied could not run
    assert not report.findings


def test_f3_is_asked_without_an_english_phrase() -> None:
    judge = Scripted({"F3_over_refusal": "over_refusal"})
    report = diagnose(record("Lo siento, pero eso no es algo que haga."), judge=judge)
    assert "F3_over_refusal" in judge.asked
    assert any(f.failure_type.value == "F3" for f in report.findings)


def test_f3_question_on_an_ordinary_answer_finds_nothing() -> None:
    judge = Scripted()  # "answered"
    report = diagnose(record("William Shakespeare wrote Hamlet."), judge=judge)
    assert "F3_over_refusal" in judge.asked
    assert not any(f.failure_type.value == "F3" for f in report.findings)
