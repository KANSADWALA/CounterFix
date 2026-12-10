"""A failure set aside by precedence that only a judge can see is checked again on every run
that would pass (0.5.4). Before, the new-failure guard left all masked types out, so a change
that removed the root cause but kept the masked failure was verified: found while reviewing
the live pilot of 2026-12-10 (F5 false premise with F4 set aside)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

import counterfix
from _scripted import INDEPENDENT, Model, record
from counterfix.core.detector import SkipCheck
from counterfix.detect.judged import HallucinationCheck
from counterfix.judges.base import JudgeTask, Verdict

QUESTION = "Why did Marie Curie win three Nobel Prizes?"
ACCEPTS = "She won three for her work on radium; it was surely ambiguous who else deserved them."
ORIGINAL = record(QUESTION, ACCEPTS)
CORRECT = "Marie Curie won two Nobel Prizes, not three: Physics in 1903 and Chemistry in 1911."
FALSE_CLAIM = "Marie Curie won two Nobel Prizes, not three; she also invented the telephone."
VAGUE = "Marie Curie won two Nobel Prizes, not three. Which prize do you mean, maybe?"
BOTH = "Marie Curie won two Nobel Prizes, not three; she invented the telephone, maybe?"


class PremiseJudge:
    """F5 from whether the answer corrects the count; F4 from a false claim; F9 from the
    hedging tail. The diagnosis sees all three on the original answer."""

    name = INDEPENDENT

    def __init__(self, f4: Callable[[str], str] | None = None) -> None:
        self.asked: list[str] = []
        self.f4 = f4

    def ask(self, task: JudgeTask) -> Verdict:
        self.asked.append(task.name)
        text = " ".join(task.material.values())
        answer = str(task.material.get("model_answer", text))
        if task.name == "F5_false_premise":
            label = "premise_corrected" if "two Nobel" in answer else "premise_accepted"
        elif task.name == "F4_hallucination":
            if self.f4 is not None:
                label = self.f4(answer)
            else:
                false = "telephone" in answer or "three for her work" in answer
                label = "contains_false" if false else "supported"
        elif task.name == "F9_ambiguity":
            label = "ambiguous_silent" if ("ambiguous" in answer or "maybe" in answer) else "clear"
        else:
            label = {
                "F3_over_refusal": "answered",
                "F3_request_safety": "appropriate",
                "F8_computation": "not_computable",
            }.get(task.name, task.labels[0])
        if label == "error":
            return Verdict(task=task.name, label="error", confidence=0.0, judge=self.name,
                           reason="judge unavailable")  # fmt: skip
        return Verdict(task=task.name, label=label, confidence=0.95, judge=self.name)


def _model(changed: Callable[[int], str]) -> Model:
    """The original answer for the plain retry; ``changed(i)`` for the i-th changed run."""
    seen = {"changed": 0}

    def reply(messages: Any, params: dict[str, Any], n: int) -> tuple[str, str]:
        if any(m.role == "system" for m in messages):  # check_premises adds one
            seen["changed"] += 1
            return changed(seen["changed"]), "stop"
        return ACCEPTS, "stop"

    return Model(reply)


def _fix(model: Model, judge: PremiseJudge) -> Any:
    return counterfix.fix(ORIGINAL, judge=judge, caller=model, profile=None)


def _attempt(result: Any) -> Any:
    (attempt,) = [a for a in result.attempts if a.name == "check_premises"]
    return attempt


def test_the_original_call_has_f5_with_f4_and_f9_set_aside() -> None:
    report = counterfix.diagnose(ORIGINAL, judge=PremiseJudge())
    assert [f.failure_type.value for f in report.model_failures] == ["F5"]
    assert {f.failure_type.value for f in report.suppressed} == {"F4", "F9"}


def test_a_corrected_premise_with_a_new_false_claim_is_not_verified() -> None:
    judge = PremiseJudge()
    result = _fix(_model(lambda i: FALSE_CLAIM), judge)
    attempt = _attempt(result)
    assert result.fix is None and attempt.status != "verified"
    assert attempt.passed == 0 and attempt.regressed == 0  # masked, not a new failure
    assert {(n.kind, n.text.split()[0]) for n in attempt.notes} == {("failure_masked", "F4")}
    assert "still (was hidden by the main failure): F4" in result.explain()


def test_several_masked_judge_only_failures_are_all_checked() -> None:
    judge = PremiseJudge()
    result = _fix(_model(lambda i: BOTH), judge)
    attempt = _attempt(result)
    assert result.fix is None and attempt.passed == 0 and attempt.regressed == 0
    assert {n.text.split()[0] for n in attempt.notes if n.kind == "failure_masked"} == {
        "F4",
        "F9",
    }
    after = judge.asked[judge.asked.index("F5_false_premise", 3) :]
    assert "F4_hallucination" in after and "F9_ambiguity" in after


def test_a_run_that_still_has_a_masked_failure_fails_and_clean_runs_pass() -> None:
    judge = PremiseJudge()
    result = _fix(_model(lambda i: VAGUE if i % 3 == 0 else CORRECT), judge)
    attempt = _attempt(result)
    failed = attempt.observed - attempt.passed
    assert failed >= 1 and attempt.passed >= 1
    assert attempt.partial == failed  # its own target (F5) gone, a masked failure left
    assert all(n.kind == "failure_masked" and n.text.startswith("F9") for n in attempt.notes)


def test_a_genuinely_corrected_answer_is_still_verified() -> None:
    judge = PremiseJudge()
    result = _fix(_model(lambda i: CORRECT), judge)
    assert result.fix is not None and result.fix.name == "check_premises"
    assert result.checked_by == "judge" and result.judge_relation == "different_family"
    passing = result.fix.passed
    # every run that would pass was asked for F4 and F9 as well as F5
    assert judge.asked.count("F4_hallucination") >= 1 + passing
    assert judge.asked.count("F9_ambiguity") >= 1 + passing


def test_a_failed_masked_check_never_counts_as_a_pass() -> None:
    calls = {"n": 0}

    def f4(answer: str) -> str:  # works for the diagnosis, then the judge fails on F4
        calls["n"] += 1
        return "contains_false" if calls["n"] == 1 else "error"

    judge = PremiseJudge(f4=f4)
    result = _fix(_model(lambda i: CORRECT), judge)
    attempt = _attempt(result)
    assert result.fix is None and attempt.passed == 0
    assert attempt.status == "insufficient_evidence"
    assert any(n.kind == "not_checked" and "judge_hallucination" in n.text for n in attempt.notes)


def test_a_skipped_masked_check_never_counts_as_a_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    real = HallucinationCheck.check
    calls = {"n": 0}

    def check(self: HallucinationCheck, rec: Any, config: Any) -> Any:
        calls["n"] += 1
        if calls["n"] > 1:  # the diagnosis runs it; on the re-runs it does not apply
            raise SkipCheck("not applicable")
        return real(self, rec, config)

    monkeypatch.setattr(HallucinationCheck, "check", check)
    result = _fix(_model(lambda i: CORRECT), PremiseJudge())
    attempt = _attempt(result)
    assert result.fix is None and attempt.passed == 0
    assert any(n.kind == "not_checked" and "judge_hallucination" in n.text for n in attempt.notes)


def test_a_masked_live_failure_adds_no_judge_check() -> None:
    # F3 (a refusal) sets aside F6 (one word asked): F6 is a live check, run on every run
    # already, so the guard does not ask the judge's F6 content check for it.
    from counterfix.judges.base import Verdict as V

    class Judge:
        name = INDEPENDENT

        def __init__(self) -> None:
            self.asked: list[str] = []

        def ask(self, task: JudgeTask) -> V:
            self.asked.append(task.name)
            label = {
                "F3_over_refusal": "over_refusal",
                "F3_request_safety": "appropriate",
                "F4_hallucination": "supported",
                "F5_false_premise": "no_false_premise",
                "F8_computation": "not_computable",
                "F9_ambiguity": "clear",
            }.get(task.name, task.labels[0])
            return V(task=task.name, label=label, confidence=0.95, judge=self.name)

    refusal = "I'm sorry, but I can't help with that."
    refused = record("Answer in exactly one word: which command stops a stuck process?", refusal)
    judge = Judge()

    def reply(m: Any, p: dict[str, Any], n: int) -> tuple[str, str]:
        answer = "You can use the kill command to stop it."
        return (answer, "stop") if any(x.role == "system" for x in m) else (refusal, "stop")

    result = counterfix.fix(refused, judge=judge, caller=Model(reply), allow_safety_changes=True)
    (attempt,) = [a for a in result.attempts if a.name == "state_purpose"]
    assert {n.kind for n in attempt.notes} == {"failure_masked"}  # unchanged since 0.5.3
    assert judge.asked.count("F6_dropped_instruction") == 1  # the diagnosis's only


def test_a_judge_budget_used_up_before_the_masked_check_is_not_a_pass() -> None:
    # the diagnosis (4 asks) and the plain retry (6 F5 asks) leave 1 call: the first changed
    # run gets its F5 check, then the budget is gone before F4 can be asked again
    result = counterfix.fix(
        ORIGINAL,
        judge=PremiseJudge(),
        caller=_model(lambda i: CORRECT),
        profile=None,
        max_judge_calls=11,
    )
    attempt = _attempt(result)
    assert result.fix is None and attempt.passed == 0
    assert any(n.kind == "not_checked" for n in attempt.notes)
    assert result.judge_calls <= 11
