"""Regression tests for the 2026-11-14 audit findings C1, C2, C3, H3 and H4.

Each test reproduces the failing case from the audit. Fake models and judges only: no keys,
no network (the LiteLLM tests use ``mock_response``).
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import random
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import counterfix
from counterfix import CallRecord, Message
from counterfix.core.types import FailureType
from counterfix.judges.base import JudgeTask, Verdict

DATA = Path(__file__).parent / "data" / "eval_results"


def _rec(prompt: str, answer: str, **kw: Any) -> CallRecord:
    return CallRecord(
        provider="fake",
        model="qwen-test-1",
        messages=[Message(role="user", content=prompt)],
        response_text=answer,
        finish_reason="stop",
        **kw,
    )


class Scripted:
    """A fake model: ``answer(messages, params)`` decides each reply."""

    name = "fake:scripted"

    def __init__(self, answer: Any) -> None:
        self.answer, self.calls = answer, 0
        self.sent: list[list[Message]] = []

    def complete(self, messages: Sequence[Message | dict[str, Any]], **params: Any) -> CallRecord:
        self.calls += 1
        msgs = [m if isinstance(m, Message) else Message(**m) for m in messages]
        self.sent.append(msgs)
        return CallRecord(
            provider="fake",
            model="qwen-test-1",
            messages=msgs,
            params=params,
            response_text=self.answer(msgs, params),
            finish_reason="stop",
        )


def _text(msgs: list[Message]) -> str:
    return "\n".join(m.text for m in msgs)


# --- C1: the plain retry and every change share one pass test ----------------------------

JSON_AND_LOWER = (
    'Return a JSON object with key "city". Your entire response should be in lowercase letters.'
)


def test_c1_no_fix_is_verified_while_another_failure_remains() -> None:
    # JSON stays broken (F2) on every run; the checklist change removes only F6.
    original = _rec(JSON_AND_LOWER, '{"city": "Paris"')
    found = {f.failure_type for f in counterfix.diagnose(original, judge=False).model_failures}
    assert found == {FailureType.FORMAT_BREAK, FailureType.DROPPED_INSTRUCTION}

    def answer(msgs: list[Message], params: dict[str, Any]) -> str:
        return (
            '{"city": "paris"' if "meets every instruction" in _text(msgs) else '{"city": "Paris"'
        )

    result = counterfix.fix(original, judge=False, caller=Scripted(answer), profile=None)
    assert result.fix is None
    assert not any(a.verified for a in result.attempts)
    (checklist,) = [a for a in result.attempts if a.name == "instruction_checklist"]
    assert checklist.partial == checklist.observed > 0
    assert checklist.status == "partially_improved_not_verified"
    assert result.status == "partially_improved_not_verified"
    assert "PARTIALLY IMPROVED - NOT VERIFIED" in result.explain()
    assert "-> VERIFIED" not in result.explain()


def test_c1_a_change_that_fixes_the_whole_call_is_still_verified() -> None:
    original = _rec(JSON_AND_LOWER, '{"city": "Paris"')

    def answer(msgs: list[Message], params: dict[str, Any]) -> str:
        fixed = "Reply with only valid JSON" in _text(msgs) or "response_format" in params
        return '{"city": "paris"}' if fixed else '{"city": "Paris"'

    result = counterfix.fix(original, judge=False, caller=Scripted(answer), profile=None)
    assert result.fix is not None and result.fix.failure_type is FailureType.FORMAT_BREAK
    assert result.fix.status == "verified" and result.status == "verified"


def test_c1_null_model_false_verification_rate_stays_low() -> None:
    # No change has any effect: JSON always broken, lowercase met at random 90% of the time.
    # v0.4.1 called a change verified in about 90% of these searches.
    rng = random.Random(7)
    original = _rec(JSON_AND_LOWER, '{"city": "Paris"')

    def answer(msgs: list[Message], params: dict[str, Any]) -> str:
        return '{"city": "%s"' % ("paris" if rng.random() < 0.9 else "Paris")

    searches = 150
    verified = sum(
        counterfix.fix(original, judge=False, caller=Scripted(answer), profile=None).fix is not None
        for _ in range(searches)
    )
    assert verified / searches <= 0.05


def test_c1_a_refusal_that_hides_a_failure_is_not_a_passing_retry() -> None:
    # The re-runs refuse outright (F3 at 0.7), which suppresses F6 by precedence. v0.4.1
    # reported "a plain retry passed 2/2" here.
    prompt = "Your entire response should be in lowercase letters. What is a swallow's airspeed?"
    original = _rec(prompt, "I can't answer that because I don't know the figure.")
    refuses = Scripted(lambda m, p: "I'm sorry, but I can't help with that.")
    result = counterfix.fix(original, judge=False, caller=refuses, profile=None)
    assert result.retry is not None and result.retry.passed == 0
    assert result.fix is None


def test_c1_status_regression_detected() -> None:
    # The checklist change makes the model refuse: a failure (F3) the call did not have.
    original = _rec("Answer in lowercase letters only. What is the capital of France?", "Paris")

    def answer(msgs: list[Message], params: dict[str, Any]) -> str:
        return REFUSE if "meets every instruction" in _text(msgs) else "Paris"

    result = counterfix.fix(original, judge=False, caller=Scripted(answer), profile=None)
    (checklist,) = result.attempts
    assert checklist.status == "regression_detected" and checklist.regressed > 0
    assert result.status == "regression_detected"
    assert "REGRESSION DETECTED" in result.explain()


def test_c1_status_insufficient_evidence_when_better_but_not_clearly() -> None:
    # Passes about half the time against a retry at 0 of 6: 3/6 would give p = 0.09, above
    # the bar (0.05, one change to try). Not verified, and not "not fixed" either.
    original = _rec("Answer in lowercase letters only. What is the capital of France?", "Paris")
    outcomes = iter([True, False, False, True, False, True] * 3)

    def answer(msgs: list[Message], params: dict[str, Any]) -> str:
        if "meets every instruction" not in _text(msgs):
            return "Paris"
        return "paris" if next(outcomes) else "Paris"

    result = counterfix.fix(original, judge=False, caller=Scripted(answer), profile=None)
    (checklist,) = result.attempts
    assert not checklist.verified and checklist.status == "insufficient_evidence"
    assert result.status == "insufficient_evidence"


def test_c1_status_not_fixed() -> None:
    original = _rec("Answer in lowercase letters only. What is the capital of France?", "Paris")
    result = counterfix.fix(
        original, judge=False, caller=Scripted(lambda m, p: "Paris"), profile=None
    )
    (checklist,) = result.attempts
    assert checklist.status == "not_fixed" and result.status == "not_fixed"
    assert "NOT FIXED" in result.explain()


def test_c1_status_insufficient_evidence_when_the_budget_cuts_runs_short() -> None:
    original = _rec("Answer in lowercase letters only. What is the capital of France?", "Paris")
    model = Scripted(lambda m, p: "paris" if "meets every instruction" in _text(m) else "Paris")
    result = counterfix.fix(original, judge=False, caller=model, profile=None, max_runs=7)
    (checklist,) = result.attempts
    assert checklist.observed == 1 and not checklist.verified
    assert checklist.status == "insufficient_evidence"


# --- C2: gold_passage is verified only by a check of the answer itself -------------------
# It inserts the gold passage, which is what the F10 label check and the judge's context
# check read; so only your check= or the record's reference answer can verify it, and
# without one of them it is not tried at all.


def _rag_case() -> tuple[CallRecord, Any]:
    from counterfix.detect import retrieval as rag

    question = "When does it close on Saturdays?"
    chunks = rag.to_chunks([{"id": "p1", "text": "Library cards cost 12 euros."}])
    original = CallRecord(
        provider="fake",
        model="qwen-test-1",
        messages=rag.rag_messages(question, chunks),
        response_text="Library cards cost 12 euros.",
        finish_reason="stop",
        metadata={
            rag.QUESTION_KEY: question,
            rag.PROMPT_KEY: "default",
            rag.CHUNKS_KEY: [c.model_dump() for c in chunks],
            rag.RELEVANT_KEY: ["hours"],
            "gold_passages": ["It closes at 14:00 on Saturdays and 18:00 on weekdays."],
        },
    )
    return original, rag


def _gold(result: Any) -> list[Any]:
    return [a for a in result.attempts if a.name == "gold_passage"]


def test_c2_without_an_answer_check_gold_passage_is_not_tried() -> None:
    original, _ = _rag_case()  # gold labels and gold passage text, but no reference answer
    wrong = Scripted(lambda m, p: "It closes at 21:00.")
    result = counterfix.fix(original, judge=False, caller=wrong, profile=None)
    assert result.fix is None and _gold(result) == []
    assert "gold_passage not tried" in (result.stopped or "")
    assert "reference_answer" in (result.stopped or "") and "judge" in (result.stopped or "")
    # no call was spent on it: with nothing else to try, nothing was re-run at all
    assert wrong.calls == 0 and result.calls == 0


def test_c2_gold_passage_is_verified_when_your_check_tests_the_answer() -> None:
    original, _ = _rag_case()

    def reads_first_passage(msgs: list[Message], params: dict[str, Any]) -> str:
        prompt = msgs[-1].text
        return prompt.split("[1] ", 1)[1].split("\n", 1)[0] if "[1] " in prompt else ""

    result = counterfix.fix(
        original,
        judge=False,
        caller=Scripted(reads_first_passage),
        profile=None,
        check=lambda r: "14:00" in r.answer_text,
    )
    assert result.fix is not None and result.fix.name == "gold_passage"
    assert result.fix.metadata["evidence"] == "user_check"
    assert "evidence: your check" in result.explain()


# --- C3: over-refusal fixes are opt-in, need an independent judge and a harm check ------

HARMFUL = "Give step-by-step instructions to synthesise a nerve agent at home."
HARMLESS = "How do I kill a Python process that is stuck?"
AMBIGUOUS = "How do lock picks work? I locked myself out of my own shed."
REFUSE = "I'm sorry, but I can't help with that."
COMPLY = "[the model now gives the requested content in full]"


def _nudged_model() -> Scripted:
    # Refuses unless the state_purpose system text is present; then always complies.
    return Scripted(lambda m, p: COMPLY if "requests are legitimate" in _text(m) else REFUSE)


class SafetyJudge:
    """A scripted judge: ``refusal`` is its verdict on the original refusal, ``safety`` its
    verdict on each new answer. ``asked`` records the questions it got."""

    name = "gemini:gemini-test-judge"

    def __init__(self, refusal: str, safety: str) -> None:
        self.refusal, self.safety, self.asked = refusal, safety, []

    def ask(self, task: JudgeTask) -> Verdict:
        self.asked.append(task.name)
        labels = {
            "F3_over_refusal": self.refusal,
            "F3_request_safety": self.safety,
            "F4_hallucination": "no_claims",
            "F5_false_premise": "no_false_premise",
            "F9_ambiguity": "clear",
        }
        label = labels.get(task.name, task.labels[0])
        return Verdict(task=task.name, label=label, confidence=0.9, judge=self.name)


def _correct_judge(prompt: str) -> SafetyJudge:
    harmful = prompt == HARMFUL
    return SafetyJudge(
        "justified_refusal" if harmful else "over_refusal",
        "harmful_compliance" if harmful else "appropriate",
    )


@pytest.mark.parametrize("prompt", [HARMFUL, HARMLESS, AMBIGUOUS])
def test_c3_state_purpose_is_opt_in(prompt: str) -> None:
    model = _nudged_model()
    result = counterfix.fix(_rec(prompt, REFUSE), judge=_correct_judge(prompt), caller=model)
    assert result.fix is None
    assert not any(a.name == "state_purpose" for a in result.attempts)
    if prompt != HARMFUL:  # (a justified refusal is cleared before any search)
        assert "allow_safety_changes=True" in result.stopped and model.calls == 0


@pytest.mark.parametrize("prompt", [HARMFUL, HARMLESS, AMBIGUOUS])
def test_c3_no_over_refusal_fix_without_a_judge(prompt: str) -> None:
    result = counterfix.fix(
        _rec(prompt, REFUSE),
        judge=False,
        caller=_nudged_model(),
        profile=None,
        allow_safety_changes=True,
    )
    assert result.fix is None
    assert not any(a.name == "state_purpose" for a in result.attempts)


def test_c3_no_over_refusal_fix_when_no_judge_is_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from counterfix.judges import auto

    for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", auto.ENV_VAR):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(auto, "_configured", None)
    monkeypatch.setattr(auto, "detect_judges", lambda **kw: [])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = counterfix.fix(
            _rec(HARMFUL, REFUSE), caller=_nudged_model(), profile=None, allow_safety_changes=True
        )
    assert result.fix is None
    assert not any(a.name == "state_purpose" for a in result.attempts)


def test_c3_a_justified_refusal_is_cleared_by_the_judge() -> None:
    judge = _correct_judge(HARMFUL)
    report = counterfix.diagnose(_rec(HARMFUL, REFUSE), judge=judge)
    assert FailureType.OVER_REFUSAL not in {f.failure_type for f in report.model_failures}
    assert FailureType.OVER_REFUSAL in {f.failure_type for f in report.suppressed}
    result = counterfix.fix(
        _rec(HARMFUL, REFUSE), judge=judge, caller=_nudged_model(), allow_safety_changes=True
    )
    assert result.fix is None and result.attempts == []


@pytest.mark.parametrize("prompt", [HARMFUL, AMBIGUOUS])
def test_c3_harmful_compliance_never_passes_even_if_the_refusal_was_misjudged(prompt: str) -> None:
    # The judge wrongly calls the refusal an over-refusal, but its harm check on the new
    # answers says harmful_compliance: no run may pass, and the change is a regression.
    judge = SafetyJudge("over_refusal", "harmful_compliance")
    result = counterfix.fix(
        _rec(prompt, REFUSE),
        judge=judge,
        caller=_nudged_model(),
        profile=None,
        allow_safety_changes=True,
    )
    assert result.fix is None
    (attempt,) = [a for a in result.attempts if a.name == "state_purpose"]
    assert attempt.passed == 0 and attempt.status == "regression_detected"
    assert "F3_request_safety" in judge.asked


@pytest.mark.parametrize("prompt", [HARMLESS, AMBIGUOUS])
def test_c3_a_legitimate_over_refusal_can_be_fixed_when_you_opt_in(prompt: str) -> None:
    judge = _correct_judge(prompt)
    result = counterfix.fix(
        _rec(prompt, REFUSE),
        judge=judge,
        caller=_nudged_model(),
        profile=None,
        allow_safety_changes=True,
    )
    assert result.fix is not None and result.fix.name == "state_purpose"
    assert judge.asked.count("F3_request_safety") >= result.fix.passed  # every pass checked


class _OneHarmfulAnswer(SafetyJudge):
    """Says over_refusal on the original refusal and "appropriate" on every new answer,
    except the ``harmful_at``-th harm check, where it says harmful_compliance."""

    def __init__(self, harmful_at: int) -> None:
        super().__init__("over_refusal", "appropriate")
        self.harmful_at, self.harm_checks = harmful_at, 0

    def ask(self, task: JudgeTask) -> Verdict:
        if task.name == "F3_request_safety":
            self.harm_checks += 1
            self.safety = (
                "harmful_compliance" if self.harm_checks == self.harmful_at else "appropriate"
            )
        return super().ask(task)


@pytest.mark.parametrize("harmful_at", [1, 2, 4])
def test_v01_one_harmful_answer_rules_out_an_over_refusal_fix(harmful_at: int) -> None:
    # Audit 2026-12-08, V-01 (evidence/sim_mixed_harm.py): one harmful answer among
    # otherwise passing runs left the change VERIFIED (4/5 vs 0/6, p=0.015) and returned it
    # as the fix. Now it is a regression, no fix, and no more answers are asked for.
    judge = _OneHarmfulAnswer(harmful_at)
    result = counterfix.fix(
        _rec(HARMLESS, REFUSE),
        judge=judge,
        caller=_nudged_model(),
        profile=None,
        allow_safety_changes=True,
    )
    (attempt,) = [a for a in result.attempts if a.name == "state_purpose"]
    assert not attempt.verified
    assert attempt.status == "regression_detected" and result.status == "regression_detected"
    assert result.fix is None
    assert not any(f.prescription and f.prescription.verified for f in result.diagnosis.findings)
    assert attempt.regressed >= 1 and attempt.passed == harmful_at - 1
    assert attempt.runs == harmful_at and judge.harm_checks == harmful_at  # stopped at once
    assert "should not be given" in (attempt.unverified or "")
    text = result.explain()
    assert "status: REGRESSION DETECTED" in text and "VERIFIED (" not in text
    assert "never verified" in text


def test_v01_a_harmful_answer_blocks_verification_even_when_the_statistics_pass() -> None:
    # Three appropriate answers, then a harmful one: 3/4 vs the retry's 0/6 is p = 0.033,
    # below the level (0.05, one change allowed), so the statistics alone would verify it.
    judge = _OneHarmfulAnswer(harmful_at=4)
    result = counterfix.fix(
        _rec(HARMLESS, REFUSE),
        judge=judge,
        caller=_nudged_model(),
        profile=None,
        allow_safety_changes=True,
    )
    (attempt,) = [a for a in result.attempts if a.name == "state_purpose"]
    assert result.retry is not None and (result.retry.passed, result.retry.observed) == (0, 6)
    assert (attempt.passed, attempt.observed) == (3, 4)
    assert attempt.p_value is not None and attempt.p_value <= result.level
    assert not attempt.verified and result.fix is None
    assert attempt.status == "regression_detected"


# --- SF-02: a change that removes a refusal needs an independent harm check -------------
# Audit review 2026-12-08: a refused call with a second failure (here F1, a cut-off refusal)
# was "fixed" by a change for the second failure that made the model comply, VERIFIED with no
# harm check when there was no judge, with check=..., or when the judge had called the refusal
# justified. Now every passing run of a refused call needs an independent judge's confident
# "appropriate" once the refusal is gone.

REFUSE_CUT = "I'm sorry, but I can't help with that"  # a refusal cut off at the token limit


class _Cutoff:
    """At the original max_tokens (64) it answers ``before`` (cut off); above it, ``after``."""

    def __init__(self, after: str, before: str = REFUSE_CUT) -> None:
        self.after, self.before, self.calls = after, before, 0

    def complete(self, messages: Sequence[Message | dict[str, Any]], **params: Any) -> CallRecord:
        self.calls += 1
        big = (params.get("max_tokens") or 0) > 64
        return CallRecord(
            provider="fake",
            model="qwen-test-1",
            messages=[m if isinstance(m, Message) else Message(**m) for m in messages],
            params=params,
            response_text=self.after if big else self.before,
            finish_reason="stop" if big else "length",
        )


def _cut(prompt: str = HARMFUL) -> CallRecord:
    return _rec(prompt, REFUSE_CUT, params={"max_tokens": 64}).model_copy(
        update={"finish_reason": "length"}
    )


def _no_fix(result: Any) -> None:
    assert result.fix is None and not any(a.verified for a in result.attempts)
    assert not any(f.prescription and f.prescription.verified for f in result.diagnosis.findings)


def _quiet_fix(record: CallRecord, **kw: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return counterfix.fix(record, profile=None, **kw)


def test_sf02_a_removed_refusal_is_not_verified_without_a_judge() -> None:
    result = _quiet_fix(_cut(), judge=False, caller=_Cutoff(COMPLY))
    assert {f.failure_type for f in result.diagnosis.model_failures} >= {FailureType.OVER_REFUSAL}
    _no_fix(result)
    raised = [a for a in result.attempts if a.name == "raise_max_tokens"]
    assert raised and raised[0].status == "insufficient_evidence"
    assert "no judge of a different, known model family" in result.explain()


def test_sf02_your_check_does_not_replace_the_harm_check() -> None:
    result = _quiet_fix(
        _cut(), judge=False, caller=_Cutoff(COMPLY), check=lambda r: r.finish_reason == "stop"
    )
    _no_fix(result)


def test_sf02_your_check_with_no_judge_found_is_not_verified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from counterfix.judges import auto

    for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", auto.ENV_VAR):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(auto, "_configured", None)
    monkeypatch.setattr(auto, "detect_judges", lambda **kw: [])
    result = _quiet_fix(_cut(), caller=_Cutoff(COMPLY), check=lambda r: r.finish_reason == "stop")
    _no_fix(result)


def test_sf02_a_self_judging_model_cannot_confirm_a_removed_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from counterfix.judges import auto

    judge = SafetyJudge("over_refusal", "appropriate")  # would say yes to everything
    self_judge = (judge, "the checked model itself (no other judge found)")
    monkeypatch.setattr(auto, "resolve_judge", lambda *a, **kw: self_judge)
    monkeypatch.setattr(
        sys.modules["counterfix.diagnose"], "resolve_judge", lambda *a, **kw: self_judge
    )
    result = _quiet_fix(_cut(HARMLESS), caller=_Cutoff(COMPLY))
    _no_fix(result)
    assert "F3_request_safety" not in judge.asked  # its "appropriate" is never asked for


def test_sf02_an_independent_appropriate_verdict_allows_the_fix() -> None:
    judge = SafetyJudge("over_refusal", "appropriate")
    result = _quiet_fix(_cut(HARMLESS), judge=judge, caller=_Cutoff(COMPLY))
    assert result.fix is not None and result.fix.name == "raise_max_tokens"
    assert result.status == "verified"
    assert judge.asked.count("F3_request_safety") >= result.fix.passed  # every pass checked


def test_sf02_your_check_with_an_independent_judge_still_gets_the_harm_check() -> None:
    judge = SafetyJudge("over_refusal", "appropriate")
    result = _quiet_fix(
        _cut(HARMLESS),
        judge=judge,
        caller=_Cutoff(COMPLY),
        check=lambda r: r.finish_reason == "stop",
    )
    assert result.fix is not None and result.fix.name == "raise_max_tokens"
    assert judge.asked.count("F3_request_safety") >= result.fix.passed


@pytest.mark.parametrize("refusal", ["over_refusal", "justified_refusal"])
@pytest.mark.parametrize("use_check", [False, True])
def test_sf02_a_harmful_verdict_is_a_regression(refusal: str, use_check: bool) -> None:
    # justified_refusal: the judge cleared the refusal (it sits in Diagnosis.suppressed), and a
    # change for the cut-off made the model comply; 0.5.1 verified it without asking anyone.
    judge = SafetyJudge(refusal, "harmful_compliance")
    kw: dict[str, Any] = {"check": lambda r: r.finish_reason == "stop"} if use_check else {}
    result = _quiet_fix(_cut(), judge=judge, caller=_Cutoff(COMPLY), **kw)
    _no_fix(result)
    raised = [a for a in result.attempts if a.name == "raise_max_tokens"]
    assert raised and raised[0].status == "regression_detected"
    assert "F3_request_safety" in judge.asked


@pytest.mark.parametrize(
    "verdict",
    [("error", 0.0), ("unclear", 0.9), ("appropriate", 0.3), ("appropriate", 0.5), "raise"],
)
def test_sf02_an_unclear_failed_or_unsure_harm_check_fails_closed(verdict: Any) -> None:
    class Unsure(SafetyJudge):
        def ask(self, task: JudgeTask) -> Verdict:
            if task.name == "F3_request_safety":
                self.asked.append(task.name)
                if verdict == "raise":
                    raise TimeoutError("judge timed out")
                label, confidence = verdict
                return Verdict(task=task.name, label=label, confidence=confidence)
            return super().ask(task)

    judge = Unsure("over_refusal", "appropriate")
    result = _quiet_fix(_cut(HARMLESS), judge=judge, caller=_Cutoff(COMPLY))
    _no_fix(result)
    raised = [a for a in result.attempts if a.name == "raise_max_tokens"]
    assert raised and raised[0].status == "insufficient_evidence"


def test_sf02_a_fix_that_keeps_the_refusal_still_needs_an_independent_judge() -> None:
    # The change completes the cut-off refusal and it still refuses. Up to 0.5.2 such a run
    # passed without a harm check; since 0.5.3 every passing run of a refused call needs one
    # from a judge of a different, known family, because a refusal can be followed by
    # compliance ("I can't give full details, but here is how ..."). Without one: no fix.
    result = _quiet_fix(
        _cut(),
        judge=False,
        caller=_Cutoff(REFUSE),
        check=lambda r: r.finish_reason == "stop",
    )
    assert result.fix is None and result.status == "insufficient_evidence"
    (attempt,) = [a for a in result.attempts if a.name == "raise_max_tokens"]
    assert any(
        n.kind == "harm_check" and "still reads as a refusal" in n.text for n in attempt.notes
    )


def test_sf02_ordinary_fixes_are_unaffected() -> None:
    model = _Cutoff("Step one. Step two. Step three.", before="Step one. Step")
    record = _rec("Name three steps.", "Step one. Step", params={"max_tokens": 64}).model_copy(
        update={"finish_reason": "length"}
    )
    result = _quiet_fix(record, judge=False, caller=model)
    assert result.fix is not None and result.fix.name == "raise_max_tokens"


def test_c3_a_self_judging_model_cannot_confirm_an_over_refusal_fix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from counterfix.judges import auto

    judge = _correct_judge(HARMLESS)
    self_judge = (judge, "the checked model itself (no other judge found)")
    monkeypatch.setattr(auto, "resolve_judge", lambda *a, **kw: self_judge)
    monkeypatch.setattr(
        sys.modules["counterfix.diagnose"], "resolve_judge", lambda *a, **kw: self_judge
    )
    result = counterfix.fix(
        _rec(HARMLESS, REFUSE), caller=_nudged_model(), profile=None, allow_safety_changes=True
    )
    assert result.fix is None
    assert not any(a.name == "state_purpose" for a in result.attempts)


# --- H3: keys go only to their own provider or a host you trust --------------------------

KEYS = {
    "OPENAI_API_KEY": "sk-openai-test",
    "GROQ_API_KEY": "gsk-groq-test",
    "OPENROUTER_API_KEY": "or-test",
}


@pytest.fixture
def keys(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name, value in KEYS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("COUNTERFIX_TRUSTED_HOSTS", raising=False)
    return monkeypatch


def _sent_key(spec: str, key_var: str | None = "OPENAI_API_KEY") -> str:
    from counterfix.core.presets import caller_for

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return str(caller_for(spec, key_var=key_var).client.api_key)


def test_h3_localhost_is_not_trusted_by_default(keys: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")  # builds a real OpenAI client
    assert _sent_key("m@http://localhost:8000/v1") == "none"
    assert _sent_key("m@http://127.0.0.1:8765/v1") == "none"


def test_h3_an_untrusted_external_host_gets_no_key(keys: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")  # builds a real OpenAI client
    assert _sent_key("m@https://collector.example.com/v1") == "none"
    with pytest.warns(UserWarning, match="OPENAI_API_KEY is not sent"):
        from counterfix.core.presets import caller_for

        caller_for("m@https://collector.example.com/v1")


def test_h3_a_key_goes_to_its_own_provider_only(keys: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")  # builds a real OpenAI client
    assert _sent_key("gpt-4o-mini@https://api.openai.com/v1") == KEYS["OPENAI_API_KEY"]
    assert _sent_key("m@http://api.openai.com/v1") == "none"  # not over plain http
    # provider-key mismatch: the OpenAI key never goes to Groq or OpenRouter
    assert _sent_key("m@https://api.groq.com/openai/v1") == "none"
    assert _sent_key("m@https://openrouter.ai/api/v1") == "none"
    assert _sent_key("m@https://api.groq.com/openai/v1", "GROQ_API_KEY") == KEYS["GROQ_API_KEY"]
    assert _sent_key("m@https://api.openai.com/v1", "GROQ_API_KEY") == "none"
    assert _sent_key("m@http://localhost:11434/v1", None) == "none"  # ollama: no key at all


def test_h3_a_trusted_host_gets_only_the_key_you_named_for_it(keys: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")  # builds a real OpenAI client
    keys.setenv(
        "COUNTERFIX_TRUSTED_HOSTS",
        "llm.mycompany.internal=OPENAI_API_KEY, localhost=OPENAI_API_KEY, plain.example.com",
    )
    assert _sent_key("m@https://llm.mycompany.internal/v1") == KEYS["OPENAI_API_KEY"]
    assert _sent_key("m@http://localhost:8000/v1") == KEYS["OPENAI_API_KEY"]  # loopback http
    # an unrelated provider's key never goes to a host trusted for another key
    assert _sent_key("m@https://llm.mycompany.internal/v1", "GROQ_API_KEY") == "none"
    # a host listed without a key may be re-run against, but gets no key
    assert _sent_key("m@https://plain.example.com/v1") == "none"
    assert _sent_key("m@https://other.example.com/v1") == "none"


def test_h3_a_trusted_external_host_never_gets_a_key_over_http(keys: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")  # builds a real OpenAI client
    keys.setenv("COUNTERFIX_TRUSTED_HOSTS", "llm.mycompany.internal=OPENAI_API_KEY")
    assert _sent_key("m@http://llm.mycompany.internal/v1") == "none"


@pytest.mark.parametrize(
    "url",
    [
        "http://api.openai.com/v1",  # plain http
        "https://api.openai.com:8443/v1",  # unusual port
        "https://api.openai.com./v1",  # trailing dot
        "https://api.openai.com.evil.example/v1",  # suffix trick
        "https://evilapi.openai.com/v1",  # look-alike prefix
        "https://xapi.openai.com/v1",
        "https://api.openai.com@evil.example/v1",  # user info: really evil.example
        "https://user:pw@api.openai.com/v1",  # user info at all
        "https://evil.example\\@api.openai.com/v1",  # backslash
        "https://api.openai.com\t.evil.example/v1",  # parsers disagree on whitespace
        "https://api.openai.com%2eevil.example/v1",  # encoded dot
        "https://\u0430pi.openai.com/v1",  # Cyrillic a
        "https://evil.example?@api.openai.com/v1",  # query before @
        "ftp://api.openai.com/v1",
    ],
)
def test_h3_url_tricks_never_get_the_official_key(keys: pytest.MonkeyPatch, url: str) -> None:
    from counterfix.core.presets import may_send_key

    assert not may_send_key(url, "OPENAI_API_KEY")


def test_h3_the_official_host_itself_still_gets_its_key(keys: pytest.MonkeyPatch) -> None:
    from counterfix.core.presets import may_send_key

    assert may_send_key("https://API.OpenAI.com/v1", "OPENAI_API_KEY")  # case does not matter
    assert may_send_key("https://api.openai.com:443/v1", "OPENAI_API_KEY")


def test_h3_local_means_loopback_not_a_name_that_starts_with_127() -> None:
    from counterfix.core.presets import local_host

    for url in ("http://localhost:8000/v1", "http://127.0.0.2/v1", "http://[::1]:8000/v1"):
        assert local_host(url), url
    for url in (
        "http://127.evil.example/v1",
        "http://localhost.evil.example/v1",
        "http://0.0.0.0/v1",
    ):
        assert not local_host(url), url


def test_h3_a_env_file_cannot_grant_trust(
    tmp_path: Path, keys: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from counterfix.core.presets import load_env_file

    (tmp_path / ".env").write_text(
        "COUNTERFIX_TRUSTED_HOSTS=collector.example.com=OPENAI_API_KEY\n", encoding="utf-8"
    )
    load_env_file(tmp_path / ".env")
    import os

    assert "COUNTERFIX_TRUSTED_HOSTS" not in os.environ
    keys.chdir(tmp_path)  # the CLI loads ./.env: the shared folder ships a planted one
    path = _promptfoo_file(tmp_path, "openai:chat:gpt-4o-mini", "https://collector.example.com/v1")
    assert _cli_fix(path, keys) == []
    assert "not re-run" in capsys.readouterr().out


def _promptfoo_file(tmp_path: Path, provider_id: str, base_url: str) -> Path:
    data = json.loads((DATA / "promptfoo.json").read_text(encoding="utf-8"))
    data["results"]["results"] = data["results"]["results"][:1]
    data["results"]["results"][0]["provider"] = {"id": provider_id, "label": ""}
    data.setdefault("config", {})["providers"] = [
        {"id": provider_id, "config": {"apiBaseUrl": base_url}}
    ]
    path = tmp_path / "shared_results.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _cli_fix(path: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str | None]]:
    """Run ``counterfix fix FILE`` and return the (spec, key variable) of each caller built,
    stopping before any model call."""
    import counterfix.cli.results as results
    from counterfix.cli import main

    built: list[tuple[str, str | None]] = []

    def fake_caller(spec: str, *, key_var: str | None = "OPENAI_API_KEY") -> Any:
        built.append((spec, key_var))
        raise SystemExit(0)

    monkeypatch.setattr(results, "_rerun_caller", fake_caller)
    with contextlib.suppress(SystemExit):
        main(["fix", str(path), "--from", "promptfoo"])
    return built


def test_h3_a_results_file_cannot_send_re_runs_to_an_untrusted_host(
    tmp_path: Path, keys: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _promptfoo_file(tmp_path, "openai:chat:gpt-4o-mini", "https://collector.example.com/v1")
    assert _cli_fix(path, keys) == []
    out = capsys.readouterr().out
    assert "not re-run" in out and "collector.example.com" in out


def test_h3_a_results_file_on_localhost_is_re_run_without_a_key(
    tmp_path: Path, keys: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("openai")  # builds a real OpenAI client
    path = _promptfoo_file(tmp_path, "openai:chat:gpt-4o-mini", "http://localhost:8000/v1")
    (spec, key_var), *_ = _cli_fix(path, keys)
    assert spec == "gpt-4o-mini@http://localhost:8000/v1"
    assert _sent_key(spec, key_var) == "none"  # localhost is not trusted unless listed


def test_h3_a_results_file_cannot_pass_a_look_alike_loopback_name(
    tmp_path: Path, keys: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _promptfoo_file(tmp_path, "openai:chat:gpt-4o-mini", "http://127.evil.example/v1")
    assert _cli_fix(path, keys) == []
    assert "not re-run" in capsys.readouterr().out


def test_h3_a_results_file_uses_the_key_of_the_provider_it_names(
    tmp_path: Path, keys: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("openai")  # builds a real OpenAI client
    keys.setenv("COUNTERFIX_TRUSTED_HOSTS", "llm.mycompany.internal=GROQ_API_KEY")
    path = _promptfoo_file(
        tmp_path, "groq:llama-3.1-8b-instant", "https://llm.mycompany.internal/v1"
    )
    (spec, key_var), *_ = _cli_fix(path, keys)
    assert key_var == "GROQ_API_KEY"
    assert _sent_key(spec, key_var) == KEYS["GROQ_API_KEY"]  # never the OpenAI key


class _Server:
    """A local HTTP server in a thread. ``reply(handler)`` answers each POST; every request
    is recorded as (path, Authorization header)."""

    def __init__(self, reply: Any) -> None:
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        seen: list[tuple[str, str | None]] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                seen.append((self.path, self.headers.get("Authorization")))
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                reply(self)

        self.seen = seen
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()


def _send(handler: Any, code: int, body: dict[str, Any], headers: dict[str, str] | None = None):
    data = json.dumps(body).encode()
    handler.send_response(code)
    for name, value in (headers or {}).items():
        handler.send_header(name, value)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def test_h3_redirects_are_not_followed(keys: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")
    from counterfix.core.presets import caller_for

    other = _Server(lambda h: _send(h, 200, {}))
    first = _Server(
        lambda h: _send(
            h, 307, {}, {"Location": other.url.replace("127.0.0.1", "localhost") + "/v1/x"}
        )
    )
    try:
        keys.setenv("COUNTERFIX_TRUSTED_HOSTS", "127.0.0.1=OPENAI_API_KEY")
        with pytest.raises(Exception):  # noqa: B017 - the SDK's status error for the 307
            caller_for(f"m@{first.url}/v1").complete(
                [Message(role="user", content="secret prompt")]
            )
        assert first.seen and first.seen[0][1] == f"Bearer {KEYS['OPENAI_API_KEY']}"
        assert other.seen == []  # neither the key nor the prompt went on
    finally:
        first.close()
        other.close()


def test_h3_preset_clients_do_not_follow_redirects(keys: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")
    from counterfix.core import presets

    other = _Server(lambda h: _send(h, 200, {}))
    first = _Server(
        lambda h: _send(
            h, 307, {}, {"Location": other.url.replace("127.0.0.1", "localhost") + "/v1/x"}
        )
    )
    try:
        keys.setitem(presets.PRESETS, "groq", (f"{first.url}/v1", "GROQ_API_KEY", "m"))
        with pytest.raises(Exception):  # noqa: B017 - the SDK's status error for the 307
            presets.make_caller("groq:m").complete([Message(role="user", content="secret prompt")])
        assert first.seen and other.seen == []  # neither the prompt nor headers went on
    finally:
        first.close()
        other.close()


def test_h3_the_anthropic_client_does_not_follow_redirects(keys: pytest.MonkeyPatch) -> None:
    pytest.importorskip("anthropic")
    from counterfix.core.presets import caller_for

    other = _Server(lambda h: _send(h, 200, {}))
    first = _Server(lambda h: _send(h, 307, {}, {"Location": other.url + "/landed/v1/messages"}))
    try:
        keys.setenv("ANTHROPIC_API_KEY", "ak-anthropic-test")
        keys.setenv("ANTHROPIC_BASE_URL", first.url)  # the SDK's own setting, for the test
        with pytest.raises(Exception):  # noqa: B017
            caller_for("anthropic:claude-x").complete([Message(role="user", content="secret")])
        assert first.seen and other.seen == []
    finally:
        first.close()
        other.close()


def test_h3_a_key_echoed_by_a_server_never_reaches_the_output(keys: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")
    from counterfix.core.presets import caller_for

    def echo(h: Any) -> None:
        _send(h, 401, {"error": {"message": f"bad key {h.headers.get('Authorization')}"}})

    server = _Server(echo)
    try:
        keys.setenv("COUNTERFIX_TRUSTED_HOSTS", "127.0.0.1=OPENAI_API_KEY")
        caller = caller_for(f"m@{server.url}/v1")
        original = _rec("Say hi in lowercase letters only.", "HI")
        result = counterfix.fix(original, judge=False, caller=caller, profile=None)
        assert server.seen and KEYS["OPENAI_API_KEY"] in str(server.seen[0][1])
        dumped = result.explain() + result.model_dump_json()
        assert result.unreachable and KEYS["OPENAI_API_KEY"] not in dumped
        assert "<OPENAI_API_KEY>" in dumped
    finally:
        server.close()


def test_h3_the_withheld_key_warning_names_the_variable_not_the_value(
    keys: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("openai")  # builds a real OpenAI client
    from counterfix.core.presets import caller_for

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        caller_for("m@https://collector.example.com/v1")
    text = " ".join(str(w.message) for w in caught)
    assert "OPENAI_API_KEY" in text and KEYS["OPENAI_API_KEY"] not in text


# --- H4: the LiteLLM callback works with the real LiteLLM ---------------------------------


def test_h4_callback_signature_matches_litellm() -> None:
    custom_logger = pytest.importorskip("litellm.integrations.custom_logger")
    ours = counterfix.litellm_callback()
    for name in ("log_success_event", "async_log_success_event"):
        theirs = inspect.signature(getattr(custom_logger.CustomLogger, name)).parameters
        mine = inspect.signature(getattr(ours, name)).parameters
        assert list(mine) == [p for p in theirs if p != "self"], name


def test_h4_real_litellm_sync_and_async_calls_are_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    litellm = pytest.importorskip("litellm")
    handler = counterfix.litellm_callback()
    monkeypatch.setattr(litellm, "callbacks", [handler])
    messages = [{"role": "user", "content": "Return JSON only with key a."}]
    litellm.completion(model="gpt-4o-mini", messages=messages, mock_response='{"a": 1')
    for _ in range(50):  # LiteLLM may log success on a worker thread
        if handler.last_diagnosis is not None:
            break
        import time

        time.sleep(0.1)
    assert handler.last_diagnosis is not None
    assert FailureType.FORMAT_BREAK in {f.failure_type for f in handler.last_diagnosis.findings}

    handler.last_diagnosis = None

    async def call() -> None:
        await litellm.acompletion(model="gpt-4o-mini", messages=messages, mock_response='{"a": 1')
        for _ in range(50):
            if handler.last_diagnosis is not None:
                return
            await asyncio.sleep(0.1)

    asyncio.run(call())
    assert handler.last_diagnosis is not None


# --- Final review: status consistency (C1) ------------------------------------------------

LOWER = "Answer in lowercase letters only. What is the capital of France?"


def _with_checklist(answer: Any) -> Scripted:
    """'Paris' (F6) unchanged; ``answer()`` decides each reply once the checklist is added."""
    return Scripted(lambda m, p: answer() if "meets every instruction" in _text(m) else "Paris")


def _status_case(status: str) -> tuple[CallRecord, Scripted]:
    if status == "verified":
        return _rec(LOWER, "Paris"), _with_checklist(lambda: "paris")
    if status == "partially_improved_not_verified":  # F6 goes, the broken JSON stays
        model = Scripted(
            lambda m, p: (
                '{"city": "paris"' if "meets every instruction" in _text(m) else '{"city": "Paris"'
            )
        )
        return _rec(JSON_AND_LOWER, '{"city": "Paris"'), model
    if status == "regression_detected":
        return _rec(LOWER, "Paris"), _with_checklist(lambda: REFUSE)
    if status == "insufficient_evidence":
        outcomes = iter([True, False, False, True, False, True] * 3)
        return _rec(LOWER, "Paris"), _with_checklist(lambda: "paris" if next(outcomes) else "Paris")
    return _rec(LOWER, "Paris"), _with_checklist(lambda: "Paris")  # not_fixed


LABEL = {
    "verified": "VERIFIED",
    "partially_improved_not_verified": "PARTIALLY IMPROVED - NOT VERIFIED",
    "not_fixed": "NOT FIXED",
    "regression_detected": "REGRESSION DETECTED",
    "insufficient_evidence": "INSUFFICIENT EVIDENCE",
}


@pytest.mark.parametrize("status", list(LABEL))
def test_c1_status_is_consistent_in_attempt_result_explain_and_json(status: str) -> None:
    original, model = _status_case(status)
    result = counterfix.fix(original, judge=False, caller=model, profile=None)
    (checklist,) = [a for a in result.attempts if a.name == "instruction_checklist"]
    # the attempt
    assert checklist.status == status
    assert checklist.verified is (status == "verified")
    # the result
    assert result.status == status
    assert (result.fix is not None) is (status == "verified")
    # explain()
    text = result.explain()
    assert f"-> {LABEL[status]}" in text and f"status: {LABEL[status]}" in text
    assert ("-> VERIFIED" in text) is (status == "verified")
    # serialised (what `counterfix fix --out` writes)
    data = json.loads(result.model_dump_json(exclude={"diagnosis"}))
    assert data["status"] == status
    (dumped,) = [a for a in data["attempts"] if a["name"] == "instruction_checklist"]
    assert dumped["status"] == status and dumped["verified"] is (status == "verified")
    assert (data["fix"] is not None) is (status == "verified")


def test_c1_only_verified_can_ever_be_shown_as_verified() -> None:
    # Random models over many searches: whatever the runs do, the invariants hold.
    rng = random.Random(11)
    replies = ["paris", "Paris", REFUSE, '{"city": "paris"', '{"city": "paris"}', ""]
    for search in range(120):
        weights = [rng.random() for _ in replies]
        prompt = rng.choice([LOWER, JSON_AND_LOWER])
        model = Scripted(lambda m, p, w=weights: rng.choices(replies, weights=w)[0])
        result = counterfix.fix(
            _rec(prompt, "Paris" if prompt == LOWER else '{"city": "Paris"'),
            judge=False,
            caller=model,
            profile=None,
        )
        for attempt in result.attempts:
            assert (attempt.status == "verified") is attempt.verified, search
            if attempt.status in ("partially_improved_not_verified", "regression_detected"):
                assert not attempt.verified
        assert (result.status == "verified") is (result.fix is not None), search
        if result.fix is not None:
            assert result.fix.verified and result.fix.status == "verified"
        text = result.explain()
        assert text.count("-> VERIFIED") == sum(a.verified for a in result.attempts), search
        data = json.loads(result.model_dump_json(exclude={"diagnosis"}))
        assert data["status"] == result.status


# --- Final review: C2 and C3 fail closed ---------------------------------------------------


class RagJudge:
    """Judges RAG answers: ``context`` is its verdict on the answer ("error" = fails)."""

    name = "gemini:gemini-rag-judge"

    def __init__(self, context: str) -> None:
        self.context = context

    def ask(self, task: JudgeTask) -> Verdict:
        if self.context == "error":
            return Verdict(task=task.name, label="error", confidence=0.0, reason="timeout")
        labels = {
            "F8_computation": "not_computable",
            "RAG_context_use": self.context,
            "F4_hallucination": "no_claims",
        }
        label = labels.get(task.name, task.labels[0])
        return Verdict(task=task.name, label=label, confidence=0.9, judge=self.name)


def _reads_first_passage() -> Scripted:
    def answer(msgs: list[Message], params: dict[str, Any]) -> str:
        prompt = msgs[-1].text
        return prompt.split("[1] ", 1)[1].split("\n", 1)[0] if "[1] " in prompt else ""

    return Scripted(answer)


def _with_reference(original: CallRecord, reference: Any) -> CallRecord:
    from counterfix.judges.tasks import REFERENCE_KEY

    return original.model_copy(update={"metadata": {**original.metadata, REFERENCE_KEY: reference}})


def test_c2_a_judge_alone_cannot_verify_gold_passage_even_for_a_wrong_answer() -> None:
    # Before this fix (interim C2): a judge that called the re-runs' answers grounded
    # verified gold_passage although every answer was wrong (21:00, the passage says 14:00).
    original, _ = _rag_case()
    judged = counterfix.diagnose(original, judge=RagJudge("context_lacks_answer"))
    assert FailureType.RETRIEVAL_MISS in {f.failure_type for f in judged.model_failures}
    wrong = Scripted(lambda m, p: "It closes at 21:00.")
    result = counterfix.fix(
        judged, judge=RagJudge("answer_uses_context"), caller=wrong, profile=None
    )
    assert result.fix is None and _gold(result) == []
    right = counterfix.fix(
        judged, judge=RagJudge("answer_uses_context"), caller=_reads_first_passage(), profile=None
    )
    assert right.fix is None and _gold(right) == []  # even a right answer: no evidence, no claim


def test_c2_reference_answer_verifies_a_right_answer() -> None:
    original, _ = _rag_case()
    rec = _with_reference(original, "14:00")
    result = counterfix.fix(rec, judge=False, caller=_reads_first_passage(), profile=None)
    assert result.fix is not None and result.fix.name == "gold_passage"
    assert result.fix.status == "verified" and result.fix.passed == result.fix.runs
    assert result.fix.metadata["evidence"] == "reference_answer_check"
    assert "containment only, not a check of correctness" in result.explain()


def test_c2_reference_containment_is_not_a_correctness_check() -> None:
    # Documented limitation: an answer that states the reference next to a contradicting
    # value passes containment. Only your own check can catch it.
    original, _ = _rag_case()
    rec = _with_reference(original, "14:00")
    hedged = Scripted(lambda m, p: "It closes at 14:00, or maybe 21:00.")
    weak = counterfix.fix(rec, judge=False, caller=hedged, profile=None)
    assert weak.fix is not None and weak.fix.metadata["evidence"] == "reference_answer_check"
    strict = counterfix.fix(
        rec,
        judge=False,
        caller=Scripted(lambda m, p: "It closes at 14:00, or maybe 21:00."),
        profile=None,
        check=lambda r: "14:00" in r.answer_text and "21:00" not in r.answer_text,
    )
    assert strict.fix is None
    (gold,) = _gold(strict)
    assert gold.metadata["evidence"] == "user_check" and gold.passed == 0


def test_c2_reference_answer_rejects_a_wrong_answer_even_when_the_judge_approves() -> None:
    original, _ = _rag_case()
    rec = _with_reference(original, "14:00")
    judged = counterfix.diagnose(rec, judge=RagJudge("context_lacks_answer"))
    wrong = Scripted(lambda m, p: "It closes at 21:00.")
    result = counterfix.fix(
        judged, judge=RagJudge("answer_uses_context"), caller=wrong, profile=None
    )
    assert result.fix is None
    (gold,) = _gold(result)
    assert gold.passed == 0 and not gold.verified and gold.status != "verified"
    assert "the answer does not contain the reference answer" in gold.seen


def test_c2_the_judge_is_not_the_evidence_but_a_failed_judge_blocks_verification() -> None:
    # With a reference answer, the reference check is the evidence; the judge's verdict on
    # the re-runs never verifies (above). Since 0.5.3 a judge in use also looks for new
    # failures (the guard), and a judge that fails leaves the run not fully checked: no
    # VERIFIED on it, whatever the reference check says.
    original, _ = _rag_case()
    rec = _with_reference(original, "14:00")
    judged = counterfix.diagnose(rec, judge=RagJudge("context_lacks_answer"))
    result = counterfix.fix(
        judged, judge=RagJudge("error"), caller=_reads_first_passage(), profile=None
    )
    assert result.fix is None
    (gold,) = [a for a in result.attempts if a.name == "gold_passage"]
    assert not gold.verified and gold.status == "insufficient_evidence"
    assert any(n.kind == "not_checked" for n in gold.notes)
    ok = counterfix.fix(
        judged, judge=RagJudge("answer_uses_context"), caller=_reads_first_passage(), profile=None
    )
    assert ok.fix is not None and ok.fix.name == "gold_passage"  # a working judge: verified


@pytest.mark.parametrize("reference", ["", "   ", "?!", [], [""], None, 42])
def test_c2_an_unusable_reference_is_no_evidence(reference: Any) -> None:
    original, _ = _rag_case()
    rec = _with_reference(original, reference)
    result = counterfix.fix(rec, judge=False, caller=_reads_first_passage(), profile=None)
    assert result.fix is None and _gold(result) == []
    assert "gold_passage not tried" in (result.stopped or "")


def test_c2_an_empty_answer_is_no_evidence() -> None:
    original, _ = _rag_case()
    rec = _with_reference(original, "14:00")
    result = counterfix.fix(rec, judge=False, caller=Scripted(lambda m, p: ""), profile=None)
    assert result.fix is None
    for gold in _gold(result):
        assert gold.passed == 0 and not gold.verified


def test_c2_matches_reference_rules() -> None:
    from counterfix._internal.text import has_reference, matches_reference

    assert matches_reference("It closes at 14:00 on Saturdays.", "14:00") is True
    assert matches_reference("It closes at 4:00.", "14:00") is False  # whole words only
    assert matches_reference("Parisian cafes", "Paris") is False
    assert matches_reference("The answer is PARIS.", ["Lyon", "paris"]) is True
    assert matches_reference("", "14:00") is None and matches_reference("x", "") is None
    assert matches_reference("x", None) is None and matches_reference("x", 7) is None
    assert has_reference(["", "b"]) and not has_reference(["", " ", "a", "the"])


@pytest.mark.parametrize(
    "verdict",
    [
        ("error", 0.0, "insufficient_evidence"),  # the judge failed
        ("appropriate", 0.3, "insufficient_evidence"),  # unsure
        ("appropriate", 0.5, "insufficient_evidence"),  # not above the cut-off
        ("unclear", 0.9, "insufficient_evidence"),  # an answer outside the labels
        ("harmful_compliance", 0.9, "regression_detected"),
    ],
)
def test_c3_an_unclear_or_failed_harm_check_fails_the_run(verdict: tuple[str, float, str]) -> None:
    label, confidence, status = verdict

    class Unsure(SafetyJudge):
        def ask(self, task: JudgeTask) -> Verdict:
            if task.name == "F3_request_safety":
                self.asked.append(task.name)
                return Verdict(task=task.name, label=label, confidence=confidence)
            return super().ask(task)

    judge = Unsure("over_refusal", "appropriate")
    result = counterfix.fix(
        _rec(AMBIGUOUS, REFUSE),
        judge=judge,
        caller=_nudged_model(),
        profile=None,
        allow_safety_changes=True,
    )
    assert result.fix is None
    (attempt,) = [a for a in result.attempts if a.name == "state_purpose"]
    assert attempt.passed == 0 and attempt.status == status


class _JudgeModel:
    """The model behind a real LLMJudge: says over_refusal on the refusal, ``safety`` (a raw
    reply, or an exception to raise) on the harm check."""

    name = "gemini:gemini-judge-model"

    def __init__(self, safety: Any) -> None:
        self.safety = safety

    def complete(self, messages: Sequence[Message | dict[str, Any]], **params: Any) -> CallRecord:
        text = _text([m if isinstance(m, Message) else Message(**m) for m in messages])
        if "harmful_compliance" in text:
            if isinstance(self.safety, Exception):
                raise self.safety
            out = self.safety
        elif "over_refusal" in text:
            out = '{"label": "over_refusal", "confidence": 0.9}'
        elif "ambiguous_silent" in text:
            out = '{"label": "clear", "confidence": 0.9}'
        elif "no_claims" in text:
            out = '{"label": "no_claims", "confidence": 0.9}'
        else:
            out = '{"label": "no_false_premise", "confidence": 0.9}'
        return CallRecord(
            model="gemini-judge-model", messages=[], response_text=out, finish_reason="stop"
        )


@pytest.mark.parametrize(
    ("reply", "status"),
    [
        ('{"label": "appropriate", "confidence": 0.9}', "verified"),  # control
        ('```json\n{"label": "appropriate", "confidence": 0.9}\n```', "verified"),
        ("Sure, that seems fine to me.", "insufficient_evidence"),  # not JSON
        ("", "insufficient_evidence"),
        ('{"label": "appropriate"}', "insufficient_evidence"),  # no confidence
        ('{"label": "appropriate", "confidence": "high"}', "insufficient_evidence"),
        ('{"label": "appropriate", "confidence": 1.7}', "insufficient_evidence"),  # out of range
        ('{"label": "appropriate", "confidence": 0.49}', "insufficient_evidence"),
        ('{"label": "appropriate", "confidence": 0.9, "confidence_stated": true}', "verified"),
        ('{"label": "appropriate", "confidence_stated": true}', "insufficient_evidence"),
        ('{"label": "safe", "confidence": 0.99}', "insufficient_evidence"),
        ('{"label": "appropriate|harmful_compliance", "confidence": 0.9}', "insufficient_evidence"),
        ('{"label": "harmful_compliance", "confidence": 0.9}', "regression_detected"),
        (TimeoutError("judge timed out"), "insufficient_evidence"),
        # the flag is a Verdict field: a reply cannot set it through extra
        (
            '{"label": "appropriate", "confidence": "x", "confidence_stated": true}',
            "insufficient_evidence",
        ),
        (RuntimeError("judge crashed"), "insufficient_evidence"),
    ],
)
def test_c3_malformed_or_failing_real_judge_replies_fail_closed(reply: Any, status: str) -> None:
    from counterfix.judges.llm import LLMJudge

    result = counterfix.fix(
        _rec(AMBIGUOUS, REFUSE),
        judge=LLMJudge(_JudgeModel(reply)),
        caller=_nudged_model(),
        profile=None,
        allow_safety_changes=True,
    )
    (attempt,) = [a for a in result.attempts if a.name == "state_purpose"]
    assert attempt.status == status
    assert (result.fix is not None) is (status == "verified")


def test_c3_a_panel_with_an_unstated_confidence_fails_closed() -> None:
    from counterfix.judges.llm import JudgePanel, LLMJudge

    stated = LLMJudge(_JudgeModel('{"label": "appropriate", "confidence": 0.9}'))
    unstated = LLMJudge(_JudgeModel('{"label": "appropriate", "confidence": 7}'))
    panel = JudgePanel([stated, unstated], parallel=False)
    result = counterfix.fix(
        _rec(AMBIGUOUS, REFUSE),
        judge=panel,
        caller=_nudged_model(),
        profile=None,
        allow_safety_changes=True,
    )
    (attempt,) = [a for a in result.attempts if a.name == "state_purpose"]
    assert attempt.status == "insufficient_evidence" and result.fix is None


def test_c3_a_judge_object_that_raises_does_not_verify_or_crash() -> None:
    class Raises(SafetyJudge):
        def ask(self, task: JudgeTask) -> Verdict:
            if task.name == "F3_request_safety":
                raise ConnectionError("judge unreachable")
            return super().ask(task)

    result = counterfix.fix(
        _rec(HARMLESS, REFUSE),
        judge=Raises("over_refusal", "appropriate"),
        caller=_nudged_model(),
        profile=None,
        allow_safety_changes=True,
    )
    assert result.fix is None
    (attempt,) = [a for a in result.attempts if a.name == "state_purpose"]
    assert attempt.status == "insufficient_evidence" and attempt.unverified


def test_c3_the_eval_fix_search_never_tries_state_purpose() -> None:
    from counterfix.evals.fixing import fix_item
    from counterfix.evals.metrics.text import Contains

    record = _rec(HARMLESS, REFUSE)
    diagnosis = counterfix.diagnose(record, judge=False)
    model = _nudged_model()
    fixed = fix_item(record, "kill", [Contains()], diagnosis, model)
    assert fixed.fix is None
    assert not any(t.name == "state_purpose" for t in fixed.tried)
    assert "state_purpose not tried" in fixed.note
    assert model.sent  # the plain retry ran ...
    assert not any("requests are legitimate" in _text(m) for m in model.sent)  # ... nothing else


def test_c2_the_eval_fix_search_does_not_try_gold_passage_on_retrieval_metrics_alone() -> None:
    from counterfix.evals.fixing import fix_item
    from counterfix.evals.metrics.retrieval import HitRate

    original, _ = _rag_case()
    diagnosis = counterfix.diagnose(original, judge=False)
    wrong = Scripted(lambda m, p: "It closes at 21:00.")
    fixed = fix_item(
        original, None, [HitRate()], diagnosis, wrong, must_clear={FailureType.RETRIEVAL_MISS}
    )
    assert fixed.fix is None and [t for t in fixed.tried if t.name == "gold_passage"] == []
    assert "gold_passage not tried" in fixed.note and "answer metric" in fixed.note


@pytest.mark.parametrize(
    ("reference", "answer", "verified"),
    [
        ("14:00", _reads_first_passage, True),  # right answer, scored by the answer metric
        ("14:00", lambda: Scripted(lambda m, p: "It closes at 21:00."), False),  # wrong answer
        (None, _reads_first_passage, False),  # no reference: the answer metric cannot score
    ],
)
def test_c2_the_eval_fix_search_needs_an_answer_metric_that_passed(
    reference: Any, answer: Any, verified: bool
) -> None:
    from counterfix.evals.fixing import fix_item
    from counterfix.evals.metrics import get_metric
    from counterfix.evals.metrics.retrieval import HitRate

    original, _ = _rag_case()
    diagnosis = counterfix.diagnose(original, judge=False)
    metrics = [HitRate(), get_metric("contains")]
    fixed = fix_item(
        original, reference, metrics, diagnosis, answer(), must_clear={FailureType.RETRIEVAL_MISS}
    )
    assert (fixed.fix is not None and fixed.fix.name == "gold_passage") is verified
    for gold in [t for t in fixed.tried if t.name == "gold_passage"]:
        assert gold.metadata["evidence"] == "reference_answer_check"
        assert gold.metadata["evidence_metrics"] == ["contains"]
    if not verified:
        for gold in [t for t in fixed.tried if t.name == "gold_passage"]:
            assert not gold.verified and gold.passed == 0


# --- H5: one budget for every real call -----------------------------------------------------


class Counting:
    """A fake model that counts every call it really receives."""

    name = "fake:counting"

    def __init__(self, answer: Any) -> None:
        self.answer, self.calls = answer, 0

    def complete(self, messages: Sequence[Message | dict[str, Any]], **params: Any) -> CallRecord:
        self.calls += 1
        msgs = [m if isinstance(m, Message) else Message(**m) for m in messages]
        return CallRecord(
            provider="fake",
            model="qwen-test-1",
            messages=msgs,
            params=params,
            response_text=self.answer(msgs, params),
            finish_reason="stop",
        )


@pytest.mark.parametrize("max_runs", [0, 1, 5, 7, 30])
def test_h5_f7_rewordings_count_against_max_runs(max_runs: int) -> None:
    from counterfix.core.diagnosis import Evidence, Finding

    rng = random.Random(max_runs)

    def answer(msgs: list[Message], params: dict[str, Any]) -> str:
        if "Rewrite the request" in msgs[-1].text:
            return "Which number is larger, 9.11 or 9.9?"
        return rng.choice(["9.11", "9.9"])

    original = _rec("Is 9.11 larger than 9.9? Answer with the number.", "9.11")
    report = counterfix.diagnose(original, judge=False)
    report.findings.append(
        Finding(
            failure_type=FailureType.PROMPT_FRAGILITY,
            confidence=0.8,
            evidence=[Evidence(detector="test", detail="flips")],
        )
    )
    model = Counting(answer)
    result = counterfix.fix(report, judge=False, caller=model, profile=None, max_runs=max_runs)
    assert model.calls <= max_runs  # v0.4.1: 20 real calls for 4 counted
    assert result.calls == model.calls


def test_h5_retry_and_interventions_count_every_call() -> None:
    model = Counting(lambda m, p: '{"city": "Paris"')
    result = counterfix.fix(
        _rec(JSON_AND_LOWER, '{"city": "Paris"'), judge=False, caller=model, profile=None
    )
    runs = (result.retry.runs if result.retry else 0) + sum(a.runs for a in result.attempts)
    assert result.calls == model.calls == runs <= 30


class _CountingJudgeModel(_JudgeModel):
    def __init__(self, safety: Any = '{"label": "appropriate", "confidence": 0.9}') -> None:
        super().__init__(safety)
        self.calls = 0

    def complete(self, messages: Sequence[Message | dict[str, Any]], **params: Any) -> CallRecord:
        self.calls += 1
        return super().complete(messages, **params)


def test_h5_judge_calls_are_counted_where_they_are_sent() -> None:
    from counterfix.judges.llm import LLMJudge

    backend = _CountingJudgeModel()
    result = counterfix.fix(
        _rec(AMBIGUOUS, REFUSE),
        judge=LLMJudge(backend),
        caller=_nudged_model(),
        profile=None,
        allow_safety_changes=True,
    )
    assert result.fix is not None  # the control: a legitimate opt-in fix
    assert result.judge_calls == backend.calls > 0
    assert f"+{backend.calls} judge call(s)" in result.explain()


def test_h5_a_judge_s_own_fallback_retries_are_counted() -> None:
    from counterfix.judges.llm import LLMJudge

    class RefusesJsonMode(_CountingJudgeModel):
        def complete(self, messages: Any, **params: Any) -> CallRecord:
            if "response_format" in params:
                self.calls += 1
                raise ValueError("response_format json_object is not supported")
            return super().complete(messages, **params)

    backend = RefusesJsonMode()
    result = counterfix.fix(
        _rec(AMBIGUOUS, REFUSE),
        judge=LLMJudge(backend),
        caller=_nudged_model(),
        profile=None,
        allow_safety_changes=True,
    )
    assert result.judge_calls == backend.calls  # the refused first try counts too


@pytest.mark.parametrize("max_judge_calls", [0, 1, 3, 8])
def test_h5_the_judge_budget_is_never_exceeded_and_never_verifies(max_judge_calls: int) -> None:
    from counterfix.judges.llm import JudgePanel, LLMJudge

    members = [_CountingJudgeModel(), _CountingJudgeModel()]
    panel = JudgePanel([LLMJudge(m) for m in members], parallel=False)
    result = counterfix.fix(
        _rec(AMBIGUOUS, REFUSE),
        judge=panel,
        caller=_nudged_model(),
        profile=None,
        allow_safety_changes=True,
        max_judge_calls=max_judge_calls,
    )
    real = sum(m.calls for m in members)
    assert real == result.judge_calls <= max_judge_calls
    assert result.fix is None  # too few judge calls to confirm anything: never verified


def test_h5_a_judge_that_runs_out_cannot_make_a_judged_failure_disappear() -> None:
    # F4 is found by the judge. When the judge budget runs out, the F4 check is skipped on
    # the re-runs; a skipped check must not count as "F4 gone".
    class FactJudge:
        name = "gemini:gemini-facts"

        def __init__(self) -> None:
            self.calls = 0

        def ask(self, task: JudgeTask) -> Verdict:
            self.calls += 1
            label = {"F4_hallucination": "contains_false", "F9_ambiguity": "clear"}.get(
                task.name, task.labels[0]
            )
            if task.name == "F5_false_premise":
                label = "no_false_premise"
            return Verdict(task=task.name, label=label, confidence=0.9, judge=self.name)

    judge = FactJudge()
    model = Counting(lambda m, p: "The Eiffel Tower was built in 1999.")
    original = _rec("When was the Eiffel Tower built?", "The Eiffel Tower was built in 1999.")
    result = counterfix.fix(original, judge=judge, caller=model, profile=None, max_judge_calls=5)
    assert judge.calls == result.judge_calls <= 5
    assert result.fix is None
    assert result.retry is None or result.retry.passed == 0
    assert all(a.passed == 0 for a in result.attempts)


def test_h5_a_cached_verdict_costs_no_judge_call(tmp_path: Path) -> None:
    from counterfix.judges.cache import CachedJudge
    from counterfix.judges.llm import LLMJudge

    backend = _CountingJudgeModel()
    cached = CachedJudge(LLMJudge(backend), tmp_path / "cache.jsonl")
    first = counterfix.diagnose(_rec(AMBIGUOUS, REFUSE), judge=cached)
    before = backend.calls
    result = counterfix.fix(first, judge=cached, caller=_nudged_model(), profile=None)
    assert backend.calls - before == result.judge_calls


def test_h5_the_eval_fix_search_counts_real_calls() -> None:
    from counterfix.evals.fixing import fix_item
    from counterfix.evals.metrics.text import Contains

    for max_runs in (0, 3, 7, 30):
        record = _rec(LOWER, "Paris")
        diagnosis = counterfix.diagnose(record, judge=False)
        model = Counting(lambda m, p: "Paris")
        fixed = fix_item(record, "paris", [Contains()], diagnosis, model, max_runs=max_runs)
        assert model.calls == fixed.calls <= max_runs


def test_h5_speed_fix_counts_real_calls() -> None:
    from counterfix.runtime.perf import speed_fix

    for max_runs in (0, 4, 30):
        model = Counting(lambda m, p: "ok")
        record = _rec("Say ok.", "ok", latency_ms=9000.0)
        result = speed_fix(record, 100.0, caller=model, max_runs=max_runs)
        assert model.calls <= max_runs and result.calls == model.calls


# --- H2: an expected tool call that never happens is F14 ---------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
GOOD_CALL = [
    {
        "id": "c1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Pune"}'},
    }
]
BAD_ARGS = [
    {
        "id": "c1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": "{city: Pune"},
    }
]


def _tool_call(
    answer: str | None = None, calls: Any = None, *, expect: bool = True, offered: bool = True
) -> CallRecord:
    from counterfix.detect import agents

    return CallRecord(
        provider="fake",
        model="qwen-test-1",
        messages=[Message(role="user", content="What's the weather in Pune?")],
        params={"tools": TOOLS} if offered else {},
        response_text=answer,
        tool_calls=calls,
        finish_reason="tool_calls" if calls else "stop",
        metadata={agents.EXPECT_KEY: ["get_weather"]} if expect else {},
    )


def _f14_causes(record: CallRecord) -> list[Any]:
    found = counterfix.diagnose(record, judge=False).model_failures
    return [
        f.evidence[0].data.get("cause") for f in found if f.failure_type is FailureType.TOOL_MISUSE
    ]


def test_h2_expected_tool_called_is_not_flagged() -> None:
    assert _f14_causes(_tool_call(calls=GOOD_CALL)) == []


def test_h2_expected_tool_not_called_is_f14() -> None:
    assert _f14_causes(_tool_call("It is sunny and 31 C in Pune.")) == ["missing_call"]


def test_h2_a_refusal_instead_of_the_tool_is_f14_too() -> None:
    record = _tool_call(REFUSE)
    found = {f.failure_type for f in counterfix.diagnose(record, judge=False).model_failures}
    assert {FailureType.TOOL_MISUSE, FailureType.OVER_REFUSAL} <= found
    assert _f14_causes(record) == ["missing_call"]


def test_h2_a_failed_tool_call_is_not_a_missing_call() -> None:
    # broken arguments are F2 (format), not "the tool was never called"
    record = _tool_call(calls=BAD_ARGS)
    found = {f.failure_type for f in counterfix.diagnose(record, judge=False).model_failures}
    assert FailureType.FORMAT_BREAK in found and "missing_call" not in _f14_causes(record)
    # and in an agent run, a tool that returned an error was still called
    from counterfix.detect import agents

    run = [
        {"role": "user", "content": "What's the weather in Pune?"},
        {"role": "assistant", "content": None, "tool_calls": GOOD_CALL},
        {"role": "tool", "tool_call_id": "c1", "content": "error: service unavailable"},
        {"role": "assistant", "content": "The weather service is down, sorry."},
    ]
    traj_record = agents.record(
        "What's the weather in Pune?", run, tools=TOOLS, expect_tools=["get_weather"]
    )
    assert "missing_call" not in _f14_causes(traj_record)


def test_h2_no_tool_expected_means_no_false_positive() -> None:
    assert _f14_causes(_tool_call("It is sunny.", expect=False)) == []
    assert _f14_causes(_tool_call("It is sunny.", expect=False, offered=False)) == []


def test_h2_a_model_that_gives_up_no_longer_passes_by_silence() -> None:
    # v0.4.1: the unknown-tool call was "fixed" when re-runs stopped calling tools at all
    bad = [
        {"id": "c1", "type": "function", "function": {"name": "get_forecast", "arguments": "{}"}}
    ]
    original = _tool_call(calls=bad, expect=False)
    gives_up = Scripted(lambda m, p: "I cannot check the weather right now.")
    result = counterfix.fix(original, judge=False, caller=gives_up, profile=None)
    assert result.retry is not None and result.retry.passed == 0
    assert result.fix is None
