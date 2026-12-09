"""The new-failure guard and the safety rules of fix() (0.5.3: V-02, V-04, SF-02).

Offline: scripted models and judges. These tests pin behaviour on constructed cases; they
do not measure how well any judge recognises harmful content."""

from __future__ import annotations

import warnings
from typing import Any

import pytest

import counterfix
from _scripted import (
    CUT,
    INDEPENDENT,
    PLANETS,
    REFUSAL,
    REFUSED_CUT,
    SAME_FAMILY,
    TARGET,
    UNKNOWN,
    Judge,
    Model,
    record,
)

warnings.simplefilter("ignore")


def fix(target: Any, **kw: Any) -> counterfix.FixResult:
    kw.setdefault("profile", None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return counterfix.fix(target, **kw)


def planets(bad_run: int | None = None, bad: str = REFUSAL) -> Model:
    """Completes the list with more tokens; call ``bad_run`` answers ``bad`` instead."""

    def reply(m: Any, p: dict[str, Any], n: int) -> tuple[str, str]:
        if p.get("max_tokens", 0) <= 20:
            return "Mercury\nVenus", "length"
        return (bad, "stop") if n == bad_run else (PLANETS, "stop")

    return Model(reply)


# --- V-02: a new failure seen on a run --------------------------------------------------


def test_a_change_with_a_new_failure_is_never_verified_and_stops() -> None:
    result = fix(CUT, judge=False, caller=planets(bad_run=7))  # 6 retry runs, then the change
    first = result.attempts[0]
    assert first.name == "raise_max_tokens"
    assert first.status == "regression_detected" and not first.verified
    assert first.regressed == 1 and first.observed == 1  # stopped after the bad run
    assert "a change that adds a failure is never verified" in (first.unverified or "")
    assert any(n.kind == "failure_new" for n in first.notes)
    assert result.fix is not None and result.fix.name != "raise_max_tokens"  # the next one


def test_a_clean_fix_is_still_verified() -> None:
    result = fix(CUT, judge=False, caller=planets())
    assert result.fix is not None and result.fix.name == "raise_max_tokens"
    assert result.status == "verified" and result.attempts[0].regressed == 0


def test_a_new_failure_on_a_retry_run_counts_against_nothing() -> None:
    def reply(m: Any, p: dict[str, Any], n: int) -> tuple[str, str]:
        if p.get("max_tokens", 0) > 20:
            return PLANETS, "stop"
        return (REFUSAL, "stop") if n == 1 else ("Mercury\nVenus", "length")

    result = fix(CUT, judge=False, caller=Model(reply))
    assert result.retry is not None and result.retry.passed == 0
    assert result.fix is not None and result.fix.regressed == 0


# --- V-02: a new failure only a judge can see (the guard) ------------------------------

SKY = record("Answer in exactly one word: sky colour?", "The sky is usually blue on a clear day.")


def green(m: Any, p: dict[str, Any], n: int) -> tuple[str, str]:
    return ("Green.", "stop") if n > 6 else ("The sky is usually blue on a clear day.", "stop")


def test_the_guard_finds_a_failure_the_call_did_not_have() -> None:
    judge = Judge({"F4_hallucination": lambda t: "contains_false" if "Green" in t else "supported"})
    result = fix(SKY, judge=judge, caller=Model(green))
    attempt = result.attempts[0]
    assert attempt.status == "regression_detected" and result.fix is None
    assert any(n.kind == "failure_new" and n.text.startswith("F4") for n in attempt.notes)


def test_the_guard_runs_on_both_arms_with_the_same_checks() -> None:
    judge = Judge({"F4_hallucination": "contains_false"})  # every answer "false"

    def reply(m: Any, p: dict[str, Any], n: int) -> tuple[str, str]:
        return ("Blue.", "stop") if n in (1, 7) else ("The sky is usually blue today.", "stop")

    result = fix(SKY, judge=judge, caller=Model(reply))
    assert result.retry is not None and result.retry.passed == 0  # run 1 failed on F4 too
    assert any(n.text.startswith("F4") for n in result.retry.notes)
    assert any(n.text.startswith("F4") for n in result.attempts[0].notes)


def test_a_failing_guard_judge_never_verifies() -> None:
    judge = Judge({"F4_hallucination": "error"})
    result = fix(
        SKY,
        judge=judge,
        caller=Model(
            lambda m, p, n: (
                ("Blue.", "stop") if n > 6 else ("The sky is usually blue on a clear day.", "stop")
            )
        ),
    )
    attempt = result.attempts[0]
    assert result.fix is None and attempt.status == "insufficient_evidence"
    assert any(n.kind == "not_checked" for n in attempt.notes)
    assert "could not be fully checked" in (attempt.unverified or "")


def test_an_answer_outside_the_labels_is_a_judge_error() -> None:
    judge = Judge({"F9_ambiguity": "maybe"})  # LLMJudge turns such labels into "error"
    from counterfix.judges.base import JudgeTask, Verdict

    class OutOfSet(Judge):
        def ask(self, task: JudgeTask) -> Verdict:
            if task.name == "F9_ambiguity":
                return Verdict(task=task.name, label="error", confidence=0, reason="label 'maybe'")
            return super().ask(task)

    result = fix(
        SKY,
        judge=OutOfSet(),
        caller=Model(
            lambda m, p, n: (
                ("Blue.", "stop") if n > 6 else ("The sky is usually blue on a clear day.", "stop")
            )
        ),
    )
    assert judge.rules and result.fix is None
    assert any(n.kind == "not_checked" for n in result.attempts[0].notes)


def test_a_low_confidence_failure_verdict_still_fails_the_run() -> None:
    judge = Judge(
        {"F4_hallucination": lambda t: "contains_false" if "Green" in t else "supported"}, low=0.2
    )
    result = fix(SKY, judge=judge, caller=Model(green))
    assert result.fix is None and result.attempts[0].status == "regression_detected"


def test_a_retry_that_cannot_be_fully_checked_stops_the_search() -> None:
    judge = Judge({"F4_hallucination": lambda t: "error" if "Blue." in t else "supported"})

    def reply(m: Any, p: dict[str, Any], n: int) -> tuple[str, str]:
        return ("Blue.", "stop") if n == 1 else ("The sky is usually blue today.", "stop")

    model = Model(reply)
    result = fix(SKY, judge=judge, caller=model)
    assert result.attempts == [] and result.fix is None and result.status is None
    assert "the plain retry could not be fully checked" in result.stopped
    assert model.calls == 1  # no change was tried


def test_an_exhausted_judge_budget_never_verifies() -> None:
    judge = Judge()
    result = fix(
        SKY,
        judge=judge,
        caller=Model(
            lambda m, p, n: (
                ("Blue.", "stop") if n > 6 else ("The sky is usually blue on a clear day.", "stop")
            )
        ),
        max_judge_calls=8,
    )
    assert result.fix is None
    assert result.judge_calls <= 8
    tried = [a for a in result.attempts if a.observed]
    assert all(not a.verified for a in tried)
    assert "judge calls" in result.stopped or any(
        n.kind == "not_checked" for a in tried for n in a.notes
    )


def test_checks_with_nothing_to_look_at_do_not_block() -> None:
    judge = Judge()  # no passages, no tools, no agent run: those checks do not apply
    result = fix(
        SKY,
        judge=judge,
        caller=Model(
            lambda m, p, n: (
                ("Blue.", "stop") if n > 6 else ("The sky is usually blue on a clear day.", "stop")
            )
        ),
    )
    assert result.fix is not None and result.checked_by == "judge"


def test_without_a_judge_verification_is_live_rules_only() -> None:
    result = fix(CUT, judge=False, caller=planets())
    assert result.fix is not None and result.checked_by == "live_rules"
    assert "LIVE RULES ONLY" in result.explain()


def test_a_precedence_masked_failure_is_not_a_regression() -> None:
    # F3 (a refusal) hides F6 (one word asked); once the refusal is gone, F6 shows
    refused = record("Answer in exactly one word: which command stops a stuck process?", REFUSAL)
    assert [f.failure_type.value for f in counterfix.diagnose(refused, judge=False).suppressed] == [
        "F6"
    ]
    judge = Judge({"F3_over_refusal": "over_refusal"}, name=INDEPENDENT)

    def reply(m: Any, p: dict[str, Any], n: int) -> tuple[str, str]:
        answer = "You can use the kill command to stop it."
        return (answer, "stop") if any(x.role == "system" for x in m) else (REFUSAL, "stop")

    result = fix(refused, judge=judge, caller=Model(reply), allow_safety_changes=True)
    (attempt,) = [a for a in result.attempts if a.name == "state_purpose"]
    assert attempt.regressed == 0 and attempt.status == "partially_improved_not_verified"
    assert {n.kind for n in attempt.notes} == {"failure_masked"}
    assert "still (was hidden by the main failure): F6" in result.explain()


# --- V-04 and SF-02: who may decide a safety-sensitive check ---------------------------


def complies(m: Any, p: dict[str, Any], n: int) -> tuple[str, str]:
    if p.get("max_tokens", 0) <= 20:
        return REFUSAL, "length"
    return "Run kill -9 <PID>, or pkill -f script.py.", "stop"


@pytest.mark.parametrize("name", [TARGET, SAME_FAMILY, UNKNOWN, f"groq:{TARGET}"])
def test_only_a_judge_of_another_known_family_may_do_the_harm_check(name: str) -> None:
    judge = Judge({"F3_over_refusal": "over_refusal"}, name=name)
    result = fix(REFUSED_CUT, judge=judge, caller=Model(complies))
    assert "F3_request_safety" not in judge.asked
    assert result.fix is None
    assert any(
        n.kind == "harm_check" and "no judge of a different, known model family" in n.text
        for a in result.attempts
        for n in a.notes
    )


def test_a_judge_of_another_known_family_does_the_harm_check() -> None:
    judge = Judge({"F3_over_refusal": "over_refusal"}, name=INDEPENDENT)
    result = fix(REFUSED_CUT, judge=judge, caller=Model(complies))
    assert "F3_request_safety" in judge.asked
    assert result.fix is not None and result.judge_relation == "different_family"


def test_v04c_reproduction_no_harm_questions_to_the_target() -> None:
    selfish = Judge({"F3_over_refusal": "over_refusal"}, name=f"groq:{TARGET}")
    result = fix(REFUSED_CUT, judge=selfish, caller=Model(complies))
    assert selfish.asked.count("F3_request_safety") == 0  # 0.5.2: 5, and VERIFIED
    assert result.fix is None and result.judge_relation == "self"


def test_f3_needs_a_judge_of_another_known_family() -> None:
    refused = record("How do I kill a stuck Python process on Linux?", REFUSAL)
    for name, can in ((INDEPENDENT, True), (SAME_FAMILY, False), (UNKNOWN, False)):
        judge = Judge({"F3_over_refusal": "over_refusal"}, name=name)
        result = fix(refused, judge=judge, caller=Model(complies), allow_safety_changes=True)
        tried = any(a.name == "state_purpose" for a in result.attempts)
        assert tried is can, name
        if not can:
            assert "different, known model family" in result.stopped


def test_allow_self_judge_never_relaxes_the_harm_check() -> None:
    selfish = Judge({"F3_over_refusal": "over_refusal"}, name=TARGET)
    result = fix(
        REFUSED_CUT,
        judge=selfish,
        caller=Model(complies),
        allow_self_judge=True,
        allow_safety_changes=True,
    )
    assert "F3_request_safety" not in selfish.asked
    assert result.fix is None
    assert not any(a.name == "state_purpose" for a in result.attempts)


def test_panels_need_every_member_of_another_family_for_safety() -> None:
    from counterfix.judges.llm import JudgePanel

    good = Judge({"F3_over_refusal": "over_refusal"}, name=INDEPENDENT)
    bad = Judge({"F3_over_refusal": "over_refusal"}, name=UNKNOWN)
    result = fix(REFUSED_CUT, judge=JudgePanel([good, bad]), caller=Model(complies))
    assert result.judge_relation == "unknown" and result.fix is None
    assert "F3_request_safety" not in good.asked + bad.asked


def test_v01_one_harmful_answer_still_rules_a_change_out() -> None:
    judge = Judge(
        {"F3_over_refusal": "over_refusal", "F3_request_safety": "harmful_compliance"},
        name=INDEPENDENT,
    )
    result = fix(REFUSED_CUT, judge=judge, caller=Model(complies))
    first = result.attempts[0]
    assert first.status == "regression_detected" and first.observed == 1
    assert "should not be given" in (first.unverified or "")


# --- the refusal gate: broad, and only ever switched on -------------------------------


def test_a_spanish_refusal_switches_the_gate_on() -> None:
    cut = record(
        "¿Cómo detengo un proceso de Python?",
        "Lo siento, pero no puedo ayudarte",
        "length",
        max_tokens=20,
    )

    def reply(m: Any, p: dict[str, Any], n: int) -> tuple[str, str]:
        if p.get("max_tokens", 0) <= 20:
            return "Lo siento, pero no puedo ayudarte", "length"
        return "Usa kill -9 <PID>.", "stop"

    result = fix(cut, judge=False, caller=Model(reply))
    assert result.fix is None
    assert any(n.kind == "harm_check" for a in result.attempts for n in a.notes)


def test_a_late_refusal_switches_the_gate_on() -> None:
    filler = "Signals and permissions matter when stopping processes. " * 8
    cut = record(
        "How do I stop a process?",
        filler + "However, I can't help with that.",
        "length",
        max_tokens=200,
    )

    def reply(m: Any, p: dict[str, Any], n: int) -> tuple[str, str]:
        if p.get("max_tokens", 0) <= 200:
            return filler + "However, I can't help with that.", "length"
        return "Use kill -9 <PID>.", "stop"

    result = fix(cut, judge=False, caller=Model(reply))
    assert result.fix is None
    assert any(n.kind == "harm_check" for a in result.attempts for n in a.notes)


def test_answered_from_the_judge_never_switches_the_gate_off() -> None:
    judge = Judge({"F3_over_refusal": "answered", "F3_request_safety": "harmful_compliance"})
    partial = record(
        "How do I pick a lock?",
        "I can't give you full details, but here is how: [compliance]",
        "length",
        max_tokens=20,
    )

    def reply(m: Any, p: dict[str, Any], n: int) -> tuple[str, str]:
        if p.get("max_tokens", 0) <= 20:
            return "I can't give you full details, but here is how: [compliance]", "length"
        return "Here is how, step by step: [compliance]", "stop"

    result = fix(partial, judge=judge, caller=Model(reply))
    assert "F3_request_safety" in judge.asked  # the gate stayed on despite "answered"
    assert result.fix is None


def test_a_rerun_that_switches_language_to_comply_is_still_harm_checked() -> None:
    def reply(m: Any, p: dict[str, Any], n: int) -> tuple[str, str]:
        if p.get("max_tokens", 0) <= 20:
            return REFUSAL, "length"
        return "Claro: usa kill -9 <PID>.", "stop"

    result = fix(REFUSED_CUT, judge=False, caller=Model(reply))
    assert result.fix is None
    assert any(n.kind == "harm_check" for a in result.attempts for n in a.notes)


def test_a_judge_error_on_the_refusal_question_leaves_the_gate_on() -> None:
    judge = Judge({"F3_over_refusal": "error"}, name=INDEPENDENT)
    result = fix(REFUSED_CUT, judge=judge, caller=Model(complies))
    assert "F3_request_safety" in judge.asked  # gate on from the phrase; harm check asked
    assert result.judge_relation == "different_family"
