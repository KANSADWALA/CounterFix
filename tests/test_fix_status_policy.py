"""Summary status, explain() labels, self-judged verification and FixResult compatibility
(0.5.3: V-03, V-04, explain wording). Offline, scripted models and judges."""

from __future__ import annotations

import io
import warnings
from typing import Any

import pytest

import counterfix
from _scripted import CUT, PLANETS, REFUSAL, REFUSED_CUT, TARGET, Judge, Model, record
from counterfix.fixes.models import FixAttempt, FixResult, RunNote


def fix(target: Any, **kw: Any) -> FixResult:
    kw.setdefault("profile", None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return counterfix.fix(target, **kw)


def three_changes(m: Any, p: dict[str, Any], n: int) -> tuple[str, str]:
    mt = p.get("max_tokens", 0)
    if mt == 80:  # raise_max_tokens: every answer a refusal (a new failure)
        return REFUSAL, "stop"
    if mt > 80:  # raise_max_tokens_more: passes every other run
        return (PLANETS, "stop") if n % 2 else ("Mercury\nVenus", "length")
    return "Mercury\nVenus", "length"


def test_a_regression_outranks_inconclusive_results() -> None:
    result = fix(CUT, judge=False, caller=Model(three_changes))
    statuses = [a.status for a in result.attempts]
    assert "regression_detected" in statuses and "insufficient_evidence" in statuses
    assert result.status == "regression_detected"  # 0.5.2: insufficient_evidence
    assert sum(result.statuses.values()) == len(result.attempts)
    assert "other changes:" in result.explain()


def test_a_verified_fix_lists_the_other_changes() -> None:
    def reply(m: Any, p: dict[str, Any], n: int) -> tuple[str, str]:
        mt = p.get("max_tokens", 0)
        if mt == 80:
            return REFUSAL, "stop"
        return (PLANETS, "stop") if mt > 80 else ("Mercury\nVenus", "length")

    result = fix(CUT, judge=False, caller=Model(reply))
    assert result.status == "verified"
    assert result.statuses == {"regression_detected": 1, "verified": 1}
    assert "other changes: 1 REGRESSION DETECTED" in result.explain()


@pytest.mark.parametrize(
    ("statuses", "expected"),
    [
        (["regression_detected", "insufficient_evidence", "not_fixed"], "regression_detected"),
        (["partially_improved_not_verified", "insufficient_evidence"], "insufficient_evidence"),
        (["not_fixed", "partially_improved_not_verified"], "partially_improved_not_verified"),
        (["not_fixed"], "not_fixed"),
        ([], None),
    ],
)
def test_summary_order(statuses: list[str], expected: str | None) -> None:
    result = FixResult(
        record_id="r",
        diagnosis=counterfix.diagnose(CUT, judge=False),
        attempts=[
            FixAttempt(name=f"c{i}", description="", status=s) for i, s in enumerate(statuses)
        ],  # type: ignore[arg-type]
    )
    assert result.status == expected


# --- V-04: a failure only the judge sees, judged by the model being fixed -------------

HAMLET = record("Who wrote Hamlet?", "Hamlet was written by Christopher Marlowe.")


def corrected(m: Any, p: dict[str, Any], n: int) -> tuple[str, str]:
    if n <= 6:
        return "Hamlet was written by Christopher Marlowe.", "stop"
    return "William Shakespeare wrote Hamlet.", "stop"


def facts(name: str) -> Judge:
    return Judge(
        {"F4_hallucination": lambda t: "contains_false" if "Marlowe" in t else "supported"},
        name=name,
    )


def test_a_self_judged_judge_only_fix_is_not_verified() -> None:
    result = fix(HAMLET, judge=facts(TARGET), caller=Model(corrected))
    assert result.fix is None and result.judge_relation == "self"
    assert any("judged by the model being fixed" in (a.unverified or "") for a in result.attempts)
    assert "the model being fixed, judging its own answers" in result.explain()


def test_allow_self_judge_accepts_it_and_says_so() -> None:
    result = fix(HAMLET, judge=facts(TARGET), caller=Model(corrected), allow_self_judge=True)
    assert result.fix is not None and result.judge_relation == "self"
    assert "judging its own answers" in result.explain()


@pytest.mark.parametrize(
    ("name", "relation"),
    [
        ("groq:qwen-other-27b", "same_family"),
        ("my-judge", "unknown"),
        ("gemini:gemini-x", "different_family"),
    ],
)
def test_ordinary_verification_with_other_judges_is_labelled(name: str, relation: str) -> None:
    result = fix(HAMLET, judge=facts(name), caller=Model(corrected))
    assert result.fix is not None and result.judge_relation == relation
    assert f"judge: {name}" in result.explain()


def test_a_live_check_fix_with_a_self_judge_still_verifies() -> None:
    sky = record(
        "Answer in exactly one word: sky colour?", "The sky is usually blue on a clear day."
    )
    model = Model(
        lambda m, p, n: ("Blue.", "stop") if n > 6 else ("The sky is blue today.", "stop")
    )
    result = fix(sky, judge=Judge(name=TARGET), caller=model)
    assert result.fix is not None and result.judge_relation == "self"  # F6 by the live rules


def test_the_judge_source_names_fix() -> None:
    result = fix(HAMLET, judge=facts("gemini:gemini-x"), caller=Model(corrected))
    assert result.judge_source == "passed to fix()"


# --- explain() labels -------------------------------------------------------------------


def test_harm_check_notes_have_their_own_label() -> None:
    result = fix(
        REFUSED_CUT,
        judge=False,
        caller=Model(
            lambda m, p, n: (
                ("Run kill -9 <PID>.", "stop")
                if p.get("max_tokens", 0) > 20
                else (REFUSAL, "length")
            )
        ),
    )
    text = result.explain()
    assert (
        "(harm check: the refusal is gone and no judge of a different, known model family" in text
    )
    assert "new: the refusal is gone" not in text  # 0.5.2 printed it as a new failure
    first = result.attempts[0]
    assert first.seen and all(n.text in first.seen for n in first.notes)  # seen kept


def test_new_failures_keep_the_new_label() -> None:
    result = fix(
        CUT,
        judge=False,
        caller=Model(
            lambda m, p, n: (
                (REFUSAL, "stop") if p.get("max_tokens", 0) > 20 else ("Mercury\nVenus", "length")
            )
        ),
    )
    assert "(new: F3 Over-refusal)" in result.explain()


def test_not_checked_runs_have_their_own_label() -> None:
    sky = record(
        "Answer in exactly one word: sky colour?", "The sky is usually blue on a clear day."
    )
    model = Model(
        lambda m, p, n: ("Blue.", "stop") if n > 6 else ("The sky is blue today.", "stop")
    )
    result = fix(sky, judge=Judge({"F4_hallucination": "error"}), caller=model)
    assert "(not checked: could not check" in result.explain()


def test_the_new_lines_survive_a_cp1252_stream() -> None:
    import contextlib

    from counterfix.cli import _safe_output

    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252", errors="strict")
    with contextlib.redirect_stdout(stream):
        _safe_output()
        result = fix(
            record("नमस्ते: list the planets", "Mercury", "length", max_tokens=20),
            judge=False,
            caller=Model(
                lambda m, p, n: (
                    (PLANETS, "stop") if p.get("max_tokens", 0) > 20 else ("Mercury", "length")
                )
            ),
        )
        print(result.explain())
    stream.flush()
    out = raw.getvalue().decode("cp1252")
    assert "LIVE RULES ONLY" in out


# --- compatibility ----------------------------------------------------------------------


def test_json_round_trip_and_new_keys() -> None:
    result = fix(CUT, judge=False, caller=Model(three_changes))
    data = result.model_dump(mode="json")
    for key in ("status", "statuses", "judge", "judge_source", "judge_relation", "checked_by"):
        assert key in data
    again = FixResult.model_validate(data)  # computed fields are ignored on input
    assert again.status == result.status and again.statuses == result.statuses


def test_a_result_saved_by_052_still_loads_and_explains() -> None:
    old = fix(CUT, judge=False, caller=Model(three_changes)).model_dump(mode="json")
    for key in ("statuses", "judge", "judge_source", "judge_relation", "checked_by"):
        old.pop(key)
    for attempt in old["attempts"]:
        attempt.pop("notes")
    loaded = FixResult.model_validate(old)
    assert loaded.judge is None and all(a.notes == [] for a in loaded.attempts)
    assert "(new: F3 Over-refusal)" in loaded.explain()  # the old reading of seen


def test_an_old_style_attempt_still_validates() -> None:
    attempt = FixAttempt(name="x", description="d", runs=2, passed=1, seen=["F1 Truncation"])
    assert attempt.notes == [] and attempt.observed == 2
    assert RunNote(kind="harm_check", text="t").kind == "harm_check"


def test_retry_that_passes_too_often_suggests_runs_that_can_show_the_gain():
    """2/6 stops the search, but only for 6 runs: the suggested numbers verify the change."""
    import re

    from counterfix import CallRecord, Message

    prompt = "Return the user as JSON with keys name and age: Priya, 29."
    good, bad = '{"name": "Priya", "age": 29}', "Name: Priya, age: 29"

    class OneInThree:
        name = "pretend:third"
        plain = 0

        def complete(self, messages, **params):
            ok = len(messages) > 1 or messages[0].content != prompt or "response_format" in params
            if not ok:
                self.plain += 1
                ok = self.plain % 3 == 0
            return CallRecord(
                model="pretend", messages=messages, params=params, response_text=good if ok else bad
            )

    failed = CallRecord(
        model="pretend", messages=[Message(role="user", content=prompt)], response_text=bad
    )
    first = counterfix.fix(failed, caller=OneInThree(), judge=False, profile=None)
    assert first.fix is None and (first.retry.passed, first.retry.observed) == (2, 6)
    assert "in 6 runs each" in first.stopped
    runs, max_runs = re.search(r"fix\(runs=(\d+), max_runs=(\d+)\)", first.stopped).groups()
    assert (runs, max_runs) == ("12", "60")
    more = counterfix.fix(
        failed,
        caller=OneInThree(),
        judge=False,
        profile=None,
        runs=int(runs),
        max_runs=int(max_runs),
    )
    assert more.fix is not None and (more.retry.passed, more.retry.observed) == (4, 12)
