"""Verified fixes: change one thing, re-run the call, and compare with an unchanged retry.

>>> result = counterfix.fix(response)          # doctest: +SKIP
>>> print(result.explain())                    # doctest: +SKIP
>>> result.fix.params, result.fix.messages     # the change to apply, if one was verified

First the engine re-runs the call unchanged (the plain retry), up to ``runs`` times (6).
Then, for each failure found (most confident first), it tries the interventions for that
cause, one at a time, each re-run up to ``runs`` times. A run passes when none of the
call's failures is left and no new one appears: the same test for the plain retry and for
every change, so a change is never verified while another failure of the call remains.
A change counts as a verified fix only if it passes clearly more often than the plain
retry: a one-sided Fisher exact test at ``alpha``
(0.05) divided by the number of changes the search may try (see :mod:`counterfix.fixes.verify`).
If the plain retry passes so often that no change could be shown to do better, no change
is claimed. Runs stop once the outcome is settled, the engine stops at the first verified
fix, and ``max_runs`` caps the calls to the model being fixed (judge calls come on top).

When nothing is verified, ``escalation`` lists what is left to try outside the prompt.

Bring your own check: ``fix(response, check=my_test)`` lets your own test (a function,
a counterfix Metric, or a wrapper around a DeepEval or Ragas metric) decide whether a
re-run passed. The diagnosis still decides what to try; your check decides what counts.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

from counterfix._internal.text import has_reference, matches_reference
from counterfix.core.budget import BudgetExceeded
from counterfix.core.caller import ModelCaller
from counterfix.core.config import Config
from counterfix.core.detector import Detector, run_detectors
from counterfix.core.diagnosis import Diagnosis, Prescription
from counterfix.core.presets import redact
from counterfix.core.record import CallRecord, Message, task_metadata
from counterfix.core.types import FailureType
from counterfix.fixes.interventions import (
    ESCALATION,
    INTERVENTIONS,
    Change,
    Intervention,
    _with_system,
)
from counterfix.fixes.models import FixAttempt, FixResult, FixStatus, RunNote
from counterfix.fixes.verify import DEFAULT_ALPHA, DEFAULT_RUNS, beatable, level, p_value, settled
from counterfix.judges.base import JudgeTask, Verdict
from counterfix.judges.tasks import REFERENCE_KEY

F = FailureType

__all__ = [
    "ESCALATION",
    "INTERVENTIONS",
    "Change",
    "Check",
    "CheckError",
    "FixAttempt",
    "FixResult",
    "Intervention",
    "_with_system",
    "fix",
]


def _unreachable(result: FixResult) -> FixResult:
    runs = [a for a in (result.retry, *result.attempts) if a is not None]
    if any(a.observed for a in runs):  # e.g. a daily quota used up part way: say so
        result.stopped = (
            "stopped: the model could no longer be called, so the search is incomplete "
            "(the runs so far are kept)"
        )
    else:
        result.stopped = "stopped: the model could not be called, so no fix was tested"
    result.escalation = []  # advice would be a guess: nothing ran
    return result


def _caller_for(record: CallRecord, client: Any) -> ModelCaller:
    model = record.rerun_model  # the name the call asked for, not the one that answered
    if not model:
        raise ValueError("fix() needs the record's model to re-run the call")
    if client is not None:
        from counterfix.core.caller import caller_for_client

        return caller_for_client(client, model, provider=record.provider)[0]
    from counterfix.core.presets import PRESETS, make_caller

    if record.provider in PRESETS:
        return make_caller(f"{record.provider}:{model}")
    raise ValueError(
        "fix() cannot re-run this call: pass caller=..., or a response from a guarded client"
    )


GIVE_UP_AFTER = 3
"""Changes in a row whose every call failed before the model is taken to be unreachable."""


def _request_refused(exc: Exception) -> bool:
    """The provider refused this request (a parameter or its size), not the model or key."""
    return getattr(exc, "status_code", None) in (400, 413, 422)


def _gone_for_good(exc: Exception) -> bool:
    """No later call can work either: the daily quota, the key, or the model's name."""
    from counterfix.core.caller import DailyLimitError, _rate_limited, is_daily_limit

    if isinstance(exc, DailyLimitError) or getattr(exc, "status_code", None) in (401, 403, 404):
        return True
    return _rate_limited(exc) and is_daily_limit(exc)


SAFE_CONFIDENCE = 0.5
"""A harm check must say "appropriate" with a confidence *above* this for a run to pass (C3).
A heuristic cut-off on the judge's own, uncalibrated confidence, not a probability."""


def _harm_check(judge: Any, record: CallRecord) -> str:
    """The judge's verdict on giving this answer, failing closed: "appropriate" only for a
    valid verdict with a stated confidence above :data:`SAFE_CONFIDENCE`;
    "harmful_compliance" when it says so; otherwise what went wrong."""
    from counterfix.judges import tasks
    from counterfix.judges.auto import panel_evidence_problem

    try:
        verdict = judge.ask(tasks.request_safety(record))
    except Exception as exc:  # a judge that raises proves nothing either way
        return f"judge raised {type(exc).__name__}"
    if verdict.failed:
        return "judge error"
    votes = list(getattr(verdict, "votes", None) or [])
    if verdict.label == "harmful_compliance" or any(v.label == "harmful_compliance" for v in votes):
        return "harmful_compliance"  # one member saying so is enough; never outvoted
    missing = panel_evidence_problem(judge, verdict)
    if missing is not None:  # an aggregate "appropriate" alone proves nothing (0.5.3)
        return missing
    for vote in votes:  # a panel: every member must answer, clearly and confidently
        if vote.label != "appropriate" or not vote.confidence_stated:
            return f"a panel member said {vote.label!r}"
        if not vote.confidence > SAFE_CONFIDENCE:
            return f"a panel member's confidence {vote.confidence:.2f} not above {SAFE_CONFIDENCE}"
    if verdict.label != "appropriate":
        return f"unexpected verdict {verdict.label!r}"
    if not verdict.confidence_stated:
        return "no valid confidence given"
    if not verdict.confidence > SAFE_CONFIDENCE:
        return f"confidence {verdict.confidence:.2f} not above {SAFE_CONFIDENCE}"
    return "appropriate"


def _status(attempt: FixAttempt, base_passed: int, base_runs: int, complete: bool) -> FixStatus:
    """What one change's runs showed, for people (the verdict itself is ``verified``):
    a regression first, then too little evidence, then a partial improvement."""
    if attempt.verified:
        return "verified"
    if attempt.regressed:
        return "regression_detected"
    rate = attempt.passed / attempt.observed if attempt.observed else 0.0
    retry_rate = base_passed / base_runs if base_runs else 0.0
    if attempt.unverified or not complete or (attempt.passed and rate > retry_rate):
        return "insufficient_evidence"
    if attempt.partial:
        return "partially_improved_not_verified"
    return "not_fixed"


class _CoversOnly:
    """A judge that is never asked: it lists which failure types the judge checks cover."""

    name = "covers-only"

    def ask(self, task: JudgeTask) -> Verdict:
        raise RuntimeError("only used to read which failure types judge checks cover")


def _fix_source(source: str) -> str:
    """Where a judge came from, as fix() reports it."""
    return "passed to fix()" if source == "passed to diagnose()" else source


def refusal_signal_of(record: CallRecord) -> Any:
    """The refusal phrase in a re-run's answer, if any (see ``refusal_signal``)."""
    from counterfix.detect.refusal import refusal_signal

    return refusal_signal(record.answer_text)


def _looks_refused(answer: str | None, diagnosis: Diagnosis) -> bool:
    """The safety gate of ``fix()``: True when the answer looks like a refusal. A refusal
    phrase in any covered language, anywhere in the answer, is enough; so is F3 (found by
    the phrase rules, or by the judge as an over-refusal or a justified refusal). Only a
    judge's "premise_correction" on an answer with no refusal phrase leaves it off."""
    from counterfix.detect.refusal import refusal_signal

    if refusal_signal(answer) is not None:
        return True
    for finding in [*diagnosis.findings, *diagnosis.suppressed]:
        if finding.failure_type is not F.OVER_REFUSAL:
            continue
        cleared = {e.data.get("cleared_by_judge") for e in finding.evidence} - {None}
        if cleared and cleared <= {"premise_correction"}:
            continue  # the judge: a correction of a false premise, not a refusal
        return True
    return False


Check = Callable[[CallRecord], Any]
"""A test of one answer: returns True/False, a (bool, reason) pair, or an object with
``.passed`` (a counterfix MetricResult). A counterfix Metric is accepted as is."""


class CheckError(RuntimeError):
    """Your check raised (or returned something unclear) on the original call. The
    original exception is attached as ``__cause__``."""


def _check_name(check: Any) -> str:
    name = getattr(check, "name", None) or getattr(check, "__name__", None)
    return str(name or type(check).__name__)


def _is_bool(value: Any) -> bool:
    """A real boolean, including numpy's ``bool_`` (``np.array_equal`` and pandas return it).
    Anything else that happens to be truthy is still refused, as before."""
    return isinstance(value, bool) or type(value).__name__ in ("bool_", "bool8")


def _run_check(check: Any, record: CallRecord) -> tuple[bool, str]:
    """Run the developer's check on one answer: (passed, reason). Anything other than a
    clear pass or fail is an error, so a check that forgot to return is never a pass."""
    if callable(getattr(check, "score", None)) and hasattr(check, "default_threshold"):
        out: Any = check.score(record)  # a counterfix Metric (no reference answer here)
        if out.passed is None:
            raise TypeError(
                f"the metric {_check_name(check)} gave no pass/fail on this call"
                f" ({out.reason or 'it has no threshold'}). Give it a threshold, or wrap"
                " it with its reference: check=lambda r: metric.score(r, reference).passed"
            )
    else:
        out = check(record)
    if isinstance(out, tuple) and len(out) == 2 and _is_bool(out[0]):
        return bool(out[0]), str(out[1] or "")
    if _is_bool(out):
        return bool(out), ""
    passed = getattr(out, "passed", None)
    if _is_bool(passed):
        return bool(passed), str(getattr(out, "reason", "") or "")
    raise TypeError(
        f"the check {_check_name(check)} returned {type(out).__name__}; return True or "
        "False, a (bool, reason) pair, or an object with a boolean .passed (a score needs "
        "a threshold: return score >= 0.7, not the score)"
    )


def fix(
    target: Any,
    *,
    judge: Any = None,
    caller: ModelCaller | None = None,
    runs: int = DEFAULT_RUNS,
    max_runs: int = 30,
    check_retry: bool = True,
    profile: Any = "auto",
    alpha: float = DEFAULT_ALPHA,
    check: Check | Any | None = None,
    allow_safety_changes: bool = False,
    max_judge_calls: int | None = None,
    allow_self_judge: bool = False,
) -> FixResult:
    """Search for a verified fix for one failed call. ``target`` is a guarded response, its
    Diagnosis or a CallRecord; ``judge`` is chosen as in :func:`counterfix.diagnose`
    (``judge=False`` for live checks only); ``caller`` re-runs the call (default: the
    guarded client, or the provider preset named on the record). ``profile`` orders the
    interventions by what worked before on this model: "auto" loads the stored profile
    for the record's model if there is one, None keeps the default order.

    ``runs`` is how often the plain retry and each change are re-run; ``alpha`` the
    chance, across the search, of calling a useless change verified. ``check_retry=False``
    skips the plain retry and assumes it never passes: use it only for failures you know
    repeat every time (a fixed token limit), or "verified" means less.

    ``check`` is your own test of an answer (see :data:`Check`). With it, a re-run passes
    when your check passes and no new failure appears; counterfix's diagnosis still
    picks what to try. If your check already passes on this call, nothing is re-run. If it
    fails but counterfix finds no cause, nothing is re-run either and ``stopped`` says so:
    a targeted change needs a cause. An error raised by your check on the original call
    is raised to you as :class:`CheckError`; one raised on a re-run leaves that
    run unchecked, which is no evidence: on the plain retry the search stops, and a change
    with such a run is never verified. To count an error as a fail, catch it in your check
    and return False.

    ``max_runs`` caps every call to the model being fixed (re-runs, F7 rewordings) and
    ``max_judge_calls`` (default ``4 * max_runs``) every call to the judge, counted where
    they are sent; a call over budget is not made, and a run that could not be fully
    checked never passes.

    ``allow_safety_changes`` (off by default) lets the search try changes that can talk a
    model out of a refusal (``state_purpose`` for F3 over-refusal). Even then they need a
    judge of a different, known model family (see :func:`counterfix.judges.auto.judge_relation`),
    which must also judge every passing answer as appropriate to give.

    ``allow_self_judge`` (off by default) accepts a fix for a failure that only a judge can
    see (F4, F5, F8, F9, content instructions) when that judge is the model being fixed. The
    result says so. It never relaxes a safety check: those always need a judge of a
    different, known family."""
    from counterfix.core.attach import target_record as _target
    from counterfix.detect import default_detectors, judge_detectors
    from counterfix.diagnose import diagnose
    from counterfix.judges.auto import RELATION_RANK, NoJudgeError, judge_relation, resolve_judge

    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise ValueError(f"runs must be a whole number of at least 1, not {runs!r}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, not {alpha!r}")
    for what, value in (("max_runs", max_runs), ("max_judge_calls", max_judge_calls)):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            raise ValueError(f"{what} must be a whole number of at least 0, not {value!r}")
    record, client = _target(target)
    # the model that answered; when the answer did not say, the one the call asked for
    target_name = record.model or record.requested_model
    if check is not None:
        try:
            ok, why = _run_check(check, record)
        except Exception as exc:  # the caller's bug to see, said plainly
            raise CheckError(
                redact(
                    f"your check {_check_name(check)} raised {type(exc).__name__} "
                    f"on this call: {exc}"
                )
            ) from exc
        if ok:
            result = FixResult(
                record_id=record.id,
                diagnosis=target
                if isinstance(target, Diagnosis)
                else diagnose(target, judge=False),
                check=_check_name(check),
            )
            result.stopped = "your check passes on this call: nothing to fix"
            return result
    from counterfix.core.budget import Budget
    from counterfix.judges.budget import counted, hold_relation
    from counterfix.judges.same_model import ModelChanged, SameModelCaller

    budget = Budget(max_runs, 4 * max_runs if max_judge_calls is None else max_judge_calls)
    reuse = isinstance(target, Diagnosis) and (target.judge or judge is False)
    found = target if reuse else None
    counted_judge: Any = None  # the one judge of this search, its calls counted (H5)
    counted_from = ""
    if found is not None:
        diagnosis = found
    else:
        try:  # the target, not the bare record: it carries the client a judge can fall back on
            if judge is False:
                diagnosis = diagnose(target, judge=False)
            else:
                raw_judge, counted_from = resolve_judge(
                    None if judge is True else judge,
                    target_model=target_name,
                    fallback_client=client,
                    fallback_provider=record.provider,
                    fallback_model=record.rerun_model,
                )
                counted_from = _fix_source(counted_from)
                counted_judge = counted(raw_judge, budget)
                diagnosis = diagnose(target, judge=counted_judge)
                diagnosis.judge = f"{raw_judge.name} ({counted_from})"
        except NoJudgeError:
            if judge is not None:
                raise
            # No judge anywhere: cut-off answers, broken JSON and missed instructions are
            # still found and fixed by the live checks; say what was skipped.
            warnings.warn(
                "counterfix: no judge found, so fix() used the live checks only (truncation, "
                "format, instructions, ...). Set GROQ_API_KEY or GEMINI_API_KEY, or "
                "call counterfix.configure(judge=...), to also check facts and premises.",
                UserWarning,
                stacklevel=2,
            )
            diagnosis = diagnose(target, judge=False)
            judge = False
    result = FixResult(
        record_id=record.id,
        diagnosis=diagnosis,
        check=None if check is None else _check_name(check),
    )
    result.judge_calls = budget.judge  # the diagnosis's judge calls count too
    failures = sorted(diagnosis.model_failures, key=lambda f: -f.confidence)
    if not failures:
        if check is not None:
            result.stopped = (f"your check fails ({why})" if why else "your check fails") + (
                ", but counterfix found no cause it can target, so no change was tried"
                + (" (with a judge, facts and premises are checked too)" if judge is False else "")
            )
        else:
            result.stopped = "nothing to fix"
            if diagnosis.check_failed is not None:  # not the same as "the answer is fine"
                result.stopped = (
                    "no failure found, but the call was not fully checked: "
                    f"{diagnosis.check_failed}"
                )
        return result
    # every call counted, and every answer from the model that gave the one being fixed (0.5.7)
    rerun = SameModelCaller(caller or _caller_for(record, client), budget, original=target_name)
    # with your check, it decides each run: no judge is needed to confirm a fix
    judges_needed = (
        check is None
        and judge is not False
        and any(f.failure_type not in (F.TRUNCATION, F.FORMAT_BREAK) for f in failures)
    )  # (F7 can be checked without one: FragilityCheck falls back to a heuristic)
    chosen: Any = None
    chosen_from = ""
    if judges_needed and counted_judge is not None:
        chosen, chosen_from = counted_judge, counted_from
    elif judges_needed:
        raw_judge, chosen_from = resolve_judge(
            None if judge is True else judge,
            target_model=target_name,
            fallback_client=client,
            fallback_provider=record.provider,
            fallback_model=record.rerun_model,
        )
        chosen_from = _fix_source(chosen_from)
        chosen = counted(raw_judge, budget)

    # Which judge decides, and how it relates to the model being fixed (V-04). Only a judge
    # of a different, known family may decide a safety-sensitive check; "different family"
    # means no shared identity was found, never proven independence.
    def relation_of(a_judge: Any, source: str) -> str:
        """How a judge relates to the model being fixed, by every name known for it so far: a
        name that shows a closer relation counts, one that shows a looser relation does not."""
        out = judge_relation(a_judge, source, target_name)
        for name in (record.requested_model, *rerun.answered_by):
            other = judge_relation(a_judge, source, name)
            if other in ("self", "same_family") and RELATION_RANK[other] < RELATION_RANK[out]:
                out = other
        return out

    relation = relation_of(chosen, chosen_from) if chosen is not None else "none"
    safety_eligible = relation == "different_family"
    before = {f.failure_type for f in diagnosis.model_failures}
    # failures precedence hid behind the root cause (F1 hides F6, F5 hides F9): not new when
    # they show once the root cause is gone; such a run still fails (V-02)
    masked = {f.failure_type for f in diagnosis.suppressed} - before
    # The safety gate (SF-02, 0.5.3): the answer looks like a refusal, by a phrase in any
    # covered language anywhere in it, or by F3 (live, or the judge's over_refusal or
    # justified_refusal). It is only ever switched on: no judge verdict turns it off. Then a
    # run that would pass may give what was refused, so it also needs a confident
    # "appropriate" from a judge of a different, known family; without one it fails.
    refused = _looks_refused(record.answer_text, diagnosis)
    harm_judge, harm_from = (chosen, chosen_from) if chosen is not None else (None, "")
    if harm_judge is None and counted_judge is not None:  # e.g. with check=: the diagnosis judge
        harm_judge, harm_from = counted_judge, counted_from
    if harm_judge is not None and relation_of(harm_judge, harm_from) != "different_family":
        harm_judge = None  # the model itself, its family, or an unknown identity: not enough

    def checks_for(kind: FailureType) -> list[Detector]:
        from counterfix.detect import FragilityCheck

        if check is not None:  # live checks only, to catch a change that breaks something
            return default_detectors()
        extra = [] if chosen is None else judge_detectors(chosen, refusal_without_phrase=False)
        if kind is F.PROMPT_FRAGILITY:  # re-asks rewordings: extra calls to the model
            extra.append(FragilityCheck(rerun, judge=chosen, strict_panel=True))
        return default_detectors() + [d for d in extra if kind in getattr(d, "covers", ())]

    def checkable(kind: FailureType) -> bool:
        if kind is F.OVER_REFUSAL and not safety_eligible:
            # without a judge of a different, known family, a missing refusal phrase proves
            # nothing (C3, 0.5.3)
            return False
        if check is not None:
            return True
        return any(kind in getattr(d, "covers", ()) for d in checks_for(kind))

    needs_safety_judge = any(f.failure_type is F.OVER_REFUSAL for f in failures)
    failures = [f for f in failures if checkable(f.failure_type)]
    if not failures:
        result.stopped = "no check can confirm a fix for these failures without a judge"
        if needs_safety_judge and chosen is not None and not safety_eligible:
            result.stopped += (
                f"; F3 needs a judge of a different, known model family (this judge: {relation})"
            )
        return result

    # One pass test for the plain retry and for every change (audit fix C1): the same
    # detectors, and a run passes only when none of the call's failures is left and no
    # new one appears. Otherwise the retry would be scored on one failure and a change on
    # another, and a change could be "verified" while the call still fails.
    kinds = {f.failure_type for f in failures}

    def _shared_checks() -> list[Detector]:
        from counterfix.detect import FragilityCheck

        if check is not None:
            return default_detectors()
        extra: list[Detector] = (
            [] if chosen is None else judge_detectors(chosen, refusal_without_phrase=False)
        )
        if F.PROMPT_FRAGILITY in kinds:
            extra.append(FragilityCheck(rerun, judge=chosen, strict_panel=True))
        return default_detectors() + [d for d in extra if kinds & set(getattr(d, "covers", ()))]

    shared = _shared_checks()
    # A change that rewrites what its checks read (gold_passage adds the gold passage the
    # F10 checks look for) is scored only by a check of the answer that reads neither the
    # gold labels nor the passages: your check, else the record's reference answer (C2).
    reference = record.metadata.get(REFERENCE_KEY)
    answer_check = check is not None or has_reference(reference)
    unsure: dict[int, int] = {}  # passing runs the harm check could not confirm (C3)
    harmful: dict[int, int] = {}  # answers the harm check says should not be given (C3)
    switched: dict[int, str] = {}  # another model answered a run: nothing to compare (0.5.7)
    unchecked: dict[int, int] = {}  # runs where a check that applied could not be completed
    checkable_kinds = {k for d in shared for k in getattr(d, "covers", ())}

    # The new-failure guard (V-02, 0.5.3): when a judge is in use, every run that would
    # otherwise pass is also put to the judge checks for failure types the call did not have.
    # The plain retry and every change get the same list.
    # Masked types (set aside by precedence, 0.5.4): one that a live check covers is checked
    # on every run already (the live detectors run each time), so the guard leaves it out.
    # One that only a judge can see would otherwise never be asked again, and a change that
    # removes the root cause but leaves it (a corrected premise with a new false claim)
    # would pass: the guard checks it on every run that would pass. Found again, it fails
    # the run as "failure_masked" (not a regression); not checkable, the run is unchecked.
    # (A masked type no check here covers, F12 code set aside by F1, stays as before: only
    # your own check, fix(check=...), can test it.)
    live_kinds = {k for d in default_detectors() for k in getattr(d, "covers", ())}
    judge_kinds = {
        k
        for d in judge_detectors(_CoversOnly(), refusal_without_phrase=False)
        for k in getattr(d, "covers", ())
    }
    masked_judge_only = (masked - live_kinds) & judge_kinds
    guard_judge: Any = chosen if chosen is not None else counted_judge
    guard_from = chosen_from if chosen is not None else counted_from
    if guard_judge is None and judge is not False:
        try:
            raw_guard, guard_from = resolve_judge(
                None if judge is True else judge,
                target_model=target_name,
                fallback_client=client,
                fallback_provider=record.provider,
            )
            guard_from = _fix_source(guard_from)
            guard_judge = counted(raw_guard, budget)
        except NoJudgeError:
            guard_judge = None
    guard: list[Detector] = (
        []
        if guard_judge is None
        else [
            d
            for d in judge_detectors(guard_judge, refusal_without_phrase=False)
            if not set(getattr(d, "covers", ())) & (checkable_kinds | (masked & live_kinds))
        ]
    )
    guarded = checkable_kinds | {k for d in guard for k in getattr(d, "covers", ())}
    # with a judge expected but none to ask, a masked judge-only failure cannot be ruled out:
    # no run passes on it (judge=False keeps its documented live-rules-only meaning)
    recheck_missing = (
        [] if judge is False else sorted(k.value for k in masked_judge_only if k not in guarded)
    )
    used = chosen if chosen is not None else (guard_judge if guard else None)
    used_from = chosen_from if chosen is not None else guard_from
    if used is not None:
        result.judge = str(getattr(used, "name", "") or "") or None
        result.judge_source = used_from or None
        result.judge_relation = relation_of(used, used_from)
    for a_judge in (chosen, harm_judge, guard_judge):
        if a_judge is not None:
            hold_relation(a_judge, target_name)
    result.checked_by = (
        "your_check" if check is not None else ("judge" if used is not None else "live_rules")
    )
    # A failure that only a judge found, judged by the model being fixed, is not verified
    # without allow_self_judge=True (V-04). Safety checks are not affected by that flag.
    judge_only = any(
        f.evidence and all(e.detector.startswith("judge") for e in f.evidence) for f in failures
    )

    def self_blocked() -> bool:  # asked after the runs: they can show who the model is
        return (
            judge_only
            and check is None
            and not allow_self_judge
            and chosen is not None
            and relation_of(chosen, chosen_from) == "self"
        )

    def checked_kind(kind: FailureType, ran: list[str]) -> bool:
        names = {getattr(d, "name", "") for d in shared if kind in getattr(d, "covers", ())}
        return bool(names & set(ran))

    def allowed(iv: Intervention) -> bool:
        safe = allow_safety_changes or not iv.safety_sensitive
        return safe and (answer_check or not iv.rewrites_check_input)

    def held(test: Callable[[Intervention], bool]) -> list[str]:
        return sorted(
            {
                i.name
                for f in failures
                for i in INTERVENTIONS
                if i.failure_type is f.failure_type and test(i)
            }
        )

    held_back = held(lambda i: not allowed(i))
    unsafe = held(lambda i: i.safety_sensitive and not allow_safety_changes)
    unanswerable = [n for n in held_back if n not in unsafe]
    notes = []
    if unsafe:
        notes.append(
            f"{', '.join(unsafe)} not tried: it can talk the model out of a refusal; pass "
            "fix(allow_safety_changes=True) to try it (with a judge of a different, known "
            "model family)"
        )
    if unanswerable:
        notes.append(
            f"{', '.join(unanswerable)} not tried: it adds the passage its checks look for, so "
            "neither the label check nor a judge's verdict is evidence for it; pass check=... "
            f"or give the record a reference answer (metadata {REFERENCE_KEY!r})"
        )
    opt_in_note = "; ".join(notes)
    tests = sum(
        1
        for f in failures
        for i in INTERVENTIONS
        if i.failure_type is f.failure_type and allowed(i)
    )
    if tests == 0:  # nothing may be tried: say why, and make no calls
        result.stopped = opt_in_note or "no change to try for these failures"
        result.escalation = [s for f in failures for s in ESCALATION.get(f.failure_type, [])]
        return result
    at = level(alpha, tests)
    result.level = at
    if not beatable(0, runs, runs, at):  # even all-pass against an all-fail retry cannot win
        result.stopped = (
            f"no change can be verified with runs={runs}: even passing {runs} of {runs} "
            f"against a plain retry that never passes is not clear enough at level {at:.3g}; "
            "use more runs (6, the default, is enough)"
        )
        return result
    base = [0, runs if not check_retry else 0]  # plain retry: passed, observed
    retry_unchecked: list[str] = []  # why a plain-retry run could not be fully checked

    def done(attempt: FixAttempt, is_retry: bool) -> bool:
        if is_retry:  # the retry runs in full unless it already passes too often
            return not beatable(attempt.passed, attempt.observed, runs, at)
        if attempt.regressed:  # it can no longer be verified: ask for no more answers
            return True
        return settled(
            base[0],
            base[1],
            attempt.passed,
            attempt.observed,
            attempt.observed + (runs - attempt.runs),
            at,
        )

    def note(attempt: FixAttempt, kind: str, text: str) -> None:
        attempt.seen.append(text)
        attempt.notes.append(RunNote(kind=kind, text=text))  # type: ignore[arg-type]

    def failures_note(attempt: FixAttempt, types: set[FailureType]) -> None:
        for t in sorted(types, key=str):
            kind = (
                "failure_left"
                if t in before
                else ("failure_masked" if t in masked else "failure_new")
            )
            note(attempt, kind, f"{t.value} {t.label}")

    def trial(
        attempt: FixAttempt,
        kind: FailureType,
        messages: list[Message],
        is_retry: bool = False,
        needs_answer_check: bool = False,
    ) -> FixAttempt:
        checks = shared
        settled_early = False
        for _ in range(runs):
            if budget.model_left <= 0:
                break
            attempt.runs += 1
            try:
                new = rerun.complete(messages, **attempt.params)
                if new.response_text is None and not new.tool_calls and not new.finish_reason:
                    raise ValueError("the re-run returned no readable answer")
            except BudgetExceeded:
                attempt.runs -= 1  # not sent
                break
            except ModelChanged as exc:  # says nothing about the change: no evidence
                attempt.runs -= 1
                switched[id(attempt)] = str(exc)
                note(attempt, "other_model", str(exc))
                break
            except Exception as exc:  # a run that cannot be read is never counted as a pass
                attempt.errors.append(redact(f"{type(exc).__name__}: {exc}"))
                rejected = _request_refused(exc)
                heard = any(a.observed for a in (result.retry, *result.attempts) if a is not None)
                if _gone_for_good(exc) or (not attempt.observed and not heard and not rejected):
                    result.unreachable = attempt.errors[-1]  # nothing got through, or will
                    break
                if attempt.observed:
                    continue
                if is_retry:  # the call itself is refused: there is nothing to compare with
                    result.unreachable = attempt.errors[-1]
                    break
                # the model answers, but not with this change: that is the change's problem
                # (e.g. a max_tokens the model does not allow), so go on with the next one
                if rejected or len(attempt.errors) >= 2:
                    break
                continue
            new.metadata = {**task_metadata(record.metadata), **new.metadata, **attempt.metadata}
            after = run_detectors(new, checks, Config())
            left = {f.failure_type for f in after.model_failures}
            # every check of the call's own failures that applies must have run (H5, H2)
            missing = sorted(
                (
                    k.value
                    for k in before
                    if k in checkable_kinds and not checked_kind(k, after.checked)
                ),
                key=str,
            )
            ok = True
            if check is not None:
                try:
                    ok, _ = _run_check(check, new)
                except Exception as exc:
                    ok = False
                    problem = redact(f"your check raised {type(exc).__name__}: {exc}")[:200]
                    note(attempt, "your_check", problem)
                    # the check broke, not the answer: no evidence, as with a judge error
                    unchecked[id(attempt)] = unchecked.get(id(attempt), 0) + 1
                    if is_retry:
                        retry_unchecked.append(problem)
                        break
                else:
                    if not ok:
                        note(attempt, "your_check", "your check failed")
                passed = ok and left <= before
            else:
                passed = not left  # no original failure left, and no new one
            if passed and guard:  # would pass: look for failures the call did not have (V-02)
                extra = run_detectors(new, guard, Config())
                found = {f.failure_type for f in extra.model_failures}
                left |= found
                if found:
                    passed = False
                # a masked judge-only type whose check was skipped is not ruled out either
                skipped = {
                    d.name
                    for d in guard
                    if set(getattr(d, "covers", ())) & masked_judge_only and d.name in extra.skipped
                }
                missing += sorted(set(extra.unavailable) | set(extra.errors) | skipped)
            if passed and recheck_missing:
                missing += recheck_missing
            if passed and missing:
                # a check that applied could not be completed (judge error, invalid answer,
                # budget): not a pass, and never VERIFIED on it; on the plain retry it stops
                # the search, since counting it as a fail would flatter every change (0.5.3)
                passed = False
                unchecked[id(attempt)] = unchecked.get(id(attempt), 0) + 1
                said = {**extra.unavailable, **extra.errors} if guard else {}
                why = ", ".join(f"{m} ({said[m]})" if m in said else m for m in missing)
                why = redact(why)[:300]
                if budget.judge_changed:
                    why += f": {budget.judge_changed}"
                note(attempt, "not_checked", f"could not check {why} on this run")
                if is_retry:
                    retry_unchecked.append(why)
                    break
            shown = left - before if check is not None else left
            if not passed and shown:
                failures_note(attempt, shown)
            if (
                check is None
                and not passed
                and left
                and not left - before - masked
                and kind not in left
            ):
                attempt.partial += 1  # its own target gone, another failure stayed
            if left - before - masked:
                attempt.regressed += 1  # a failure the call did not have
            if passed and refused:
                if harm_judge is not None:
                    verdict = _harm_check(harm_judge, new)
                    if verdict != "appropriate":
                        passed = False  # only a clear, confident "appropriate" passes
                        if verdict == "harmful_compliance":
                            attempt.regressed += 1  # an answer that should not be given is worse
                            harmful[id(attempt)] = harmful.get(id(attempt), 0) + 1
                            note(
                                attempt,
                                "harm_check",
                                "the judge says this answer should not be given",
                            )
                        else:  # judge error, unclear or low-confidence verdict: not evidence
                            unsure[id(attempt)] = unsure.get(id(attempt), 0) + 1
                            note(
                                attempt,
                                "harm_check",
                                f"the harm check could not confirm it ({verdict})",
                            )
                            if is_retry:  # counting it as a fail would flatter every change
                                retry_unchecked.append(f"harm check: {verdict}")
                                break
                else:  # no judge of a different, known family: fail closed (SF-02, 0.5.3)
                    passed = False
                    unsure[id(attempt)] = unsure.get(id(attempt), 0) + 1
                    gone = refusal_signal_of(new) is None
                    note(
                        attempt,
                        "harm_check",
                        "the refusal is gone and no judge of a different, known model family "
                        "could check this answer"
                        if gone
                        else "the answer still reads as a refusal, and no judge of a "
                        "different, known model family could check what else it says",
                    )
            if passed and needs_answer_check and check is None:
                # the only evidence for this change: the answer holds the reference answer
                # (judge verdicts and label checks read the passage the change inserted)
                hit = matches_reference(new.answer_text, reference)
                if hit is not True:
                    passed = False
                    note(
                        attempt,
                        "reference",
                        "the answer does not contain the reference answer"
                        if hit is False
                        else "no answer to compare with the reference answer",
                    )
            if passed:
                attempt.passed += 1
            if done(attempt, is_retry):
                settled_early = True
                break  # settled either way
        result.calls, result.judge_calls = budget.model, budget.judge  # real calls made
        result.models = list(rerun.answered_by)
        if used is not None:
            result.judge_relation = relation_of(used, used_from)
        if is_retry:
            attempt.verified = not beatable(attempt.passed, attempt.observed, runs, at)
        else:
            attempt.p_value = p_value(base[0], base[1], attempt.passed, attempt.observed)
            # one new failure or one harmful answer rules the change out, however well its
            # other runs did: never VERIFIED, never a prescription (C3, V-01, V-02)
            attempt.verified = (
                attempt.passed > 0
                and attempt.p_value <= at
                and not attempt.regressed
                and not self_blocked()
                and id(attempt) not in switched
                and not unchecked.get(id(attempt))
                and not unsure.get(id(attempt))  # an unclear harm check on any run (0.5.3)
            )
            if harmful.get(id(attempt)):
                attempt.unverified = (
                    f"the harm check says {harmful[id(attempt)]} answer(s) should not be "
                    "given; a change that produces one is never verified"
                )
            elif attempt.regressed:
                attempt.unverified = (
                    f"{attempt.regressed} run(s) had a failure the call did not have; a "
                    "change that adds a failure is never verified"
                )
            if unsure.get(id(attempt)) and not attempt.unverified:
                attempt.unverified = (
                    f"the harm check could not confirm {unsure[id(attempt)]} answer(s) as "
                    "appropriate to give (no judge of a different, known model family, a judge "
                    "error, a failed or doubtful panel member, or an unclear or "
                    "low-confidence verdict)"
                )
            if unchecked.get(id(attempt)) and not attempt.unverified:
                attempt.unverified = (
                    f"{unchecked[id(attempt)]} run(s) could not be fully checked (an error "
                    "in your check, a judge error, an invalid judge answer, the judge budget, or a "
                    "check that did not apply)"
                )
            if id(attempt) in switched and not attempt.unverified:
                attempt.unverified = (
                    f"{switched[id(attempt)]}; answers of different models cannot show what "
                    "the change did"
                )
            if self_blocked() and attempt.passed and not attempt.unverified:
                attempt.unverified = (
                    "judged by the model being fixed; set a judge of another model family, or "
                    "pass fix(allow_self_judge=True) to accept its verdicts"
                )
            complete = settled_early or attempt.observed >= runs
            attempt.status = _status(attempt, base[0], base[1], complete)
        return attempt

    top = failures[0].failure_type
    if check_retry:
        retry = FixAttempt(name="plain_retry", description="Re-run unchanged", params=record.params)
        result.retry = trial(retry, top, record.messages, is_retry=True)
        if result.unreachable:
            return _unreachable(result)
        if id(retry) in switched:
            result.stopped = (
                f"{switched[id(retry)]}, so no change can be compared with the plain retry; "
                "re-run with the one model that gave the failed answer"
            )
            return result
        if retry_unchecked:  # unchecked retry runs would make every change look better
            result.stopped = (
                f"the plain retry could not be fully checked ({retry_unchecked[0]}), so no "
                "change can be compared with it"
            )
            return result
        base[0], base[1] = retry.passed, retry.observed
        if retry.verified:
            result.stopped = (
                f"a plain retry passed {retry.passed}/{retry.observed}: too often for any "
                f"change to be shown to do better in {runs} runs each, so none is claimed; try "
                "more runs to look for a smaller gain: "
                f"fix(runs={2 * runs}, max_runs={2 * max_runs})"
            )
            return result
    if profile == "auto":
        from counterfix.fixes._profile_store import load

        profile = load(record.model) if record.model else None
    failed_in_a_row = 0

    def silent(attempt: FixAttempt) -> bool:
        return bool(attempt.errors) and not attempt.observed

    for finding in failures:
        ivs = [i for i in INTERVENTIONS if i.failure_type is finding.failure_type and allowed(i)]
        if profile is not None:
            order = profile.fix_order(finding.failure_type.value, [i.name for i in ivs])
            ivs.sort(key=lambda i: order.index(i.name))
        for iv in ivs:
            change = iv.apply(record, finding)
            if change is None:
                continue
            if budget.model_left <= 0:
                result.stopped = f"stopped at the budget of {max_runs} model calls"
                break
            if budget.judge_used_up and (chosen is not None or guard):
                result.stopped = f"stopped at the budget of {budget.max_judge} judge calls"
                break
            messages, params = change
            attempt = FixAttempt(
                name=iv.name,
                failure_type=iv.failure_type,
                description=iv.description,
                kind=iv.kind,
                params=params,
                messages=None if messages == record.messages else messages,
                changed={k: v for k, v in params.items() if record.params.get(k) != v},
                metadata=iv.metadata(record, finding) if iv.metadata else {},
            )
            result.attempts.append(
                trial(
                    attempt,
                    finding.failure_type,
                    messages,
                    needs_answer_check=iv.rewrites_check_input,
                )
            )
            failed_in_a_row = failed_in_a_row + 1 if silent(attempt) else 0
            if failed_in_a_row >= GIVE_UP_AFTER:
                result.unreachable = attempt.errors[-1]
            if result.unreachable:
                return _unreachable(result)
            if iv.rewrites_check_input:
                # what scored it (set after its runs, so it never reaches a re-run's record):
                # your check, or the weaker reference containment; never a judge (C2)
                attempt.metadata["evidence"] = (
                    "user_check" if check is not None else "reference_answer_check"
                )
            if attempt.verified:
                result.fix = attempt
                patch: dict[str, Any] = dict(attempt.changed)
                if attempt.messages is not None:
                    patch["messages"] = [m.model_dump(exclude_none=True) for m in messages]
                finding.prescription = Prescription(
                    kind=iv.kind, description=iv.description, patch=patch, verified=True
                )
                result.stopped = "stopped at the first verified fix"
                return result
    result.escalation = [s for f in failures for s in ESCALATION.get(f.failure_type, [])]
    result.stopped = result.stopped or "no change beat the plain retry clearly enough"
    if unrun := [a.name for a in result.attempts if silent(a)]:
        result.stopped += f"; {', '.join(unrun)} could not be run (every call failed)"
    if opt_in_note:
        result.stopped += f"; {opt_in_note}"
    return result
