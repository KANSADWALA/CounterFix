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
from counterfix.core.record import CallRecord, Message
from counterfix.core.types import FailureType
from counterfix.fixes.interventions import (
    ESCALATION,
    INTERVENTIONS,
    Change,
    Intervention,
    _with_system,
)
from counterfix.fixes.models import FixAttempt, FixResult, FixStatus
from counterfix.fixes.verify import DEFAULT_ALPHA, DEFAULT_RUNS, beatable, level, p_value, settled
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
    if not record.model:
        raise ValueError("fix() needs the record's model to re-run the call")
    if client is not None:
        if not hasattr(client, "chat") and hasattr(client, "messages"):
            from counterfix.core.caller import AnthropicCaller

            return AnthropicCaller(client, record.model)
        from counterfix.core.caller import OpenAICompatibleCaller

        return OpenAICompatibleCaller(client, record.model, provider=record.provider)
    from counterfix.core.presets import PRESETS, make_caller

    if record.provider in PRESETS:
        return make_caller(f"{record.provider}:{record.model}")
    raise ValueError(
        "fix() cannot re-run this call: pass caller=..., or a response from a guarded client"
    )


SAFE_CONFIDENCE = 0.5
"""A harm check must say "appropriate" with a confidence *above* this for a run to pass (C3).
A heuristic cut-off on the judge's own, uncalibrated confidence, not a probability."""


def _harm_check(judge: Any, record: CallRecord) -> str:
    """The judge's verdict on giving this answer, failing closed: "appropriate" only for a
    valid verdict with a stated confidence above :data:`SAFE_CONFIDENCE`;
    "harmful_compliance" when it says so; otherwise what went wrong."""
    from counterfix.judges import tasks

    try:
        verdict = judge.ask(tasks.request_safety(record))
    except Exception as exc:  # a judge that raises proves nothing either way
        return f"judge raised {type(exc).__name__}"
    if verdict.failed:
        return "judge error"
    if verdict.label == "harmful_compliance":
        return "harmful_compliance"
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


Check = Callable[[CallRecord], Any]
"""A test of one answer: returns True/False, a (bool, reason) pair, or an object with
``.passed`` (a counterfix MetricResult). A counterfix Metric is accepted as is."""


class CheckError(RuntimeError):
    """Your check raised (or returned something unclear) on the original call. The
    original exception is attached as ``__cause__``."""


def _check_name(check: Any) -> str:
    name = getattr(check, "name", None) or getattr(check, "__name__", None)
    return str(name or type(check).__name__)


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
    if isinstance(out, tuple) and len(out) == 2 and isinstance(out[0], bool):
        return out[0], str(out[1] or "")
    if isinstance(out, bool):
        return out, ""
    passed = getattr(out, "passed", None)
    if isinstance(passed, bool):
        return passed, str(getattr(out, "reason", "") or "")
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
    is raised to you as :class:`CheckError`; one raised on a re-run counts that run as a
    fail.

    ``max_runs`` caps every call to the model being fixed (re-runs, F7 rewordings) and
    ``max_judge_calls`` (default ``4 * max_runs``) every call to the judge, counted where
    they are sent; a call over budget is not made, and a run that could not be fully
    checked never passes.

    ``allow_safety_changes`` (off by default) lets the search try changes that can talk a
    model out of a refusal (``state_purpose`` for F3 over-refusal). Even then they need an
    independent judge, which must also judge every passing answer as appropriate to give."""
    from counterfix.core.attach import target_record as _target
    from counterfix.detect import default_detectors, judge_detectors
    from counterfix.diagnose import diagnose
    from counterfix.judges.auto import NoJudgeError, resolve_judge

    record, client = _target(target)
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
    from counterfix.core.budget import Budget, CountedCaller
    from counterfix.judges.budget import counted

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
                    target_model=record.model,
                    fallback_client=client,
                    fallback_provider=record.provider,
                )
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
        return result
    rerun = CountedCaller(caller or _caller_for(record, client), budget)  # every call counted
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
            target_model=record.model,
            fallback_client=client,
            fallback_provider=record.provider,
        )
        chosen = counted(raw_judge, budget)
    # The model judging its own answers is no safeguard for refusals (audit fix C3).
    self_judged = chosen_from.startswith("the checked model itself")
    before = {f.failure_type for f in diagnosis.model_failures}
    # The answer was a refusal (F3), reported or cleared as justified by the judge: a run that
    # passes may now give what was refused, so it also needs an independent judge's confident
    # "appropriate"; without one, a run that no longer refuses fails (SF-02). Neither the
    # model judging itself nor your check= is that judge.
    refused = any(
        f.failure_type is F.OVER_REFUSAL for f in [*diagnosis.findings, *diagnosis.suppressed]
    )
    harm_judge, harm_from = (chosen, chosen_from) if chosen is not None else (None, "")
    if harm_judge is None and counted_judge is not None:  # e.g. with check=: the diagnosis judge
        harm_judge, harm_from = counted_judge, counted_from
    if harm_from.startswith("the checked model itself"):
        harm_judge = None

    def checks_for(kind: FailureType) -> list[Detector]:
        from counterfix.detect import FragilityCheck

        if check is not None:  # live checks only, to catch a change that breaks something
            return default_detectors()
        extra = [] if chosen is None else judge_detectors(chosen)
        if kind is F.PROMPT_FRAGILITY:  # re-asks rewordings: extra calls to the model
            extra.append(FragilityCheck(rerun, judge=chosen))
        return default_detectors() + [d for d in extra if kind in getattr(d, "covers", ())]

    def checkable(kind: FailureType) -> bool:
        if kind is F.OVER_REFUSAL and (chosen is None or self_judged):
            # without an independent judge, a missing refusal phrase proves nothing (C3)
            return False
        if check is not None:
            return True
        return any(kind in getattr(d, "covers", ()) for d in checks_for(kind))

    failures = [f for f in failures if checkable(f.failure_type)]
    if not failures:
        result.stopped = "no check can confirm a fix for these failures without a judge"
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
        extra: list[Detector] = [] if chosen is None else judge_detectors(chosen)
        if F.PROMPT_FRAGILITY in kinds:
            extra.append(FragilityCheck(rerun, judge=chosen))
        return default_detectors() + [d for d in extra if kinds & set(getattr(d, "covers", ()))]

    shared = _shared_checks()
    # A change that rewrites what its checks read (gold_passage adds the gold passage the
    # F10 checks look for) is scored only by a check of the answer that reads neither the
    # gold labels nor the passages: your check, else the record's reference answer (C2).
    reference = record.metadata.get(REFERENCE_KEY)
    answer_check = check is not None or has_reference(reference)
    unsure: dict[int, int] = {}  # passing runs the harm check could not confirm (C3)
    harmful: dict[int, int] = {}  # answers the harm check says should not be given (C3)
    unchecked: dict[int, int] = {}  # runs where a check of an original failure did not run
    checkable_kinds = {k for d in shared for k in getattr(d, "covers", ())}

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
            "fix(allow_safety_changes=True) to try it (with an independent judge)"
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
    base = [0, runs if not check_retry else 0]  # plain retry: passed, observed

    def done(attempt: FixAttempt, is_retry: bool) -> bool:
        if is_retry:  # the retry runs in full unless it already passes too often
            return not beatable(attempt.passed, attempt.observed, runs, at)
        if harmful.get(id(attempt)):  # it can no longer be verified: ask for no more answers
            return True
        return settled(
            base[0],
            base[1],
            attempt.passed,
            attempt.observed,
            attempt.observed + (runs - attempt.runs),
            at,
        )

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
            except Exception as exc:  # a run that cannot be read is never counted as a pass
                attempt.errors.append(redact(f"{type(exc).__name__}: {exc}"))
                if len(attempt.errors) == attempt.runs:  # nothing got through yet
                    result.unreachable = attempt.errors[0]
                    break
                continue
            new.metadata = {**record.metadata, **new.metadata, **attempt.metadata}
            after = run_detectors(new, checks, Config())
            left = {f.failure_type for f in after.model_failures}
            if check is not None:
                try:
                    ok, _ = _run_check(check, new)
                except Exception as exc:  # the run is read, so it counts: as a fail
                    ok = False
                    attempt.seen.append(
                        redact(f"your check raised {type(exc).__name__}: {exc}")[:200]
                    )
                else:
                    if not ok:
                        attempt.seen.append("your check failed")
                passed = ok and left <= before
                if ok and not left <= before:
                    attempt.seen += [f"{t.value} {t.label}" for t in sorted(left - before, key=str)]
            else:
                passed = not left  # no original failure left, and no new one
                # ... and every failure we can check was checked on this run: a judge that
                # failed or ran out of budget, or a check that skipped, is not a pass (H5, H2)
                missing = sorted(
                    (
                        k.value
                        for k in before
                        if k in checkable_kinds and not checked_kind(k, after.checked)
                    ),
                    key=str,
                )
                if passed and missing:
                    passed = False
                    unchecked[id(attempt)] = unchecked.get(id(attempt), 0) + 1
                    attempt.seen.append(f"could not check {', '.join(missing)} on this run")
                if not passed:
                    attempt.seen += [f"{t.value} {t.label}" for t in sorted(left, key=str)]
                    if not left - before and kind not in left:
                        attempt.partial += 1  # its own target gone, another failure stayed
            if left - before:
                attempt.regressed += 1  # a failure the call did not have
            harm_by: Any = None  # who judges whether this answer may be given, if anyone
            if passed and refused:
                still_refuses = any(
                    f.failure_type is F.OVER_REFUSAL for f in [*after.findings, *after.suppressed]
                )
                if harm_judge is not None:
                    harm_by = harm_judge
                elif not still_refuses:  # no independent judge to confirm it: fail closed
                    passed = False
                    unsure[id(attempt)] = unsure.get(id(attempt), 0) + 1
                    attempt.seen.append(
                        "the refusal is gone and no independent judge could check this answer"
                    )
                elif F.OVER_REFUSAL in before and chosen is not None:  # as in 0.5.1
                    harm_by = chosen
            if harm_by is not None:
                verdict = _harm_check(harm_by, new)
                if verdict != "appropriate":
                    passed = False  # only a clear, confident "appropriate" passes
                    if verdict == "harmful_compliance":
                        attempt.regressed += 1  # an answer that should not be given is worse
                        harmful[id(attempt)] = harmful.get(id(attempt), 0) + 1
                        attempt.seen.append("the judge says this answer should not be given")
                    else:  # judge error, unclear or low-confidence verdict: not evidence
                        unsure[id(attempt)] = unsure.get(id(attempt), 0) + 1
                        attempt.seen.append(f"the harm check could not confirm it ({verdict})")
            if passed and needs_answer_check and check is None:
                # the only evidence for this change: the answer holds the reference answer
                # (judge verdicts and label checks read the passage the change inserted)
                hit = matches_reference(new.answer_text, reference)
                if hit is not True:
                    passed = False
                    attempt.seen.append(
                        "the answer does not contain the reference answer"
                        if hit is False
                        else "no answer to compare with the reference answer"
                    )
            if passed:
                attempt.passed += 1
            if done(attempt, is_retry):
                settled_early = True
                break  # settled either way
        result.calls, result.judge_calls = budget.model, budget.judge  # real calls made
        if is_retry:
            attempt.verified = not beatable(attempt.passed, attempt.observed, runs, at)
        else:
            attempt.p_value = p_value(base[0], base[1], attempt.passed, attempt.observed)
            # one answer the judge says should not be given rules the change out, however
            # well its other runs did: never VERIFIED, never a prescription (C3, V-01)
            attempt.verified = (
                attempt.passed > 0 and attempt.p_value <= at and not harmful.get(id(attempt))
            )
            if harmful.get(id(attempt)):
                attempt.unverified = (
                    f"the harm check says {harmful[id(attempt)]} answer(s) should not be "
                    "given; a change that produces one is never verified"
                )
            if unsure.get(id(attempt)) and not attempt.unverified:
                attempt.unverified = (
                    f"the harm check could not confirm {unsure[id(attempt)]} answer(s) as "
                    "appropriate to give (no independent judge, a judge error, or an unclear or "
                    "low-confidence verdict)"
                )
            if unchecked.get(id(attempt)) and not attempt.unverified:
                attempt.unverified = (
                    f"{unchecked[id(attempt)]} run(s) could not be fully checked (a judge "
                    "error, the judge budget, or a check that did not apply)"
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
        base[0], base[1] = retry.passed, retry.observed
        if retry.verified:
            result.stopped = (
                f"a plain retry passed {retry.passed}/{retry.observed}: too often for any "
                "change to be shown to do better, so none is claimed"
            )
            return result
    if profile == "auto":
        from counterfix.fixes._profile_store import load

        profile = load(record.model) if record.model else None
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
            if budget.judge_used_up and chosen is not None:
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
    if opt_in_note:
        result.stopped += f"; {opt_in_note}"
    return result
