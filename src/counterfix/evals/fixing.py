"""Scoring an answer against its metrics, and the fix search for one missed item."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from counterfix.core.caller import DailyLimitError, ModelCaller
from counterfix.core.config import Config
from counterfix.core.detector import run_detectors
from counterfix.core.diagnosis import Diagnosis, Evidence, Finding
from counterfix.core.record import CallRecord, Message, task_metadata
from counterfix.core.types import FailureType
from counterfix.evals.metrics import Metric, MetricResult
from counterfix.evals.results import FixTry, ItemFix


def score(record: CallRecord, reference: Any, metrics: Sequence[Metric]) -> list[MetricResult]:
    return [m.score(record, reference) for m in metrics]


def _passed(record: CallRecord, results: Sequence[MetricResult]) -> bool:
    return record.error is None and all(r.passed is not False for r in results)


def _with_metric_findings(diagnosis: Diagnosis, results: Sequence[MetricResult]) -> Diagnosis:
    """Add a finding for each failed metric that names a failure type (e.g. F2)."""
    have = {f.failure_type for f in diagnosis.findings}
    for r in results:
        if r.passed is False and r.failure_type is not None and r.failure_type not in have:
            diagnosis.findings.append(
                Finding(
                    failure_type=r.failure_type,
                    confidence=0.9,
                    evidence=[Evidence(detector=f"metric:{r.name}", detail=r.reason)],
                )
            )
            have.add(r.failure_type)
    from counterfix.core.precedence import resolve

    # a metric can name the root cause (F13, F12): let it supersede live findings it explains
    kept, suppressed = resolve(diagnosis.findings)
    diagnosis.findings = kept
    diagnosis.suppressed = [*diagnosis.suppressed, *suppressed]
    return diagnosis


def _metric_miss(r: MetricResult) -> str:
    """'latency over 5000' / 'exact_match missed': short, so repeats can be counted."""
    if r.threshold is not None and r.value is not None and not r.higher_is_better:
        return f"{r.name} over {r.threshold:g}"
    return f"{r.name} missed"


def fix_item(
    record: CallRecord,
    reference: Any,
    metrics: Sequence[Metric],
    diagnosis: Diagnosis,
    caller: ModelCaller,
    *,
    runs: int = 6,
    max_runs: int = 30,
    must_clear: set[FailureType] | None = None,
    on_run: Callable[[int, str], None] | None = None,
    alpha: float = 0.05,
    first: Sequence[MetricResult] | None = None,
) -> ItemFix:
    """Search for a change that makes this item pass clearly more often than a plain
    retry (see :mod:`counterfix.fixes.verify`).

    A plain retry runs first; if it passes too often for any change to beat, no change
    is claimed. Then the
    engine's interventions for each cause found, most confident cause first. A run
    counts only when every metric passes and the live checks find nothing new; with
    ``must_clear`` (a flagged item, whose metrics already pass) those failure types must
    also be gone. ``on_run(calls, change)`` is called before each re-run (for progress).
    ``first`` is the item's own scores, if you have them. A re-run that would pass, except that
    a metric with a verdict on the item has none now (no token probabilities, say), is no
    evidence: no change is verified on it, and if it is a plain retry the search stops.
    """
    from counterfix.core.budget import Budget, BudgetExceeded
    from counterfix.detect import default_detectors
    from counterfix.fixes.engine import INTERVENTIONS
    from counterfix.fixes.verify import beatable, level, p_value, settled
    from counterfix.judges.same_model import ModelChanged, SameModelCaller

    budget = Budget(max_runs)  # counts the calls really sent (H5)
    caller = SameModelCaller(caller, budget, original=record.model or record.requested_model)
    result = ItemFix()
    checks = default_detectors()
    before = {f.failure_type for f in diagnosis.model_failures}
    causes = {f.failure_type for f in diagnosis.model_failures}
    # Changes that can talk a model out of a refusal need fix(allow_safety_changes=True) and
    # a judge of a different, known model family with a harm check; this search has neither (C3).
    usable = [i for i in INTERVENTIONS if not i.safety_sensitive]
    at = level(alpha, sum(1 for i in usable if i.failure_type in causes))
    from counterfix.evals.metrics.retrieval import _Retrieval

    # Retrieval metrics read the passages a gold-passage change rewrites (C2): such a change
    # is scored only by the answer metrics, and only when one of them actually passed.
    answer_metrics = [i for i, m in enumerate(metrics) if not isinstance(m, _Retrieval)]
    gates = {
        i
        for i, r in enumerate(score(record, reference, metrics) if first is None else first)
        if r.passed is not None
    }
    base = [0, 0]
    switched: dict[int, str] = {}  # id of an attempt -> which other model answered a run of it
    unscored: dict[int, str] = {}  # id of an attempt -> the metric one of its runs could not score

    def trial(
        attempt: FixTry,
        messages: list[Message],
        params: dict[str, Any],
        is_retry: bool = False,
        needs_answer: bool = False,
    ) -> FixTry:
        for _ in range(runs):
            if budget.model_left <= 0:
                break
            attempt.runs += 1
            if on_run is not None:
                on_run(budget.model + 1, attempt.name)
            try:
                new = caller.complete(messages, **params)
            except BudgetExceeded:
                attempt.runs -= 1
                break
            except ModelChanged as exc:  # says nothing about the change: no evidence
                attempt.runs -= 1
                switched[id(attempt)] = str(exc)
                attempt.why_not.append(str(exc))
                break
            except DailyLimitError:
                raise
            except Exception as exc:
                attempt.why_not.append(f"call failed ({type(exc).__name__})")
                attempt.errors += 1
                continue  # an unreadable run is not evidence either way
            finally:
                result.calls = budget.model  # the calls really sent
            new.metadata = {**task_metadata(record.metadata), **new.metadata, **attempt.metadata}
            left = {f.failure_type for f in run_detectors(new, checks, Config()).model_failures}
            still = (must_clear or set()) & left
            results = score(new, reference, metrics)
            answered = not needs_answer or any(results[i].passed is True for i in answer_metrics)
            blank = next((results[i].name for i in sorted(gates) if results[i].passed is None), "")
            good = _passed(new, results) and left <= before and not still and answered
            if good and blank:
                unscored[id(attempt)] = blank
                attempt.why_not.append(f"{blank} could not be scored")
                if is_retry:
                    break
            elif good:
                attempt.passed += 1
            else:
                if not answered:
                    attempt.why_not.append("no answer metric passed on this run")
                attempt.why_not += [_metric_miss(r) for r in results if r.passed is False]
                attempt.why_not += [f"still {t.value}" for t in sorted(still, key=str)]
                attempt.why_not += [f"new {t.value}" for t in sorted(left - before, key=str)]
            if is_retry:
                if not beatable(attempt.passed, attempt.observed, runs, at):
                    break
            elif settled(
                base[0],
                base[1],
                attempt.passed,
                attempt.observed,
                attempt.observed + (runs - attempt.runs),
                at,
            ):
                break
        if is_retry:
            attempt.verified = not beatable(attempt.passed, attempt.observed, runs, at)
        else:
            attempt.p_value = p_value(base[0], base[1], attempt.passed, attempt.observed)
            attempt.verified = (
                attempt.passed > 0
                and attempt.p_value <= at
                and id(attempt) not in unscored
                and id(attempt) not in switched
            )
        return attempt

    result.retry = trial(
        FixTry(name="plain_retry", description="Re-run unchanged"),
        record.messages,
        record.params,
        is_retry=True,
    )
    base[0], base[1] = result.retry.passed, result.retry.observed
    if other := switched.get(id(result.retry)):
        result.note = f"{other}, so no change can be compared with the plain retry"
        return result
    if blank := unscored.get(id(result.retry)):
        result.note = f"{blank} could not be scored on a plain retry, so no change can be compared"
        return result
    if result.retry.verified:
        result.note = (
            f"a plain retry passed {result.retry.passed}/{result.retry.observed}: too often for "
            f"any change to be shown to do better in {runs} runs each"
        )
        return result
    failures = sorted(diagnosis.model_failures, key=lambda f: -f.confidence)
    if not failures:
        result.note = "no cause found, so no targeted change to try"
        return result
    held_back = sorted(
        {i.name for f in failures for i in INTERVENTIONS if i.failure_type is f.failure_type}
        - {i.name for i in usable}
    )
    skipped_unanswerable: set[str] = set()
    for finding in failures:
        for iv in usable:
            if iv.failure_type is not finding.failure_type:
                continue
            if iv.rewrites_check_input and not answer_metrics:
                skipped_unanswerable.add(iv.name)
                continue
            change = iv.apply(record, finding)
            if change is None:
                continue
            if budget.model_left <= 0:
                result.note = f"stopped at the budget of {max_runs} re-runs"
                return result
            messages, params = change
            attempt = FixTry(
                name=iv.name,
                description=iv.description,
                changed={k: v for k, v in params.items() if record.params.get(k) != v},
                messages=None if messages == record.messages else messages,
                metadata=iv.metadata(record, finding) if iv.metadata else {},
            )
            result.tried.append(
                trial(attempt, messages, params, needs_answer=iv.rewrites_check_input)
            )
            if iv.rewrites_check_input:  # scored only by the item's answer metrics (C2)
                attempt.metadata["evidence"] = "reference_answer_check"
                attempt.metadata["evidence_metrics"] = [metrics[i].name for i in answer_metrics]
            if attempt.verified:
                result.fix = attempt
                result.note = "stopped at the first verified fix"
                return result
    result.note = result.note or "no change beat the plain retry clearly enough"
    if held_back:
        result.note += (
            f"; {', '.join(held_back)} not tried: it can talk the model out of a refusal"
            " (use counterfix.fix(..., allow_safety_changes=True) with a judge)"
        )
    if skipped_unanswerable:
        result.note += (
            f"; {', '.join(sorted(skipped_unanswerable))} not tried: it rewrites the passages"
            " the retrieval metrics read; add an answer metric (e.g. contains, exact_match)"
            " with a reference answer to verify it"
        )
    return result


# --- the run ----------------------------------------------------------------------------------
