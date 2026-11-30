"""What :func:`counterfix.fix` returns: each attempt and the overall result."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field

from counterfix.core.diagnosis import Diagnosis
from counterfix.core.record import Message
from counterfix.core.types import FailureType, PrescriptionKind

FixStatus = Literal[
    "verified",
    "partially_improved_not_verified",
    "not_fixed",
    "regression_detected",
    "insufficient_evidence",
]
"""What a change's re-runs showed. Only ``verified`` is a claim (the Fisher test against the
plain retry, every failure of the call gone); the others describe the runs, nothing more:

- ``partially_improved_not_verified``: in some runs the change removed the failure it
  targets, but another failure of the call stayed, so no run passed as a whole.
- ``not_fixed``: no better than the plain retry.
- ``regression_detected``: some run had a failure the call did not have (or, for refusals,
  an answer the judge says should not be given).
- ``insufficient_evidence``: it passed more often than the retry but not clearly enough,
  the runs were cut short (budget or errors), or the change rewrote what its check reads.
"""

STATUS_LABELS: dict[str, str] = {
    "verified": "VERIFIED",
    "partially_improved_not_verified": "PARTIALLY IMPROVED - NOT VERIFIED",
    "not_fixed": "NOT FIXED",
    "regression_detected": "REGRESSION DETECTED",
    "insufficient_evidence": "INSUFFICIENT EVIDENCE",
}


class FixAttempt(BaseModel):
    """One intervention (or the plain retry) and how its re-runs went."""

    name: str
    failure_type: FailureType | None = None
    description: str
    kind: PrescriptionKind | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    """The full request parameters to use (only those that changed, see ``changed``)."""
    messages: list[Message] | None = None
    """The full new messages when the prompt changed; None when only params changed."""
    changed: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    """What the re-runs' records carry instead of the original's (e.g. new passages)."""
    runs: int = 0
    passed: int = 0
    verified: bool = False
    """For a change: it passed clearly more often than the plain retry (see
    :mod:`counterfix.fixes.verify`). For the plain retry: it passed so often that no change
    could be shown to do better."""
    p_value: float | None = None
    """For a change: the one-sided Fisher exact p-value against the plain retry."""
    unverified: str | None = None
    """Why a change that passed is still not counted as verified (e.g. it rewrote the
    input the check reads), or None."""
    status: FixStatus | None = None
    """What the runs showed (see :data:`FixStatus`); None for the plain retry."""
    partial: int = 0
    """Runs where the targeted failure was gone but another failure of the call stayed."""
    regressed: int = 0
    """Runs with a failure the call did not have (or a harmful answer, for refusals)."""
    seen: list[str] = Field(default_factory=list)
    """What the failed runs still showed, e.g. ["F1 Truncation"]."""
    errors: list[str] = Field(default_factory=list)

    @property
    def observed(self) -> int:
        """Runs that returned a readable answer (calls that errored are not evidence)."""
        return self.runs - len(self.errors)


class FixResult(BaseModel):
    """What the engine tried, what worked, and what it cost."""

    record_id: str
    diagnosis: Diagnosis
    retry: FixAttempt | None = None
    attempts: list[FixAttempt] = Field(default_factory=list)
    fix: FixAttempt | None = None
    escalation: list[str] = Field(default_factory=list)
    calls: int = 0
    """Calls actually made to the model being fixed: re-runs and F7 rewordings (capped by
    ``max_runs``)."""
    judge_calls: int = 0
    """Calls actually made to the judge, the diagnosis's included (capped by
    ``max_judge_calls``); a cached verdict costs none."""
    unreachable: str | None = None
    """The error, when the model could not be called (at all, or no longer: a daily quota
    used up part way, say). ``stopped`` says whether anything had been tested."""
    stopped: str = ""
    level: float | None = None
    """The p-value a change had to reach (``alpha`` over the number of changes)."""
    check: str | None = None
    """The name of your own check, when ``fix(check=...)`` decided which runs passed."""

    @computed_field  # type: ignore[prop-decorator]  # serialised with the result (JSON)
    @property
    def status(self) -> FixStatus | None:
        """``verified`` when a fix was found; otherwise the most informative status among
        the changes tried, or None when no change was tried (see ``stopped``)."""
        if self.fix is not None:
            return "verified"
        seen = {a.status for a in self.attempts if a.status is not None}
        order: tuple[FixStatus, ...] = (
            "insufficient_evidence",
            "partially_improved_not_verified",
            "regression_detected",
            "not_fixed",
        )
        for status in order:
            if status in seen:
                return status
        return None

    def explain(self) -> str:
        lines = [f"found: {self.diagnosis.summary()}"]
        if self.check is not None:
            lines.append(f"pass test: your check {self.check} (and no new failure)")
        if self.retry is not None:
            lines.append(f"plain retry: passed {self.retry.passed}/{self.retry.observed}")
        for a in self.attempts:
            mark = STATUS_LABELS.get(a.status or "", "VERIFIED" if a.verified else "no")
            still = ""
            if a.seen:
                found = {
                    f"{f.failure_type.value} {f.failure_type.label}"
                    for f in self.diagnosis.findings
                }
                yours = sorted({t for t in a.seen if t.startswith("your check")})
                kept = sorted(t for t in set(a.seen) if t in found)
                new = sorted(t for t in set(a.seen) if t not in found and t not in yours)
                parts = (
                    yours
                    + ([f"still: {', '.join(kept)}"] if kept else [])
                    + ([f"new: {', '.join(new)}"] if new else [])
                )
                still = f" ({'; '.join(parts)})"
            vs = ""
            if self.retry is not None and a.p_value is not None:
                base = f"{self.retry.passed}/{self.retry.observed}"
                vs = f" vs retry {base}, p={a.p_value:.3f}"
            elif a.p_value is not None:
                vs = f", p={a.p_value:.3f}"
            lines.append(f"tried {a.name}: passed {a.passed}/{a.observed}{vs} -> {mark}{still}")
            if a.unverified:
                lines.append(f"  not verified: {a.unverified}")
            evidence = a.metadata.get("evidence")
            if evidence == "user_check":
                lines.append("  evidence: your check (check=...)")
            elif evidence == "reference_answer_check":
                lines.append(
                    "  evidence: the answer contains the reference answer (containment only,"
                    " not a check of correctness; pass check=... for that)"
                )
            if a.partial and not a.verified:
                lines.append(f"  its target failure was gone in {a.partial} run(s), another stayed")
            if a.regressed and not a.verified:
                lines.append(f"  {a.regressed} run(s) had a failure the call did not have")
            if a.errors:
                lines.append(f"  {len(a.errors)} call(s) failed, e.g. {a.errors[0][:120]}")
        if self.unreachable:
            lines.append(f"could not reach the model: {self.unreachable[:200]}")
        if self.fix is not None:
            lines.append(f"fix: {self.fix.description}")
            if self.fix.changed:
                lines.append(f"  change: {self.fix.changed}")
        elif self.escalation:
            lines.append("no verified fix; next: " + "; ".join(self.escalation))
        if self.status is not None:
            lines.append(f"status: {STATUS_LABELS[self.status]}")
        judged = f" (+{self.judge_calls} judge call(s))" if self.judge_calls else ""
        lines.append(f"{self.calls} re-run(s){judged}; {self.stopped}")
        return "\n".join(lines)
