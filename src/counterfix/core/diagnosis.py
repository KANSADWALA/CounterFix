"""What counterfix returns: findings, their evidence, and prescriptions."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr

from counterfix.core.record import CallRecord
from counterfix.core.types import FailureType, PrescriptionKind


class Evidence(BaseModel):
    """Why a detector believes a failure happened."""

    detector: str
    detail: str
    data: dict[str, Any] = Field(default_factory=dict)


class Prescription(BaseModel):
    """A suggested change. ``verified`` is True only after a counterfactual re-run passed."""

    kind: PrescriptionKind
    description: str
    patch: dict[str, Any] = Field(default_factory=dict)
    verified: bool = False


class Finding(BaseModel):
    """One suspected failure in a call."""

    failure_type: FailureType
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[Evidence] = Field(default_factory=list)
    prescription: Prescription | None = None
    inferred: bool = False  # True when the signal was indirect (e.g. no stop reason)


class RetryAttempt(BaseModel):
    """One automatic retry made by live mode (only when ``Config.mode == "retry"``)."""

    failure_type: FailureType
    changes: dict[str, Any]
    source: str  # "rule:<description>" or "prescription"
    outcome: Literal["fixed", "improved", "no_better", "error"]
    error: str | None = None
    findings_after: list[FailureType] = Field(default_factory=list)


class Diagnosis(BaseModel):
    """The result of checking one call.

    ``checked`` lists the detectors that ran, ``skipped`` those that could not run
    (with the reason), and ``errors`` any internal errors. Internal errors never
    reach the user's application; they are recorded here instead.
    """

    record_id: str
    findings: list[Finding] = Field(default_factory=list)
    checked: list[str] = Field(default_factory=list)
    skipped: dict[str, str] = Field(default_factory=dict)
    unavailable: dict[str, str] = Field(default_factory=dict)
    """Checks that applied but could not be completed (judge error, invalid judge answer,
    judge budget used up), with the reason. They are also listed in ``skipped``."""
    errors: dict[str, str] = Field(default_factory=dict)
    retries: list[RetryAttempt] = Field(default_factory=list)
    """Automatic retries made in retry mode. If one helped, this diagnosis belongs to the
    retried response and ``retried_from`` holds the first call's findings."""
    retried_from: list[Finding] = Field(default_factory=list)
    judge: str | None = None
    """The judge behind judge-based findings (set by ``counterfix.diagnose``)."""
    suppressed: list[Finding] = Field(default_factory=list)
    """Findings that describe the same problem as a root-cause finding (e.g. F4 next to
    F8) and so are not reported in ``findings``. Kept here for transparency."""

    _record: CallRecord | None = PrivateAttr(default=None)
    _client: Any = PrivateAttr(default=None)

    @property
    def record(self) -> CallRecord | None:
        """The call this diagnosis is about, when it was made in this process."""
        return self._record

    @property
    def model_failures(self) -> list[Finding]:
        """Findings the model is responsible for (not infrastructure, filter or empty output)."""
        return [f for f in self.findings if f.failure_type.is_model_failure]

    @property
    def ok(self) -> bool:
        """True when no failure was found. Checks that could not run are not failures: see
        ``unavailable`` and ``check_failed`` before reading this as "the answer is fine"."""
        return not self.findings

    @property
    def check_failed(self) -> str | None:
        """Why this call was not fully checked, when a judge failed or a check broke (the
        first reason); None when every check that applies could be run."""
        for why in self.errors.values():
            return why
        return next((w for w in self.unavailable.values() if w.startswith("judge failed")), None)

    def _not_completed(self) -> str:
        """ "3 checks could not be completed (judge failed: ...)", or "" when all were."""
        if not self.unavailable:
            return ""
        n, why = len(self.unavailable), next(iter(self.unavailable.values()))
        return f"{n} check{'s' * (n != 1)} could not be completed ({why[:200]})"

    @property
    def top(self) -> Finding | None:
        """The most confident finding, or None."""
        if not self.findings:
            return None
        return max(self.findings, key=lambda f: f.confidence)

    def summary(self) -> str:
        """A one-line human summary."""
        if self.ok:
            note = f" ({len(self.errors)} internal errors)" if self.errors else ""
            missing = self._not_completed()
            return f"no failure found by {len(self.checked)} checks{note}" + (
                f", but {missing}" if missing else ""
            )
        parts = [
            f"{f.failure_type.value} {f.failure_type.label} ({f.confidence:.0%})"
            for f in sorted(self.findings, key=lambda f: -f.confidence)
        ]
        return "; ".join(parts)

    def explain(self) -> str:
        """A few readable lines: each finding, why it was flagged, and what to try. A suggestion
        is shown as "try:" until a re-run verified it ("fix (verified):", see ``fix()``)."""
        if self.ok:
            return self.summary()
        lines = []
        for f in sorted(self.findings, key=lambda f: -f.confidence):
            lines.append(f"{f.failure_type.value} {f.failure_type.label} ({f.confidence:.0%})")
            lines += [f"  why: {e.detail}" for e in f.evidence]
            if f.prescription is not None:
                label = "fix (verified)" if f.prescription.verified else "try"
                lines.append(f"  {label}: {f.prescription.description}")
        if missing := self._not_completed():
            lines.append(f"incomplete: {missing}")
        if self.judge:
            lines.append(f"judged by {self.judge}")
        return "\n".join(lines)
