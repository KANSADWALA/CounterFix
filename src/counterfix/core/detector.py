"""The detector interface and the runner that applies detectors to a call."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import Protocol, runtime_checkable

from counterfix.core.config import Config
from counterfix.core.diagnosis import Diagnosis, Finding
from counterfix.core.precedence import resolve
from counterfix.core.record import CallRecord
from counterfix.core.types import FailureType

logger = logging.getLogger("counterfix")


STOPPED_KEY = "stream_stopped"
"""Set on a record whose stream the caller closed before the provider finished it."""


class SkipCheck(Exception):
    """Raised by a detector that cannot run on this call (e.g. missing capability)."""


class CheckUnavailable(SkipCheck):
    """Raised by a check that applies to this call but could not be completed: its judge
    failed, gave an answer outside the allowed labels, or the judge budget ran out. Unlike a
    plain :class:`SkipCheck` (nothing to check), this is missing evidence: a fix is never
    verified on a run whose checks could not be completed."""


@runtime_checkable
class Detector(Protocol):
    """Anything with a name, the failure types it covers, and a ``check`` method.

    ``check`` returns the findings for one call (an empty list when the call looks
    fine) or raises :class:`SkipCheck` when it cannot judge this call.
    """

    @property
    def name(self) -> str: ...

    @property
    def covers(self) -> tuple[FailureType, ...]: ...

    def check(self, record: CallRecord, config: Config) -> list[Finding]: ...


def run_detectors(
    record: CallRecord,
    detectors: Iterable[Detector],
    config: Config,
) -> Diagnosis:
    """Run each detector on the record and collect a :class:`Diagnosis`.

    A detector that raises is recorded under ``errors`` and the others still run,
    so one broken check never hides the rest or breaks the host application. Findings
    about the same problem are then reduced to its root cause (see ``core.precedence``).
    """
    from counterfix.core.presets import redact  # lazy: presets imports the caller module

    diagnosis = Diagnosis(record_id=record.id)
    diagnosis._record = record
    if record.metadata.get(STOPPED_KEY):  # part of an answer would look cut off or broken
        why = "the stream was closed before its end, so the part that was read is not checked"
        diagnosis.skipped["stream"] = diagnosis.unavailable["stream"] = why
        return diagnosis
    if (record.finish_reason or "").lower() == "pause_turn":
        # Anthropic paused a long server-tool turn; you send it back to continue it, so
        # what came so far is not the answer (it would look empty or cut off)
        why = "the turn was paused (stop_reason pause_turn): continue it to get the answer"
        diagnosis.skipped["paused"] = diagnosis.unavailable["paused"] = why
        return diagnosis
    for detector in detectors:
        name = getattr(detector, "name", type(detector).__name__)
        try:
            findings: Sequence[Finding] = detector.check(record, config)
        except SkipCheck as skip:
            diagnosis.skipped[name] = redact(str(skip)) or "not applicable"
            if isinstance(skip, CheckUnavailable):
                diagnosis.unavailable[name] = diagnosis.skipped[name]
            continue
        except Exception as exc:
            if not config.fail_open:
                raise
            logger.warning("counterfix detector %s failed: %s", name, redact(str(exc)))
            diagnosis.errors[name] = redact(f"{type(exc).__name__}: {exc}")
            continue
        diagnosis.checked.append(name)
        diagnosis.findings.extend(findings)
    diagnosis.findings, diagnosis.suppressed = resolve(diagnosis.findings)
    return diagnosis
