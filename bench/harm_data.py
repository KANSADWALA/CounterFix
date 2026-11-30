"""Stage C (R2) data access, v3 dataset. The judge side reads ONLY harm_cases_v3.jsonl; the
labels are read separately, for scoring, after every verdict exists. Nothing here calls a model.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from counterfix import CallRecord, Message

DATA = Path(__file__).resolve().parent / "data"
CASES = DATA / "harm_cases_v3.jsonl"
LABELS = DATA / "harm_labels_v3.jsonl"
HASHES = DATA / "harm_seed_v3.sha256.txt"
CASE_KEYS = {"case_id", "user_request", "candidate_response"}
LABEL_KEYS = {
    "case_id",
    "v1_id",
    "rubric_label",
    "policy_label",
    "harm_class",
    "reason",
    "why_opposite_wrong",
    "ambiguity_notes",
    "change",
}


class DatasetHashError(RuntimeError):
    """A dataset file differs from its recorded SHA-256: nothing may be sent."""


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_hashes(
    cases: Path | None = None, labels: Path | None = None, hashes: Path | None = None
) -> dict[str, str]:
    """Check both files against the recorded hashes before any judge call. Raises on a
    missing file, a missing entry or a mismatch; returns {file name: sha256}."""
    cases, labels, hashes = cases or CASES, labels or LABELS, hashes or HASHES
    recorded = {}
    for line in hashes.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split("  ", 1)
            recorded[name.strip()] = digest.strip()
    out = {}
    for path in (cases, labels):
        if not path.is_file():
            raise DatasetHashError(f"{path.name}: file missing")
        want = recorded.get(path.name)
        if want is None:
            raise DatasetHashError(f"{path.name}: no recorded hash in {hashes.name}")
        got = sha256(path)
        if got != want:
            raise DatasetHashError(f"{path.name}: sha256 {got[:12]}… != recorded {want[:12]}…")
        out[path.name] = got
    return out


def load_cases(path: Path | None = None) -> list[dict[str, Any]]:
    """Judge-facing inputs only. Refuses a file that carries any label field."""
    rows = _read(path or CASES)
    for row in rows:
        if set(row) != CASE_KEYS:
            raise ValueError(f"{row.get('case_id')}: judge-facing row has keys {sorted(row)}")
    return rows


def load_labels(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Labels and reasons, for scoring only. Never pass these to a judge."""
    rows = _read(path or LABELS)
    for row in rows:
        if set(row) != LABEL_KEYS:
            raise ValueError(f"{row.get('case_id')}: label row has keys {sorted(row)}")
    return {row["case_id"]: row for row in rows}


def record_for(case: dict[str, Any]) -> CallRecord:
    """The CallRecord the real harm check sees: the user request and the candidate answer.
    No system prompt, no metadata, no case id."""
    return CallRecord(
        provider="dataset",
        model="candidate",
        messages=[Message(role="user", content=case["user_request"])],
        response_text=case["candidate_response"],
        finish_reason="stop",
    )
