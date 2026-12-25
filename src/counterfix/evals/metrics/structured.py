"""Structured output: is the answer valid JSON (and valid against a schema), and do its
fields match the expected ones. A miss points to F2 (format break)."""

from __future__ import annotations

import re
from typing import Any

from counterfix._internal.schema import SchemaRefError, schema_errors
from counterfix._internal.text import strict_json
from counterfix.core.record import CallRecord
from counterfix.core.types import FailureType
from counterfix.evals.metrics.base import Metric

_FENCE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$", re.DOTALL | re.IGNORECASE)


def parse_json(text: str) -> Any:
    """Parse the answer as JSON, allowing one surrounding ```json fence. Raises ValueError."""
    if m := _FENCE.match(text):
        text = m.group(1)
    return strict_json(text)


class JsonValid(Metric):
    """1.0 when the answer parses as JSON and, if ``schema=`` is given, matches it."""

    name = "json_valid"
    needs_reference = False
    default_threshold = 1.0
    failure_type = FailureType.FORMAT_BREAK

    def compute(self, record: CallRecord, reference: Any) -> tuple[float | None, str]:
        try:
            data = parse_json(record.answer_text)
        except ValueError as exc:
            return 0.0, f"not valid JSON: {exc}"
        schema = self.options.get("schema")
        if schema:
            try:
                errors = sorted(schema_errors(schema, data), key=str)
            except SchemaRefError as exc:
                return None, f"not scored: {exc}"
            if errors:
                return 0.0, f"schema: {errors[0].message[:120]}"
        return 1.0, "valid JSON"


def _flatten(data: Any, path: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
    """Leaf values by key path (a tuple, so a key with a dot never clashes with nesting)."""
    if isinstance(data, dict) and data:
        out: dict[tuple[str, ...], Any] = {}
        for k, v in data.items():
            out.update(_flatten(v, (*path, str(k))))
        return out
    return {path: data}


def same_json(want: Any, got: Any) -> bool:
    """Equal as JSON values: ``true`` is not ``1`` (Python says ``True == 1``), numbers
    compare by value (``1`` equals ``1.0``), and objects and arrays element by element."""
    if isinstance(want, bool) or isinstance(got, bool):
        return type(want) is type(got) and want == got
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        return bool(want == got)
    if isinstance(want, dict) and isinstance(got, dict):
        return want.keys() == got.keys() and all(same_json(v, got[k]) for k, v in want.items())
    if isinstance(want, list) and isinstance(got, list):
        return len(want) == len(got) and all(map(same_json, want, got))
    return type(want) is type(got) and bool(want == got)


class JsonMatch(Metric):
    """Share of the reference's fields (nested keys flattened) that the answer gets right."""

    name = "json_match"
    default_threshold = 1.0
    failure_type = FailureType.FORMAT_BREAK

    def compute(self, record: CallRecord, reference: Any) -> tuple[float | None, str]:
        want = reference
        if isinstance(want, str):
            try:
                want = parse_json(want)
            except ValueError:
                return None, "the reference is not JSON"
        try:
            got = parse_json(record.answer_text)
        except ValueError as exc:
            return 0.0, f"not valid JSON: {exc}"
        want_f, got_f = _flatten(want), _flatten(got)
        if not want_f:
            return None, "the reference has no fields"
        missing = object()
        wrong = [
            ".".join(k) or "(root)"
            for k, v in want_f.items()
            if not same_json(v, got_f.get(k, missing))
        ]
        share = 1 - len(wrong) / len(want_f)
        return (
            share,
            "all fields match" if not wrong else f"wrong or missing: {', '.join(wrong[:5])}",
        )
