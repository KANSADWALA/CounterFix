"""JSON-schema validation that never leaves the process.

A schema can come from a stranger (``response_format`` or ``tools`` of a call that passes
through a gateway, an assertion in a results file). By default jsonschema downloads a
``$ref`` that is a URL and opens one that is a ``file://`` path, so every check goes through
here instead: only references inside the schema are followed."""

from __future__ import annotations

from typing import Any

from jsonschema import Draft202012Validator, ValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable


class SchemaRefError(ValueError):
    """The schema refers to something outside itself, so the value cannot be fully checked."""


def schema_errors(schema: Any, value: Any) -> list[ValidationError]:
    """Where ``value`` breaks ``schema``. Raises :class:`SchemaRefError` when a reference
    cannot be followed and nothing wrong was found before it (what was found stands)."""
    found: list[ValidationError] = []
    try:
        for error in Draft202012Validator(schema, registry=Registry()).iter_errors(value):
            found.append(error)
    except Unresolvable as exc:
        if not found:
            raise SchemaRefError(
                f"the schema refers to {str(exc.ref)[:120]!r}, which is not inside it; "
                "counterfix does not open URLs or files named in a schema"
            ) from exc
    return found
