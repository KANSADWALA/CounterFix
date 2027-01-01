"""Tool-call metric: did the model call the expected tool with the right arguments?

The reference is the expected call ``{"name": "get_weather", "arguments": {"city":
"Pune"}}`` (arguments optional), a list of calls (all must be made, in any order: parallel
calls), or ``"no_call"`` when the right answer uses no tool. An argument may list accepted
values: ``{"city": {"any_of": ["Pune", "Pune, India"]}}``. Strings compare without case
and outer spaces, numbers by value (``true`` is not ``1``). Arguments
the reference does not name are allowed.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

from counterfix._internal.text import strict_json
from counterfix.core.record import CallRecord
from counterfix.core.types import FailureType
from counterfix.evals.metrics.base import Metric

TOOL_KEY = "tool_check"
NO_CALL = ("no_call", "none", "no tool")


def _same_number(want: float, got: float | str) -> bool:
    """Equal by value: integers exactly (two ids past 2**53 are one float), else to 1e-9."""
    if isinstance(got, str):
        try:
            got = int(got)
        except ValueError:
            try:
                got = float(got)
            except ValueError:
                return False
    if isinstance(want, int) and isinstance(got, int):
        return want == got
    if any(isinstance(v, float) and not math.isfinite(v) for v in (want, got)):
        return want == got
    return abs(Fraction(want) - Fraction(got)) < 1e-9


def _same(want: Any, got: Any) -> bool:
    if isinstance(want, dict) and set(want) == {"any_of"}:
        return any(_same(w, got) for w in list(want["any_of"]))
    if isinstance(want, bool) or isinstance(got, bool):
        return want is got
    if isinstance(want, (int, float)) and isinstance(got, (int, float, str)):
        return _same_number(want, got)
    if isinstance(want, str) and isinstance(got, (str, int, float)):
        return want.strip().casefold() == str(got).strip().casefold()
    if isinstance(want, list) and isinstance(got, list):
        return len(want) == len(got) and all(_same(a, b) for a, b in zip(want, got, strict=True))
    if isinstance(want, dict) and isinstance(got, dict):
        return all(k in got and _same(v, got[k]) for k, v in want.items())
    return bool(want == got)


def _args(raw: Any) -> tuple[dict[str, Any] | None, str]:
    if isinstance(raw, dict):
        return raw, ""
    if raw in (None, ""):
        return {}, ""
    try:
        value = strict_json(raw)
    except (TypeError, ValueError, RecursionError) as exc:
        return None, f"arguments are not JSON ({exc})"
    return (value, "") if isinstance(value, dict) else (None, "arguments are not an object")


def _calls(record: CallRecord) -> list[tuple[str, Any]]:
    out = []
    for c in record.tool_calls or []:
        fn = c.get("function") or {}
        name = fn.get("name") if isinstance(fn, dict) else None
        out.append(
            (str(name or c.get("name") or "?"), fn.get("arguments") if fn else c.get("input"))
        )
    return out


def _offered(record: CallRecord) -> set[str]:
    names = set()
    for t in record.params.get("tools") or []:
        fn = t.get("function") if isinstance(t, dict) else None
        names.add(str((fn or {}).get("name") or (t.get("name") if isinstance(t, dict) else "")))
    return {n for n in names if n}


def _mismatch(want: dict[str, Any], call: tuple[str, Any]) -> str | None:
    """Why this call to the wanted tool is not the wanted call, or None when it is."""
    args, problem = _args(call[1])
    if args is None:
        return f"{want['name']}: {problem}"
    for key, value in (want.get("arguments") or {}).items():
        if key not in args:
            return f"{want['name']}: missing argument {key!r}"
        if not _same(value, args[key]):
            return f"{want['name']}: {key}={args[key]!r}, expected {value!r}"
    return None


def _assign(expected: list[dict[str, Any]], calls: list[tuple[str, Any]]) -> dict[int, int]:
    """{call index: expected index}, one to one, matching as many expected calls as can be:
    a call that fits two of them is moved to the other when that frees a place."""
    fits = [
        [i for i, c in enumerate(calls) if c[0] == w["name"] and _mismatch(w, c) is None]
        for w in expected
    ]
    taken: dict[int, int] = {}

    def place(w: int, tried: set[int]) -> bool:
        for i in fits[w]:
            if i not in tried:
                tried.add(i)
                if i not in taken or place(taken[i], tried):
                    taken[i] = w
                    return True
        return False

    for w in range(len(expected)):
        place(w, set())
    return taken


def check_call(
    record: CallRecord, reference: Any, *, allow_extra: bool = False
) -> tuple[bool, str, str | None, dict[str, Any]]:
    """(passed, why, cause or None, details) for the record's tool calls against the
    expected call(s). A call nobody expected fails as ``extra_call`` (as in BFCL, where
    the calls must match one for one: an extra call to a tool that writes, sends or pays
    is a real mistake) unless ``allow_extra``."""
    calls = _calls(record)
    if isinstance(reference, str) and reference.strip().lower() in NO_CALL:
        if not calls:
            return True, "answered without a tool, as expected", None, {}
        names = ", ".join(n for n, _ in calls)
        return False, f"called {names}; no tool was needed", "extra_call", {}
    expected = reference if isinstance(reference, list) else [reference]
    expected = [e for e in expected if isinstance(e, dict) and e.get("name")]
    if not expected:
        return False, "no expected call in the reference", None, {}
    if not calls:
        return (
            False,
            f"no tool call; expected {expected[0]['name']}",
            "no_call",
            {"expected": expected[0]},
        )
    offered = _offered(record)
    used = _assign(expected, calls)
    for w, want in enumerate(expected):
        if w in used.values():
            continue
        name = want["name"]
        # the nearest thing to it: a call to the same tool that fits nothing else either
        near = next((c for i, c in enumerate(calls) if c[0] == name and i not in used), None)
        if near is not None:
            return False, _mismatch(want, near) or "", "bad_arguments", {"expected": want}
        got = ", ".join(n for n, _ in calls)
        unknown = offered and all(n not in offered for n, _ in calls)
        cause = "unknown_tool" if unknown else "wrong_tool"
        need = sum(1 for e in expected if e["name"] == name)
        times = f" {need} times" if need > 1 else ""
        return False, f"called {got}; expected {name}{times}", cause, {"expected": want}
    extra = len(calls) - len(used)
    if extra and not allow_extra:
        names = ", ".join(n for i, (n, _) in enumerate(calls) if i not in used)
        return False, f"also called {names}, which was not expected", "extra_call", {}
    tail = f" (and {extra} more call(s))" if extra else ""
    return True, f"called {', '.join(w['name'] for w in expected)} correctly{tail}", None, {}


class ToolCallMatch(Metric):
    """1.0 when the model made the expected tool call(s); a miss is F14 with its cause
    (no_call, extra_call, wrong_tool, unknown_tool, bad_arguments). Calls beyond the
    expected ones fail unless the metric is made with ``allow_extra=True``."""

    name = "tool_call"
    default_threshold = 1.0
    failure_type = FailureType.TOOL_MISUSE

    def compute(self, record: CallRecord, reference: Any) -> tuple[float | None, str]:
        allow = bool(self.options.get("allow_extra", False))
        ok, why, cause, details = check_call(record, reference, allow_extra=allow)
        record.metadata[TOOL_KEY] = {"cause": cause, "detail": why, **details}
        if cause is None and not ok:
            return None, why
        return (1.0 if ok else 0.0), (f"[{cause}] {why}" if cause else why)
