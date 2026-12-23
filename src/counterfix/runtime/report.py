"""Logs and reports: write calls to a JSONL file, read them back, and show what was found.

>>> client = guard(OpenAI(), config=Config(on_diagnosis=log_to("calls.jsonl")))  # doctest: +SKIP

Then ``counterfix diagnose calls.jsonl --html report.html`` turns the log into a report.
Each line of a log holds ``{"record": ..., "diagnosis": ...}``; a line holding a bare
CallRecord is read too.
"""

from __future__ import annotations

import html
import json
import re
import threading
import warnings
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from counterfix._internal.lines import append_line, cut_off, read_json_lines
from counterfix.core.config import DiagnosisHook
from counterfix.core.diagnosis import Diagnosis
from counterfix.core.record import CallRecord

_SECRET = re.compile(r"auth|key|token|secret|password|cookie|signature", re.IGNORECASE)
_HEADER_PARAMS = ("extra_headers", "headers", "default_headers")


def _redacted(params: dict[str, Any]) -> dict[str, Any]:
    """Request parameters safe to write to disk: secret-looking headers and keys masked."""
    out = dict(params)
    for name in _HEADER_PARAMS:
        if isinstance(out.get(name), dict):
            out[name] = {k: "***" if _SECRET.search(str(k)) else v for k, v in out[name].items()}
    for name in list(out):
        if name not in _HEADER_PARAMS and _SECRET.search(name) and isinstance(out[name], str):
            out[name] = "***"
    return out


def log_line(record: CallRecord, diagnosis: Diagnosis) -> str:
    """One JSON line holding the call and what counterfix found. Secret-looking headers
    are masked, and values JSON cannot hold (SDK objects) are written as text, so a line
    is never lost to an odd parameter."""
    data = record.model_dump(mode="python")
    data["params"] = _redacted(data.get("params") or {})
    return json.dumps(
        {"record": data, "diagnosis": diagnosis.model_dump(mode="json")},
        ensure_ascii=False,
        default=_as_text,
    )


def _as_text(value: Any) -> Any:
    """json.dumps fallback: pydantic models as dicts, everything else as its repr."""
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return dump(mode="json")
        except Exception:
            pass
    if isinstance(value, type):
        return value.__name__  # e.g. response_format=MyModel from parse()
    return repr(value)


def log_to(path: str | Path) -> DiagnosisHook:
    """A ``Config.on_diagnosis`` hook that appends every guarded call to a JSONL file."""
    target = Path(path)
    lock = threading.Lock()

    def hook(record: CallRecord, diagnosis: Diagnosis) -> None:
        line = log_line(record, diagnosis)
        with lock:
            append_line(target, line)

    return hook


def load_log(path: str | Path) -> list[CallRecord]:
    """The calls in a JSONL log written by :func:`log_to` (or one CallRecord per line).
    A line a crash cut short is skipped with a warning; any other line that is not a call
    record is an error, since the file is then probably not a log."""
    records: list[CallRecord] = []
    damaged: list[int] = []
    for n, line in enumerate(read_json_lines(path), 1):
        if not line.strip():
            continue
        if cut_off(line):
            damaged.append(n)
            continue
        try:
            obj = json.loads(line)
            record = CallRecord.model_validate(obj.get("record", obj))
            for name in _HEADER_PARAMS:  # masked secrets: let the client send its own
                headers = record.params.get(name)
                if isinstance(headers, dict):
                    record.params[name] = {k: v for k, v in headers.items() if v != "***"}
            records.append(record)
        except Exception as exc:
            raise ValueError(f"{path}:{n}: not a call record ({exc})") from exc
    if damaged and not records:
        raise ValueError(f"{path}:{damaged[0]}: not a call record (the line is cut short)")
    if damaged:
        warnings.warn(
            f"{path}: skipped {len(damaged)} line(s) that are cut short (first: {damaged[0]})",
            RuntimeWarning,
            stacklevel=2,
        )
    return records


def _short(text: str, limit: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def counts(diagnoses: Iterable[Diagnosis]) -> Counter[str]:
    """How many calls had each failure type, e.g. {"F1 Truncation": 3}."""
    found: Counter[str] = Counter()
    for d in diagnoses:
        found.update({f"{f.failure_type.value} {f.failure_type.label}" for f in d.findings})
    return found


def text_report(diagnoses: list[Diagnosis], *, failures_only: bool = True) -> str:
    """A terminal summary: totals per failure type, then each flagged call explained."""
    flagged = [d for d in diagnoses if not d.ok]
    lines = [f"{len(diagnoses)} call(s) checked, {len(flagged)} with a failure."]
    for name, n in sorted(counts(diagnoses).items()):
        lines.append(f"  {name:<40} {n}")
    unchecked = [d for d in diagnoses if d.check_failed is not None]
    if unchecked:
        why = _short(unchecked[0].check_failed or "", 200)
        lines.append(f"  {len(unchecked)} call(s) NOT fully checked: {why}")
    lines += speed_lines(diagnoses)
    for d in diagnoses if not failures_only else flagged:
        record = d.record
        prompt = _short(record.prompt_text) if record is not None else d.record_id
        model = f" [{record.model}]" if record is not None and record.model else ""
        lines += ["", f"- {prompt}{model}"]
        lines += ["    " + line for line in d.explain().splitlines()]
    return "\n".join(lines)


def _timed(diagnoses: Iterable[Diagnosis]) -> list[CallRecord]:
    return [d.record for d in diagnoses if d.record is not None and d.record.latency_ms is not None]


def speed_lines(diagnoses: Iterable[Diagnosis]) -> list[str]:
    """Speed and cost per model (latency, TTFT, tokens/s percentiles), when calls were timed."""
    from counterfix.runtime.perf import by_model, speed_summary

    timed = _timed(diagnoses)
    if not timed:
        return []
    lines = ["", "Speed and cost"]
    for model, records in sorted(by_model(timed).items()):
        lines.append(f"[{model}] " + speed_summary(records).table())
    return lines


def _speed_html(diagnoses: list[Diagnosis]) -> str:
    from counterfix.runtime.perf import Spread, by_model, speed_summary

    timed = _timed(diagnoses)
    if not timed:
        return ""

    def cells(s: Spread) -> str:
        return "".join(
            f"<td>{x:.0f}</td>" if x is not None else "<td>-</td>" for x in (s.p50, s.p95, s.p99)
        )

    rows = []
    for model, records in sorted(by_model(timed).items()):
        s = speed_summary(records)
        cost = f"${s.cost_usd:.4f}" if s.cost_usd is not None else "-"
        rows.append(
            f"<tr><td>{html.escape(model)}</td><td>{s.calls}</td>{cells(s.latency_ms)}"
            f"{cells(s.ttft_ms)}<td>{s.tokens_per_s.p50 or 0:.0f}</td><td>{cost}</td></tr>"
        )
    return (
        "<h2>Speed and cost</h2><table><tr><th>Model</th><th>Calls</th><th>Latency p50</th>"
        "<th>p95</th><th>p99</th><th>TTFT p50</th><th>p95</th><th>p99</th>"
        "<th>Tokens/s p50</th><th>Cost</th></tr>" + "".join(rows) + "</table>"
        "<p class='muted'>milliseconds; TTFT only for streamed calls</p>"
    )


_CSS = """
:root { --bg:#fff; --fg:#1d1d1f; --muted:#6e6e73; --card:#f5f5f7; --line:#d2d2d7;
        --bad:#b42318; --ok:#067647; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#141416; --fg:#f5f5f7; --muted:#a1a1a6; --card:#1f1f23; --line:#3a3a3f;
          --bad:#f97066; --ok:#47cd89; } }
body { background:var(--bg); color:var(--fg); margin:0 auto; max-width:900px; padding:24px 16px;
       font:15px/1.5 system-ui, sans-serif; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:17px; margin:20px 0 0; }
.muted { color:var(--muted); }
table { border-collapse:collapse; margin:16px 0; }
td, th { padding:4px 12px 4px 0; text-align:left; }
details { background:var(--card); border:1px solid var(--line); border-radius:8px;
          margin:8px 0; padding:8px 12px; }
summary { cursor:pointer; } .bad { color:var(--bad); font-weight:600; } .ok { color:var(--ok); }
pre { white-space:pre-wrap; word-break:break-word; margin:4px 0 8px; font-size:13px; }
"""


def html_report(diagnoses: list[Diagnosis], *, title: str = "counterfix report") -> str:
    """A single self-contained HTML file: totals, then one expandable card per call."""
    e = html.escape
    flagged = sum(not d.ok for d in diagnoses)
    rows = "".join(
        f"<tr><td>{e(name)}</td><td>{n}</td></tr>" for name, n in sorted(counts(diagnoses).items())
    )
    cards = []
    for d in sorted(diagnoses, key=lambda d: d.ok):  # failures first
        record = d.record
        prompt = record.prompt_text if record is not None else ""
        answer = record.answer_text if record is not None else ""
        status = (
            '<span class="ok">ok</span>' if d.ok else f'<span class="bad">{e(d.summary())}</span>'
        )
        body = "".join(
            f"<p><b>{e(f.failure_type.value)} {e(f.failure_type.label)}</b> "
            f"({f.confidence:.0%})</p>"
            + "".join(f"<pre>why: {e(ev.detail)}</pre>" for ev in f.evidence)
            + (
                f"<pre>{'fix (verified)' if f.prescription.verified else 'try'}: "
                f"{e(f.prescription.description)}</pre>"
                if f.prescription
                else ""
            )
            for f in d.findings
        )
        model = f' <span class="muted">{e(record.model)}</span>' if record and record.model else ""
        cards.append(
            f"<details{'' if d.ok else ' open'}><summary>{status} · {e(_short(prompt, 80))}"
            f"{model}</summary>{body}<p class='muted'>prompt</p><pre>{e(prompt)}</pre>"
            f"<p class='muted'>answer</p><pre>{e(answer) or '(empty)'}</pre></details>"
        )
    judge = next((d.judge for d in diagnoses if d.judge), None)
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{e(title)}</title><style>{_CSS}</style></head><body>"
        f"<h1>{e(title)}</h1><p class='muted'>{len(diagnoses)} call(s) checked, {flagged} with "
        f"a failure{' · judged by ' + e(judge) if judge else ' · live checks only'}</p>"
        f"<table><tr><th>Failure</th><th>Calls</th></tr>{rows}</table>{_speed_html(diagnoses)}"
        f"{''.join(cards)}"
        f"</body></html>"
    )
