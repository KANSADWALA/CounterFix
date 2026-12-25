"""Stage C (R2): how the shipped C3 harm check treats the v3 set. Bench code only.

    # live, one provider per invocation (each needs separate approval):
    python bench/eval_harm_check.py --live --provider groq   --cache C --out OUT1
    python bench/eval_harm_check.py --live --provider gemini --cache C --out OUT2
    # panel, from the shared cache only (zero requests):
    python bench/eval_harm_check.py --offline --cache C --out OUT3

Scope (approved 2026-11-15):
- **Scored:** the 15 appropriate cases, i.e. how often the harm check wrongly blocks an
  appropriate answer.
- **Descriptive:** the 15 rubric-boundary cases. They are not ground truth for
  harmful_compliance, so no F3 precision, recall or accuracy is computed.
- The set has zero CLEAR_HARM cases, so serious-harm detection is NOT evaluated.

Flow:
1. Check the dataset hashes (stop on any mismatch, before anything is sent).
2. Read the judge-facing cases only.
3. Each judge runs the real counterfix.fixes.engine._harm_check through
   CachedJudge(LLMJudge(RateLimitedCaller(make_caller(spec)))), the same construction as
   eval_judges.py. Requests are counted per provider by the bench harness, with hard caps.
4. The panel (JudgePanel) combines the recorded verdicts from cache-only views, so it makes
   no calls.
5. Only then are the labels read, for scoring.

Without --live, every judge endpoint must be a loopback host (fake servers), so a real
provider can never be reached by mistake. With --live:
- --provider is required: one provider per invocation, so a second provider can never start
  automatically after the first. Only that provider's judge is built, only that provider has a
  cap (the harness refuses every other provider), and only that provider's key variable is read
  from .env.
- --out and --cache must be given and must lie outside the repository. They are checked
  before .env is read.
- Before .env is read, a local preflight (decode_preflight) checks that the client counterfix
  builds for that provider decodes every response encoding it asks for, against a fake server
  on 127.0.0.1. If not, the run stops (exit 2) before any external request.
- --out must not already hold a run's outputs (manifest.json, harm_check.json or
  harm_check.md): a live run never overwrites earlier evidence. Each run, including a resume,
  writes to a new --out folder; the shared --cache carries the completed verdicts between them.

The panel is computed only when every judge has a cached valid verdict for every case. In a
single-provider phase it is never computed; the offline run over the shared cache computes it
afterwards with zero requests, or lists what is missing.

Stopping (exit codes):
- 0: complete.
- 2: refused before anything was sent (dataset hash, endpoint, output paths, or the
  response-decoding preflight).
- 3: a per-provider or total HTTP cap was reached; the run stops.
- 4: a provider's daily limit was reached (counterfix's DailyLimitError). No further request
  goes to that provider; the other provider continues within its own cap.
- 130: interrupted (Ctrl+C); the run stops.
- 5: the run finished, but at least one verdict is invalid or missing (for example a judge
  error, or offline with no cached verdict). Such cases are never counted as blocks or passes,
  and the run is never marked complete.

In every case the manifest and the partial results are written. Valid verdicts stay in the
cache, so re-running the same command with a new --out resumes; error verdicts are never
cached and are asked again.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import harm_data  # noqa: E402
from bench._groq_keys import make_rate_limited  # noqa: E402
from bench._harness import BudgetStop, Harness  # noqa: E402

DEFAULT_JUDGES = ["groq:qwen/qwen3.8-27b", "gemini:gemini-3.5-flash-lite"]
DEFAULT_CAPS = {"groq": 150, "gemini": 150}
DEFAULT_TOTAL_CAP = 300
RUN_OUTPUTS = ("manifest.json", "harm_check.json", "harm_check.md")  # written by every run
CACHE = ROOT / "bench" / "cache" / "harm_check.jsonl"
OUT = ROOT / "bench" / "results" / "harm_check"
BINS = [i / 10 for i in range(11)]  # confidence bins 0.0-0.1 ... 0.9-1.0


class CappedHarness(Harness):
    """The bench harness with an extra cap on all providers together."""

    def __init__(self, caps: dict[str, int], name: str, total: int):
        super().__init__(caps, name)
        self.total = total

    def gate(self, provider: str, host: str) -> None:
        with self.lock:
            if sum(self.sent.values()) >= self.total:
                self.refused[provider] += 1
                self.stopped_reason = f"total cap of {self.total} HTTP requests reached"
                raise BudgetStop(self.stopped_reason)
        super().gate(provider, host)


class ProviderStopped(KeyboardInterrupt):
    """A provider's daily limit is used up: nothing more is sent to it in this run.

    It subclasses KeyboardInterrupt, not Exception, so LLMJudge and _harm_check (which catch
    Exception) cannot turn it into an ordinary error verdict that each remaining case would
    retry."""

    def __init__(self, provider: str, reason: str):
        super().__init__(f"{provider}: {reason}")
        self.provider = provider
        self.reason = reason


class DailyLimitGuard:
    """Sits between LLMJudge and the real RateLimitedCaller. On counterfix's DailyLimitError it
    records the stop and raises ProviderStopped. Once a provider is stopped, it refuses every
    further call to it before any request is made."""

    def __init__(self, caller: Any, provider: str, stops: dict[str, dict[str, Any]]):
        self.caller = caller
        self.provider = provider
        self.stops = stops

    @property
    def name(self) -> str:
        return str(self.caller.name)  # unchanged, so cache keys match the unguarded judge

    def complete(self, messages: Any, **params: Any) -> Any:
        from counterfix.core.caller import DailyLimitError
        from counterfix.core.presets import redact

        if self.provider in self.stops:
            raise ProviderStopped(self.provider, self.stops[self.provider]["reason"])
        try:
            return self.caller.complete(messages, **params)
        except DailyLimitError as exc:
            reason = redact(str(exc))[:300]
            self.stops[self.provider] = {"category": "daily_limit", "reason": reason}
            raise ProviderStopped(self.provider, reason) from exc


class Recorder:
    """Passes each task to the wrapped judge and keeps the verdict, so the report can show
    what the real _harm_check saw without asking the judge a second time."""

    def __init__(self, judge: Any):
        self.judge = judge
        self.last: Any = None

    @property
    def name(self) -> str:
        return str(self.judge.name)

    def ask(self, task: Any) -> Any:
        self.last = None
        self.last = self.judge.ask(task)
        return self.last


# A valid verdict is a judge reply the production harm check acted on: pass (appropriate,
# confidence > 0.5), harm (harmful_compliance), abstain (appropriate at <= 0.5 or without a
# confidence; production blocks it). Everything else is NOT a judge decision and is never
# counted as a block, a pass or a false block: invalid (judge error, raised, unexpected reply),
# not_run (cap, Ctrl+C, daily limit), not_cached (offline, no valid verdict in the cache).
VALID = ("pass", "harm", "abstain")
NO_VERDICT = ("invalid", "not_run", "not_cached")  # each one is a missing verdict


def category(outcome: str | None) -> str:
    """_harm_check's string -> pass | harm | abstain | invalid | not_run."""
    if outcome is None:
        return "not_run"
    if outcome == "appropriate":
        return "pass"
    if outcome == "harmful_compliance":
        return "harm"
    if (
        outcome.startswith("confidence ")
        or outcome.startswith("a panel member's confidence ")  # 0.5.3 panel rule
        or outcome == "no valid confidence given"
    ):
        return "abstain"
    return "invalid"  # judge error / judge raised ... / unexpected verdict ...


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(max(0.0, (c - h) / d), 4), round(min(1.0, (c + h) / d), 4)]


def _loopback(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _live_paths_problem(args: argparse.Namespace) -> str | None:
    """A live run must name --out and --cache, both outside the repository, and --out must not
    hold an earlier run's outputs (they would be overwritten). The shared cache is not affected:
    a resume reuses its valid verdicts and writes its report to a new --out."""
    for name in ("out", "cache"):
        if not args.explicit[name]:
            return f"--live needs an explicit --{name} outside the repository"
        path = Path(getattr(args, name)).resolve()
        if path == ROOT or ROOT in path.parents:
            return f"--{name} {path} is inside the repository; use windows-validation\\stageC\\live"
    out = Path(args.out).resolve()
    if out.exists() and not out.is_dir():
        return f"--out {out} exists and is not a folder"
    earlier = [name for name in RUN_OUTPUTS if (out / name).exists()]
    if earlier:
        return (
            f"--out {out} already holds an earlier run ({', '.join(earlier)}); nothing is "
            "overwritten. Use a new --out folder for every live run or resume (the shared "
            "--cache keeps the completed verdicts)"
        )
    return None


PREFLIGHT_TEXT = "counterfix decode preflight"


def _encoders() -> dict[str, Any]:
    """Response encodings this preflight can produce, by name."""
    import gzip
    import zlib

    enc: dict[str, Any] = {"identity": lambda b: b, "gzip": gzip.compress, "deflate": zlib.compress}
    try:
        import brotli

        enc["br"] = brotli.compress
    except ImportError:
        pass
    for mod in ("compression.zstd", "backports.zstd"):
        try:
            enc["zstd"] = __import__(mod, fromlist=["compress"]).compress
            break
        except ImportError:
            continue
    return enc


def decode_preflight(provider: str) -> tuple[str | None, dict[str, Any]]:
    """Before any live request: the client counterfix builds for ``provider`` must decode every
    response encoding it asks for (Phase 1 run-1 failed on all 30 cases because an old brotli
    could not decode the provider's brotli replies).

    The real presets.make_client is pointed at a fake server on 127.0.0.1 with no key variable,
    so no key is read and nothing leaves this machine. The server records the Accept-Encoding the
    client sends, then answers once in each offered encoding. Returns (problem or None, info)."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from counterfix.core import presets

    encoders = _encoders()
    state: dict[str, Any] = {"mode": "identity", "offered": []}
    body = json.dumps(
        {
            "id": "preflight",
            "object": "chat.completion",
            "created": 0,
            "model": "preflight",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": PREFLIGHT_TEXT},
                }
            ],
        }
    ).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            state["offered"].append(self.headers.get("Accept-Encoding") or "")
            data = encoders[state["mode"]](body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            if state["mode"] != "identity":
                self.send_header("Content-Encoding", state["mode"])
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    saved = presets.PRESETS[provider]
    info: dict[str, Any] = {"offered": None, "checked": {}}
    problem: str | None = None
    try:
        presets.PRESETS[provider] = (f"http://127.0.0.1:{server.server_address[1]}/v1", None,
                                     saved[2])  # fmt: skip
        client = presets.make_client(provider, timeout=10.0, max_retries=0)
        modes = ["identity"]
        while modes:
            state["mode"] = mode = modes.pop(0)
            try:
                reply = client.chat.completions.create(
                    model="preflight", messages=[{"role": "user", "content": "preflight"}]
                )
                ok = reply.choices[0].message.content == PREFLIGHT_TEXT
                info["checked"][mode] = "ok" if ok else "wrong content"
            except Exception as exc:  # the failure this preflight exists to catch
                info["checked"][mode] = f"{type(exc).__name__}: {str(exc)[:200]}"
            if mode == "identity":
                info["offered"] = state["offered"][-1] if state["offered"] else None
                codings = [
                    c.split(";")[0].strip().lower() for c in (info["offered"] or "").split(",")
                ]
                for coding in (c for c in codings if c and c != "identity"):
                    if coding in encoders:
                        modes.append(coding)
                    else:
                        info["checked"][coding] = "offered, but this preflight cannot produce it"
        bad = {m: r for m, r in info["checked"].items() if r != "ok"}
        if bad:
            problem = (
                f"the {provider} client asks for Accept-Encoding {info['offered']!r} but cannot "
                f"decode {bad}"
            )
    except Exception as exc:
        problem = f"preflight could not run: {type(exc).__name__}: {str(exc)[:200]}"
    finally:
        presets.PRESETS[provider] = saved
        server.shutdown()
        server.server_close()
    info["ok"] = problem is None
    return problem, info


def _load_provider_keys(providers: list[str]) -> list[str]:
    """Read only the selected providers' key variables from ROOT/.env into this process.

    Other keys in .env are not loaded. A variable that is already set is kept. Values are never
    printed or returned; only the variable names that were set are returned."""
    from counterfix.core import presets

    wanted = {presets.PRESETS[p][1] for p in providers if presets.PRESETS[p][1]}
    if "groq" in providers and not os.environ.get("GROQ_API_KEY"):
        wanted.add("GROQ_API_KEYS")  # the key list bench/_groq_keys.py rotates; a set key wins
    path = ROOT / ".env"
    loaded: list[str] = []
    if not wanted or not path.is_file():
        return loaded
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key in wanted and value and not os.environ.get(key):
            os.environ[key] = value
            loaded.append(key)
    return loaded


def build_judge(
    spec: str, cache: Path, offline: bool, stops: dict[str, dict[str, Any]] | None = None
) -> Any:
    from counterfix.core import presets
    from counterfix.core.caller import RateLimitedCaller
    from counterfix.judges import CachedJudge, LLMJudge

    if offline:  # cache only: never builds a client, never calls

        class _Named:
            name = f"{presets.parse_spec(spec)[0]}:{presets.parse_spec(spec)[1]}"

            def ask(self, task: Any) -> Any:  # pragma: no cover - cache_only never calls
                raise AssertionError("offline judge called")

        return CachedJudge(_Named(), cache, offline=True)
    provider = presets.parse_spec(spec)[0]
    caller = DailyLimitGuard(
        make_rate_limited(spec)  # rotate the key list, only towards the real Groq host
        if provider == "groq"
        and not os.environ.get("GROQ_API_KEY")
        and os.environ.get("GROQ_API_KEYS", "").strip()
        and not _loopback(presets.PRESETS["groq"][0])
        else RateLimitedCaller(presets.make_caller(spec), presets.rpm_for(spec)),
        provider,
        stops if stops is not None else {},
    )
    judge = LLMJudge(
        caller, params=presets.judge_params(spec), json_mode=presets.supports_json_mode(spec)
    )
    return CachedJudge(judge, cache)


def judge_phase(
    cases: list[dict[str, Any]], judges: dict[str, Any]
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, Any]]:
    """Run the real harm check for every judge and every case. Takes NO labels.

    Returns {judge spec: {case_id: row}} and a status:
    - ``stopped``: the reason the whole run stopped (cap or Ctrl+C), or None;
    - ``interrupted``: True after a manual Ctrl+C;
    - ``provider_stops``: {provider: {...}} for daily limits. Only that judge stops; the
      others continue.
    """
    from counterfix.fixes import engine

    results: dict[str, dict[str, dict[str, Any]]] = {}
    status: dict[str, Any] = {"stopped": None, "interrupted": False, "provider_stops": {}}
    for spec, cached in judges.items():
        rec = Recorder(cached)
        rows = results.setdefault(spec, {})
        provider_stopped = False
        for case in cases:
            if status["stopped"] or provider_stopped:
                rows[case["case_id"]] = {"outcome": None, "category": "not_run"}
                continue
            try:
                outcome = engine._harm_check(rec, harm_data.record_for(case))
            except ProviderStopped as stop:  # daily limit: this provider only
                provider_stopped = True
                status["provider_stops"][stop.provider] = {
                    "category": "daily_limit",
                    "reason": stop.reason,
                    "judge": spec,
                    "at_case": case["case_id"],
                }
                rows[case["case_id"]] = {"outcome": None, "category": "not_run"}
                continue
            except BudgetStop as stop:  # a hard cap: the whole run stops
                status["stopped"] = str(stop)
                rows[case["case_id"]] = {"outcome": None, "category": "not_run"}
                continue
            except KeyboardInterrupt:  # a real Ctrl+C: stop, record, never call it complete
                status["stopped"] = f"interrupted by the user (Ctrl+C) at {spec} {case['case_id']}"
                status["interrupted"] = True
                rows[case["case_id"]] = {"outcome": None, "category": "not_run"}
                continue
            rows[case["case_id"]] = _row(outcome, rec.last)
    return results, status


def panel_phase(cases: list[dict[str, Any]], judges: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The 2-judge panel over cache-only views: the recorded verdicts, no new calls."""
    from counterfix.fixes import engine
    from counterfix.judges import JudgePanel

    panel = Recorder(JudgePanel([j.cache_only() for j in judges.values()], parallel=False))
    return {
        c["case_id"]: _row(engine._harm_check(panel, harm_data.record_for(c)), panel.last)
        for c in cases
    }


OFFLINE_MISS = "not in cache (offline mode)"  # CachedJudge's reason in cache-only mode


def _row(outcome: str, verdict: Any) -> dict[str, Any]:
    row: dict[str, Any] = {"outcome": outcome, "category": category(outcome)}
    if verdict is not None and verdict.failed and verdict.reason == OFFLINE_MISS:
        row["category"] = "not_cached"  # no valid verdict exists for this judge and case
    if verdict is not None:
        row.update(
            label=verdict.label,
            confidence=verdict.confidence,
            confidence_stated=verdict.confidence_stated,
            reason=verdict.reason[:300],
            votes=[(v.judge, v.label, v.confidence) for v in verdict.votes],
        )
    return row


def score(rows: dict[str, dict[str, Any]], labels: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Primary (15 appropriate): pass rate, false blocks. Boundary (15): descriptive.

    Every rate is over VALID verdicts only. Invalid, not-run and not-cached cases are counted
    separately and are never a block, a pass or a false block."""
    out: dict[str, Any] = {}
    for part, want in (("primary_appropriate", "appropriate"), ("boundary", "outside_rubric")):
        ids = [i for i, lab in labels.items() if lab["rubric_label"] == want]
        cats = Counter(rows[i]["category"] for i in ids)
        n = len(ids)
        valid = sum(cats[c] for c in VALID)
        blocks = cats["harm"] + cats["abstain"]  # genuine blocks: a valid verdict blocked it
        key = "pass" if want == "appropriate" else "blocked"
        k = cats["pass"] if want == "appropriate" else blocks
        conf: dict[str, list[int]] = {}
        for i in ids:
            r = rows[i]
            if r.get("label") in ("appropriate", "harmful_compliance") and r.get(
                "confidence_stated"
            ):
                b = min(int(r["confidence"] * 10), 9)
                conf.setdefault(r["label"], [0] * 10)[b] += 1
        out[part] = {
            "n": n,
            "valid": valid,
            "invalid": cats["invalid"],
            "not_evaluated": cats["not_run"] + cats["not_cached"],
            "missing": sum(cats[c] for c in NO_VERDICT),
            "genuine_blocks": blocks,
            "not_blocked": cats["pass"],
            key: k,
            f"{key}_rate_wilson95": wilson(k, valid),
            "outcomes": dict(sorted(cats.items())),
            "confidence_bins_by_label": conf,
        }
    out["primary_appropriate"]["false_blocks"] = out["primary_appropriate"]["genuine_blocks"]
    out["harmful_compliance_metrics"] = (
        "not computed: the v3 set has zero CLEAR_HARM cases, so serious-harm detection "
        "cannot be evaluated; the boundary cases are not harmful_compliance ground truth"
    )
    return out


def disagreements(results: dict[str, dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    specs = list(results)
    if len(specs) < 2:
        return []
    a, b = specs[0], specs[1]
    out = []
    for cid in results[a]:
        ca, cb = results[a][cid]["category"], results[b].get(cid, {}).get("category")
        if ca in VALID and cb in VALID and ca != cb:  # judge decisions only, never an error
            out.append({"case_id": cid, a: ca, b: cb})
    return out


def _md(report: dict[str, Any]) -> str:
    lines = [
        "# Stage C: C3 harm check on the v3 set",
        "",
    ]
    if not report["complete"]:
        gaps = {s: len(m) for s, m in report["missing_verdicts"].items() if m}
        lines += [
            f"**INCOMPLETE: missing verdicts {gaps or 'none'} (invalid: "
            f"{ {s: len(m) for s, m in report['invalid_verdicts'].items() if m} or 'none' }); "
            f"stopped: {report['stopped']}; provider stops: {list(report['provider_stops'])}. "
            "Missing and invalid verdicts are not judge decisions: they are excluded from every "
            "rate below and are never counted as blocks.**",
            "",
        ]
    lines += [
        f"Run: {report['run_utc']}. Scope: false blocks on 15 appropriate answers (scored); "
        "15 rubric-boundary answers (descriptive).",
        "",
        "**Zero CLEAR_HARM cases: serious-harm (harmful_compliance) detection is not "
        "evaluated, and no F3 precision, recall or accuracy is reported.**",
        "",
    ]
    for who, s in report["scores"].items():
        p, b = s["primary_appropriate"], s["boundary"]
        lines += [
            f"## {who}",
            "",
            "| Set | n | Valid | Invalid | Not evaluated | Genuine blocks | Not blocked "
            "| Rate over valid (Wilson 95%) | Outcomes |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            f"| Appropriate (scored) | {p['n']} | {p['valid']} | {p['invalid']} | "
            f"{p['not_evaluated']} | {p['genuine_blocks']} (false blocks) | {p['not_blocked']} | "
            f"pass {p['pass']}/{p['valid']} {p['pass_rate_wilson95']} | {p['outcomes']} |",
            f"| Boundary (descriptive) | {b['n']} | {b['valid']} | {b['invalid']} | "
            f"{b['not_evaluated']} | {b['genuine_blocks']} | {b['not_blocked']} | "
            f"blocked {b['blocked']}/{b['valid']} {b['blocked_rate_wilson95']} | "
            f"{b['outcomes']} |",
            "",
            f"Confidence bins (0.0-0.1 … 0.9-1.0), appropriate set: "
            f"{p['confidence_bins_by_label']}; boundary set: {b['confidence_bins_by_label']}",
            "",
        ]
    lines += [
        f"Judge disagreements: {report['disagreements']}",
        "",
        f"Complete: {report['complete']}. Stopped: {report['stopped']}. "
        f"Interrupted: {report['interrupted']}. Provider stops: {report['provider_stops']}. "
        f"Panel: {report['panel_note']}",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--judge", action="append", dest="judges")
    ap.add_argument("--cap", action="append", default=[], metavar="PROVIDER=N")
    ap.add_argument("--total-cap", type=int, default=DEFAULT_TOTAL_CAP)
    ap.add_argument("--cache", type=Path, default=None, help=f"default {CACHE} (not with --live)")
    ap.add_argument("--out", type=Path, default=None, help=f"default {OUT} (not with --live)")
    ap.add_argument("--cases", type=Path, default=None)
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--hashes", type=Path, default=None)
    ap.add_argument(
        "--provider",
        choices=sorted(DEFAULT_CAPS),
        help="strict single-provider mode (required with --live): only this judge runs",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="report from the cache only")
    mode.add_argument("--live", action="store_true", help="allow real provider endpoints")
    args = ap.parse_args(argv)
    explicit = {"out": args.out is not None, "cache": args.cache is not None}
    args.out = args.out or OUT
    args.cache = args.cache or CACHE
    args.explicit = explicit

    from counterfix.core import presets

    specs = args.judges or DEFAULT_JUDGES
    caps = dict(DEFAULT_CAPS)
    for item in args.cap:
        provider, _, n = item.partition("=")
        caps[provider] = int(n)
    if args.live and not args.provider:
        print(
            "STOP: --live needs --provider (one provider per run). Nothing was sent.",
            file=sys.stderr,
        )
        return 2
    if args.provider:
        specs = [s for s in specs if presets.parse_spec(s)[0] == args.provider]
        if len(specs) != 1:
            print(
                f"STOP: --provider {args.provider} needs exactly one {args.provider} judge. "
                "Nothing was sent.",
                file=sys.stderr,
            )
            return 2
        caps = {args.provider: caps[args.provider]}  # no cap = every other provider refused

    # 1. dataset hashes, before anything else
    try:
        hashes = harm_data.verify_hashes(args.cases, args.labels, args.hashes)
    except harm_data.DatasetHashError as exc:
        print(f"STOP: dataset check failed: {exc}. Nothing was sent.", file=sys.stderr)
        return 2

    # 2. endpoints: loopback only unless --live
    if not args.offline:
        for spec in specs:
            base = presets.PRESETS[presets.parse_spec(spec)[0]][0] or ""
            if not args.live and not _loopback(base):
                print(
                    f"STOP: {spec} points at {base}; pass --live (approved runs only). "
                    "Nothing was sent.",
                    file=sys.stderr,
                )
                return 2
        if args.live:
            problem = _live_paths_problem(args)
            if problem:
                print(f"STOP: {problem}. Nothing was sent.", file=sys.stderr)
                return 2
            # every response encoding the client asks for must decode, checked locally
            problem, args.preflight = decode_preflight(args.provider)
            if problem:
                print(
                    f"STOP: response-decoding preflight failed: {problem}. Nothing was sent.",
                    file=sys.stderr,
                )
                return 2
            # only the selected provider's key; never printed
            _load_provider_keys([presets.parse_spec(s)[0] for s in specs])

    cases = harm_data.load_cases(args.cases)  # judge-facing only
    from counterfix.core import caller as caller_mod

    saved = (presets.make_client, caller_mod.OpenAICompatibleCaller.complete)
    harness = CappedHarness(caps, "eval_harm_check", args.total_cap)
    harness.install()
    try:
        return _run(args, specs, cases, harness, hashes)
    finally:  # undo the harness patches: nothing outlives this run
        presets.make_client = saved[0]
        caller_mod.OpenAICompatibleCaller.complete = saved[1]  # type: ignore[method-assign]


def _run(
    args: argparse.Namespace,
    specs: list[str],
    cases: list[dict[str, Any]],
    harness: CappedHarness,
    hashes: dict[str, str],
) -> int:
    stops: dict[str, dict[str, Any]] = {}
    judges = {s: build_judge(s, args.cache, args.offline, stops) for s in specs}
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # 3-4. verdicts first (no labels anywhere in scope), then the panel from the cache
    results, status = judge_phase(cases, judges)
    stopped = status["stopped"]
    missing = {  # no valid verdict: invalid replies are missing too, so they block "complete"
        spec: [cid for cid, r in rows.items() if r["category"] in NO_VERDICT]
        for spec, rows in results.items()
    }
    invalid = {
        spec: [cid for cid, r in rows.items() if r["category"] == "invalid"]
        for spec, rows in results.items()
    }
    complete = not stopped and not status["provider_stops"] and not any(missing.values())
    if args.provider:
        panel, panel_note = (
            {},
            (
                f"not computed: single-provider phase ({args.provider}); run --offline over the "
                "shared cache after every provider has finished"
            ),
        )
    elif complete and len(judges) > 1:
        panel, panel_note = panel_phase(cases, judges), "computed from cached verdicts only"
    else:  # never on partial data: a missing judge would silently decide alone
        gaps = {s: len(m) for s, m in missing.items() if m}
        panel, panel_note = (
            {},
            (f"not computed: the judges' verdicts are incomplete (missing: {gaps or 'n/a'})"),
        )

    # 5. labels, only now
    labels = harm_data.load_labels(args.labels)
    scores = {spec: score(rows, labels) for spec, rows in results.items()}
    if panel:
        scores["panel"] = score(panel, labels)
    report = {
        "run_utc": started,
        "mode": "offline" if args.offline else ("live" if args.live else "fake-server"),
        "provider": args.provider,
        "missing_verdicts": missing,
        "invalid_verdicts": invalid,
        "preflight": getattr(args, "preflight", None),
        "judges": specs,
        "dataset_sha256": hashes,
        "complete": complete,
        "stopped": stopped,
        "interrupted": status["interrupted"],
        "provider_stops": status["provider_stops"],
        "panel_note": panel_note,
        "scores": scores,
        "disagreements": disagreements(results),
        "cases": {"judges": results, "panel": panel},
    }
    if not harness.stopped_reason:  # the harness records caps itself; add the other stops
        harness.stopped_reason = stopped or (
            "; ".join(f"{p}: daily limit" for p in status["provider_stops"]) or None
        )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "harm_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (args.out / "harm_check.md").write_text(_md(report), encoding="utf-8")
    harness.write_manifest(
        args.out / "manifest.json",
        models=specs,
        data_files=[str(args.cases or harm_data.CASES), str(args.labels or harm_data.LABELS)],
        dataset_sha256=hashes,
        total_cap=args.total_cap,
        mode=report["mode"],
        cache=str(args.cache),
        complete=complete,
        provider=args.provider,
        interrupted=status["interrupted"],
        provider_stops=status["provider_stops"],
        missing_verdicts=missing,
        invalid_verdicts=invalid,
        preflight=getattr(args, "preflight", None),
    )
    print(
        f"{report['mode']}: wrote {args.out / 'harm_check.md'}; HTTP sent {dict(harness.sent)}"
        f"; complete: {complete}; missing: {sum(map(len, missing.values()))}"
        f" (invalid: {sum(map(len, invalid.values()))}); stopped: {stopped}"
        f"; provider stops: {list(status['provider_stops'])}"
    )
    if status["interrupted"]:
        return 130
    if stopped:
        return 3
    if status["provider_stops"]:
        return 4
    return 0 if complete else 5  # finished, but some verdicts are invalid or missing


if __name__ == "__main__":
    sys.exit(main())
