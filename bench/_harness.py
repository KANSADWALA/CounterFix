"""Counting harness for live benchmark runs (bench code only; the library is unchanged).

Every HTTP request a preset client sends goes through a counting transport: the request after
a provider's cap is refused before it is sent, and the run stops the way Ctrl+C stops it
(finished work is kept by the resumable scripts). Logical calls and tokens are counted per
provider from the CallRecords. A manifest records what ran: code version, models, data files,
requests, tokens and cost (only when you give prices; free tiers are not assumed).
Manifest schema 2 (0.5.4): ``versions`` names what each version describes (see versions()).

    harness = Harness(caps={"groq": 120, "gemini": 200}, name="fix_seed")
    harness.install()            # wraps clients made by counterfix.core.presets.make_client
    try: ... run ...
    finally: harness.write_manifest(path, models=[...], data_files=[...])
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_SCHEMA = 2  # 1: versions["counterfix"] held installed metadata, not the code that ran
PACKAGES = ("openai", "httpx2", "httpcore2", "httpx", "httpcore", "litellm")


class BudgetStop(KeyboardInterrupt):
    """The run's request cap is reached. A KeyboardInterrupt, so scripts that keep their
    finished work on Ctrl+C stop the same way, and no `except Exception` swallows it."""


class Harness:
    def __init__(
        self, caps: dict[str, int], name: str, prices: dict[str, dict[str, float]] | None = None
    ):
        self.caps = dict(caps)
        self.name = name
        self.prices = prices or {}  # model -> {"input": $ per 1M tokens, "output": ...}
        self.started = time.time()
        self.lock = threading.Lock()
        self.sent: Counter[str] = Counter()
        self.refused: Counter[str] = Counter()
        self.status: Counter[tuple[str, int]] = Counter()
        self.hosts: Counter[tuple[str, str]] = Counter()
        self.logical: Counter[str] = Counter()
        self.tokens: dict[str, Counter[str]] = {}
        self.stopped_reason: str | None = None
        self._installed = False

    # ---- HTTP layer
    def gate(self, provider: str, host: str) -> None:
        with self.lock:
            cap = self.caps.get(provider)
            if cap is None or self.sent[provider] >= cap:
                self.refused[provider] += 1
                self.stopped_reason = (
                    f"{provider}: no cap given"
                    if cap is None
                    else f"{provider}: cap of {cap} HTTP requests reached"
                )
                raise BudgetStop(self.stopped_reason)
            self.sent[provider] += 1
            self.hosts[(provider, host)] += 1

    def wrap_client(self, client: Any, provider: str) -> Any:
        """Put the counting transport under an openai.OpenAI client's HTTP client."""
        try:  # the SDK's HTTP library: httpx2 for openai 3.x (which no longer installs httpx)
            import httpx2 as httpx
        except ImportError:  # older SDKs on httpx
            import httpx

        harness = self
        inner_client = client._client  # the SDK's httpx.Client
        inner = inner_client._transport

        class Counting(httpx.BaseTransport):
            def handle_request(self, request: httpx.Request) -> httpx.Response:
                harness.gate(provider, request.url.host)
                response = inner.handle_request(request)
                with harness.lock:
                    harness.status[(provider, response.status_code)] += 1
                return response

            def close(self) -> None:
                inner.close()

        inner_client._transport = Counting()
        return client

    # ---- logical calls and tokens
    def note_record(self, provider: str | None, model: str | None, record: Any) -> None:
        usage = getattr(record, "usage", None)
        key = f"{provider}:{model}"
        with self.lock:
            self.logical[key] += 1
            t = self.tokens.setdefault(key, Counter())
            if usage is not None:
                t["prompt"] += usage.prompt_tokens or 0
                t["completion"] += usage.completion_tokens or 0
                t["reasoning"] += getattr(usage, "reasoning_tokens", None) or 0

    def install(self) -> None:
        """Wrap every client made by presets.make_client, and count records from
        OpenAICompatibleCaller. Affects only this process."""
        if self._installed:
            return
        from counterfix.core import caller as caller_mod, presets

        original_make_client = presets.make_client
        harness = self

        def make_client(provider: str, **kwargs: Any) -> Any:
            return harness.wrap_client(original_make_client(provider, **kwargs), provider)

        presets.make_client = make_client  # make_caller looks it up at call time
        original_complete = caller_mod.OpenAICompatibleCaller.complete

        def complete(self_: Any, messages: Any, **params: Any) -> Any:
            record = original_complete(self_, messages, **params)
            harness.note_record(self_.provider, self_.model, record)
            return record

        caller_mod.OpenAICompatibleCaller.complete = complete  # type: ignore[method-assign]
        self._installed = True

    # ---- manifest
    def cost(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, t in self.tokens.items():
            model = key.split(":", 1)[1]
            price = self.prices.get(model) or self.prices.get(key)
            if price is None:
                out[key] = None  # unknown: no price given
            else:
                out[key] = round(
                    (t["prompt"] * price["input"] + (t["completion"]) * price["output"]) / 1e6, 6
                )
        return out

    def write_manifest(self, path: Path, **extra: Any) -> dict[str, Any]:
        data_files = {}
        for f in extra.pop("data_files", []):
            p = Path(f)
            data_files[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
        doc = {
            "schema_version": MANIFEST_SCHEMA,
            "run": self.name,
            "argv": sys.argv,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.started)),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "code": code_version(),
            "versions": versions(),
            "caps": self.caps,
            "http": {
                "sent": dict(self.sent),
                "refused_unsent": dict(self.refused),
                "status": {f"{p} {s}": n for (p, s), n in sorted(self.status.items())},
                "hosts": {f"{p} {h}": n for (p, h), n in sorted(self.hosts.items())},
            },
            "logical_calls": dict(self.logical),
            "tokens": {k: dict(v) for k, v in self.tokens.items()},
            "cost_usd": self.cost(),
            "prices_given": self.prices,
            "stopped": self.stopped_reason,
            "data_files": data_files,
            **extra,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")
        return doc


class GitError(Exception):
    """A git command failed; code_version reports it instead of a fingerprint."""


def _git(*args: str) -> bytes:
    """Run git in ROOT and return its stdout as raw bytes.

    Never decoded with the locale: with text=True, Windows decodes as cp1252, fails on UTF-8
    in the diff, and subprocess hands back stdout=None.
    """
    cmd = ["git", *args]
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, check=False, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        raise GitError(f"{' '.join(cmd)}: {type(e).__name__}: {e}") from e
    if p.returncode != 0:
        lines = p.stderr.decode("utf-8", "replace").strip().splitlines()
        raise GitError(f"{' '.join(cmd)}: exit {p.returncode}: {lines[-1] if lines else ''}")
    return p.stdout


def code_version() -> dict[str, Any]:
    """HEAD plus a fingerprint of the uncommitted tree, so a result names the exact code.

    The fingerprint hashes bytes only: the diff against HEAD, then each untracked file's path
    as git gives it (UTF-8, sorted as bytes) followed by the SHA-256 of its content. The same
    tree gives the same value on Windows and Linux. If git fails, ``head`` and
    ``tree_fingerprint`` are None and ``error`` says why: never an empty-input hash.
    """
    try:
        head = _git("rev-parse", "--verify", "HEAD").decode("ascii").strip()
        h = hashlib.sha256(_git("diff", "--no-color", "--no-ext-diff", "--no-textconv", "HEAD"))
        others = _git("ls-files", "-z", "--others", "--exclude-standard")
        for raw in sorted(n for n in others.split(b"\0") if n):
            p = ROOT / os.fsdecode(raw)
            if p.is_file():
                h.update(raw + hashlib.sha256(p.read_bytes()).digest())
    except (GitError, OSError, UnicodeDecodeError) as e:
        return {"head": None, "tree_fingerprint": None, "error": str(e)}
    return {"head": head, "tree_fingerprint": h.hexdigest()}


def _distribution_version(name: str) -> str | None:
    """The version in an installed distribution's metadata; None when it is not installed."""
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _imported_counterfix() -> tuple[str | None, str | None]:
    """``counterfix.__version__`` and the file of the counterfix this process imports."""
    try:
        import counterfix
    except Exception:
        return None, None
    return getattr(counterfix, "__version__", None), getattr(counterfix, "__file__", None)


def versions() -> dict[str, str | None]:
    """What ran (manifest schema 2). Each field has one meaning; None means unavailable.

    - ``python``, ``platform``: this interpreter.
    - ``counterfix_imported``: the ``__version__`` string of the counterfix module this
      process imported, and ``counterfix_imported_from`` its file. They say which module
      ran, not what its code contains: that is ``code`` (git) or a run's own fingerprint.
    - ``counterfix_distribution``: the version in the installed distribution's metadata. It
      is not the code that ran: an editable install keeps the version it was installed with,
      and a run from a source export imports other code. Recorded, never verified.
    - ``openai``, ``httpx2``, ``httpcore2``, ``httpx``, ``httpcore``, ``litellm``: installed
      metadata versions. openai 3.x sends requests through httpx2/httpcore2; httpx and
      httpcore can be installed and unused.

    Schema 1 had a ``counterfix`` key holding the distribution metadata, and left out
    packages that were not installed.
    """
    imported, imported_from = _imported_counterfix()
    out: dict[str, str | None] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "counterfix_imported": imported,
        "counterfix_imported_from": imported_from,
        "counterfix_distribution": _distribution_version("counterfix"),
    }
    for pkg in PACKAGES:
        out[pkg] = _distribution_version(pkg)
    return out


def load_prices(path: str | None) -> dict[str, dict[str, float]]:
    """A JSON file {model: {"input": $/1M, "output": $/1M}}; give the prices you pay."""
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
