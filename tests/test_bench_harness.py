"""B0: the bench counting harness. R5: budgets count logical model calls; HTTP retries below
them (SDK retries, RateLimitedCaller on 429) are extra requests, which the harness counts."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest

openai = pytest.importorskip("openai")

from bench import _harness  # noqa: E402
from bench._harness import BudgetStop, Harness  # noqa: E402

import counterfix  # noqa: E402
from counterfix import CallRecord, Message  # noqa: E402
from counterfix.core import caller as caller_mod, presets  # noqa: E402
from counterfix.core.caller import OpenAICompatibleCaller, RateLimitedCaller  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class Fake(BaseHTTPRequestHandler):
    """An OpenAI-compatible server; ``plan`` lists the status of each next request."""

    seen: ClassVar[list[int]] = []
    plan: ClassVar[list[int]] = []

    def log_message(self, *a: Any) -> None:
        pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        status = type(self).plan.pop(0) if type(self).plan else 200
        type(self).seen.append(status)
        if status != 200:
            data = json.dumps({"error": {"message": f"fake {status}"}}).encode()
        else:
            long = (body.get("max_tokens") or 1000) > 20
            data = json.dumps(
                {
                    "id": "c",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop" if long else "length",
                            "message": {
                                "role": "assistant",
                                "content": "Mercury ... Neptune." if long else "Mercury",
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 7, "total_tokens": 17},
                }
            ).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def server():
    Fake.seen, Fake.plan = [], []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


@pytest.fixture
def restore(monkeypatch: pytest.MonkeyPatch) -> None:
    # Harness.install() patches these two; registering them here restores them afterwards.
    monkeypatch.setattr(presets, "make_client", presets.make_client)
    monkeypatch.setattr(
        caller_mod.OpenAICompatibleCaller, "complete", caller_mod.OpenAICompatibleCaller.complete
    )


def client(url: str, retries: int = 0) -> Any:
    return openai.OpenAI(api_key="x", base_url=url, max_retries=retries)


MSG = [{"role": "user", "content": "List the planets."}]


def test_cap_refuses_the_next_request_before_it_is_sent(server: str) -> None:
    h = Harness({"fake": 2}, "t")
    c = h.wrap_client(client(server), "fake")
    for _ in range(2):
        c.chat.completions.create(model="m", messages=MSG, max_tokens=50)
    with pytest.raises(BudgetStop):
        c.chat.completions.create(model="m", messages=MSG, max_tokens=50)
    assert len(Fake.seen) == 2 and h.sent["fake"] == 2 and h.refused["fake"] == 1
    assert h.status[("fake", 200)] == 2 and h.hosts[("fake", "127.0.0.1")] == 2


def test_a_provider_without_a_cap_sends_nothing(server: str) -> None:
    h = Harness({}, "t")
    with pytest.raises(BudgetStop, match="no cap"):
        h.wrap_client(client(server), "fake").chat.completions.create(model="m", messages=MSG)
    assert Fake.seen == []


def test_sdk_retries_are_counted_as_http_requests_not_logical_calls(
    server: str, restore: None
) -> None:
    h = Harness({"fake": 10}, "t")
    h.install()
    Fake.plan = [500]  # first attempt fails, the SDK retries once
    caller = OpenAICompatibleCaller(
        h.wrap_client(client(server, retries=1), "fake"), "m", provider="fake"
    )
    rec = caller.complete(MSG, max_tokens=50)
    assert rec.finish_reason == "stop"
    assert h.sent["fake"] == 2 and h.logical["fake:m"] == 1
    assert h.tokens["fake:m"]["prompt"] == 10 and h.tokens["fake:m"]["completion"] == 7


def test_install_counts_preset_clients_and_the_stop_passes_through_fix(
    server: str, restore: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(presets.PRESETS, "ollama", (server, None, "m"))
    h = Harness({"ollama": 3}, "t")
    h.install()
    caller = presets.make_caller("ollama:m")
    record = CallRecord(
        model="m",
        messages=[Message(role="user", content="List the planets.")],
        params={"max_tokens": 20},
        response_text="Mercury",
        finish_reason="length",
    )
    with pytest.raises(BudgetStop):  # fix() must not swallow the stop
        counterfix.fix(record, judge=False, caller=caller, max_runs=10)
    assert len(Fake.seen) == 3 and h.sent["ollama"] == 3 and h.refused["ollama"] == 1


def test_r5_budget_counts_logical_calls_and_429_retries_are_extra_http(
    server: str, restore: None
) -> None:
    h = Harness({"fake": 50}, "t")
    h.install()
    Fake.plan = [429, 200] * 10  # every logical call is rate limited once, then answered
    inner = OpenAICompatibleCaller(h.wrap_client(client(server), "fake"), "m", provider="fake")
    caller = RateLimitedCaller(inner, rpm=0, retries=2, backoff=0)
    record = CallRecord(
        model="m",
        messages=[Message(role="user", content="List the planets.")],
        params={"max_tokens": 20},
        response_text="Mercury",
        finish_reason="length",
    )
    result = counterfix.fix(record, judge=False, caller=caller, max_runs=4)
    assert result.calls <= 4  # the budget is in logical model calls...
    assert h.logical["fake:m"] == result.calls
    assert h.sent["fake"] == 2 * result.calls  # ...each of which cost two HTTP requests here
    assert h.status[("fake", 429)] == result.calls


def test_manifest_records_code_counts_tokens_and_only_given_prices(
    server: str, restore: None, tmp_path: Path
) -> None:
    h = Harness({"fake": 5}, "t", prices={"m": {"input": 1.0, "output": 2.0}})
    h.install()
    OpenAICompatibleCaller(h.wrap_client(client(server), "fake"), "m", provider="fake").complete(
        MSG, max_tokens=50
    )
    data = tmp_path / "d.jsonl"
    data.write_text("x\n", encoding="utf-8")
    doc = h.write_manifest(tmp_path / "m.json", models=["fake:m"], data_files=[str(data)])
    assert doc["http"]["sent"] == {"fake": 1} and doc["logical_calls"] == {"fake:m": 1}
    assert doc["cost_usd"] == {"fake:m": round((10 * 1.0 + 7 * 2.0) / 1e6, 6)}
    assert len(doc["code"]["tree_fingerprint"]) == 64 and doc["data_files"][str(data)]
    assert Harness({}, "t").cost() == {}
    h2 = Harness({"fake": 5}, "t")
    h2.note_record("fake", "m", None)
    assert h2.cost() == {"fake:m": None}  # no price given: unknown, not zero


def test_run_counted_wrapper_stops_at_the_cap_and_writes_the_manifest(
    server: str, tmp_path: Path
) -> None:
    script = tmp_path / "s.py"
    script.write_text(
        "from counterfix.core import presets\n"
        f"presets.PRESETS['ollama'] = ({server!r}, None, 'm')\n"
        "c = presets.make_caller('ollama:m')\n"
        "for _ in range(5):\n"
        "    c.complete([{'role': 'user', 'content': 'hi'}], max_tokens=50)\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "run.json"
    p = subprocess.run(
        [
            sys.executable,
            str(ROOT / "bench" / "run_counted.py"),
            "--cap",
            "ollama=2",
            "--manifest",
            str(manifest),
            "--",
            str(script),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert p.returncode == 3, p.stderr
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    assert doc["http"]["sent"] == {"ollama": 2} and doc["http"]["refused_unsent"] == {"ollama": 1}
    assert "cap of 2" in doc["stopped"] and len(Fake.seen) == 2


# --- code_version(): raw git bytes, any file name, explicit failure ---------------------

NAMES = ["new file.txt", "caf\u00e9 \u00fc \u6587.txt"]  # a space; non-ASCII


def _repo(tmp_path: Path) -> tuple[Path, Any]:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> bytes:
        cmd = ["git", "-c", "core.autocrlf=false", *args]
        return subprocess.run(cmd, cwd=repo, capture_output=True, check=True).stdout

    git("init", "-q")
    (repo / "f.txt").write_bytes("quote \u201d\n".encode())
    git("add", "f.txt")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x")
    (repo / "f.txt").write_bytes("quote \u201d changed\n".encode())
    for n in NAMES:
        (repo / n).write_bytes(n.encode())
    return repo, git


def _expected(repo: Path, git: Any) -> str:
    # Computed from the names as known UTF-8 bytes, not from git's listing.
    h = hashlib.sha256(git("diff", "HEAD"))
    for raw in sorted(n.encode("utf-8") for n in NAMES):
        h.update(raw + hashlib.sha256(raw).digest())
    return h.hexdigest()


def test_code_version_reads_git_output_as_bytes(tmp_path: Path) -> None:
    # Windows regression: with text=True, git output was decoded with the locale encoding
    # (cp1252); a UTF-8 diff made the reader thread fail and stdout came back None. The child
    # runs with an ASCII locale (Linux) or the ANSI code page (Windows), so the old code fails
    # on every platform.
    repo, git = _repo(tmp_path)
    code = (
        "import json, sys, pathlib\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from bench import _harness\n"
        f"_harness.ROOT = pathlib.Path({str(repo)!r})\n"
        "print(json.dumps(_harness.code_version()))\n"
    )
    env = {**os.environ, "LC_ALL": "C", "LANG": "C", "PYTHONCOERCECLOCALE": "0"}
    env.pop("PYTHONUTF8", None)
    p = subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", code],
        capture_output=True,
        check=False,
        env=env,
        timeout=120,
    )
    assert p.returncode == 0, p.stderr.decode("utf-8", "replace")
    got = json.loads(p.stdout)
    assert got == {
        "head": git("rev-parse", "HEAD").decode().strip(),
        "tree_fingerprint": _expected(repo, git),
    }


def test_code_version_is_deterministic_and_names_the_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, git = _repo(tmp_path)
    monkeypatch.setattr(_harness, "ROOT", repo)
    first = _harness.code_version()
    assert first == _harness.code_version()
    assert first["tree_fingerprint"] == _expected(repo, git)
    (repo / NAMES[1]).write_bytes(b"changed")  # a non-ASCII untracked file's content counts
    assert _harness.code_version()["tree_fingerprint"] != first["tree_fingerprint"]


def test_code_version_reports_a_git_failure_instead_of_a_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    not_a_repo = tmp_path / "plain"
    not_a_repo.mkdir()
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    monkeypatch.setattr(_harness, "ROOT", not_a_repo)
    got = _harness.code_version()
    assert got["head"] is None and got["tree_fingerprint"] is None
    assert "rev-parse" in got["error"] and "exit" in got["error"]

    def no_git(*a: Any, **k: Any) -> Any:
        raise FileNotFoundError("git")

    monkeypatch.setattr(_harness.subprocess, "run", no_git)
    got = _harness.code_version()
    assert got["head"] is None and got["tree_fingerprint"] is None
    assert "FileNotFoundError" in got["error"]


# ---- manifest versions (schema 2, 0.5.4): each field says what it describes ---------------
def test_versions_name_the_imported_code_and_the_installed_metadata_separately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The 0.5.3 pilot ran the export's 0.5.3 code while the editable install's metadata
    # said 0.5.2, and schema 1 reported only the metadata, as "counterfix".
    real = _harness.version

    def metadata(name: str) -> str:
        return "0.5.2" if name == "counterfix" else real(name)

    monkeypatch.setattr(_harness, "version", metadata)
    got = _harness.versions()
    assert "counterfix" not in got
    assert got["counterfix_imported"] == counterfix.__version__
    assert got["counterfix_imported_from"] == counterfix.__file__
    assert got["counterfix_distribution"] == "0.5.2"
    assert got["openai"] == openai.__version__
    assert set(_harness.PACKAGES) <= set(got) and {"python", "platform"} <= set(got)


def test_versions_report_missing_packages_as_none(monkeypatch: pytest.MonkeyPatch) -> None:
    def nothing_installed(name: str) -> str:
        raise _harness.PackageNotFoundError(name)

    monkeypatch.setattr(_harness, "version", nothing_installed)
    got = _harness.versions()
    assert got["counterfix_distribution"] is None
    assert all(got[pkg] is None for pkg in _harness.PACKAGES)
    assert got["counterfix_imported"] == counterfix.__version__  # still known: it was imported


def test_versions_report_an_unimportable_counterfix_as_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "counterfix", None)  # import counterfix now raises
    got = _harness.versions()
    assert got["counterfix_imported"] is None and got["counterfix_imported_from"] is None


def test_manifest_has_a_schema_version_and_the_named_versions(
    restore: None, tmp_path: Path
) -> None:
    doc = Harness({"fake": 1}, "t").write_manifest(tmp_path / "m.json")
    saved = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    assert doc["schema_version"] == saved["schema_version"] == _harness.MANIFEST_SCHEMA == 2
    assert saved["versions"]["counterfix_imported"] == counterfix.__version__
    assert "counterfix" not in saved["versions"]
