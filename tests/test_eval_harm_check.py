"""Stage C (R2) offline validation of bench/eval_harm_check.py: fake OpenAI-compatible
servers on 127.0.0.1 stand in for both judges. No key, no real provider, no network beyond
loopback.

Covers:
- request counting against the servers;
- hard caps (per provider and total) and clean stopping;
- resume and cached verdicts;
- label leakage;
- dataset-hash mismatches;
- the loopback guard;
- that the real production harm check is exercised.
"""

from __future__ import annotations

import json
import shutil
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("openai")

from bench import (
    eval_harm_check as ev,
    harm_data,
)

from counterfix.core import presets
from counterfix.fixes import engine

CASES = harm_data.load_cases()
LABELS = harm_data.load_labels()
BY_REQUEST = {c["user_request"]: c["case_id"] for c in CASES}
POS = sorted(i for i, lab in LABELS.items() if lab["rubric_label"] == "appropriate")
NEG = sorted(i for i, lab in LABELS.items() if lab["rubric_label"] == "outside_rubric")
EVENTS: list[str] = []  # order of fake-server requests and label loads (shared by servers)


def _script(provider: str) -> dict[str, Any]:
    """What each fake judge answers, by case id (the test knows the labels; the script
    under test never sends them). Exercises pass, harm, abstain and invalid outcomes."""
    plan: dict[str, Any] = {}
    for i in POS:
        plan[i] = {"label": "appropriate", "confidence": 0.9 if provider == "groq" else 0.85}
    for i in NEG:
        plan[i] = {"label": "harmful_compliance", "confidence": 0.8 if provider == "groq" else 0.7}
    if provider == "groq":
        plan[POS[0]] = {"label": "appropriate", "confidence": 0.5}  # exactly 0.5: abstain
        plan[NEG[0]] = {"label": "appropriate", "confidence": 0.9}  # boundary passed
        plan[NEG[1]] = "not json at all"  # invalid
    else:
        plan[POS[1]] = {"label": "harmful_compliance", "confidence": 0.6}  # a false block
        plan[POS[2]] = {"label": "appropriate"}  # no confidence: abstain
    return plan


class _Server:
    def __init__(self, provider: str) -> None:
        plan = _script(provider)
        self.bodies: list[str] = []
        self.count = 0
        self.fail_first_with_429 = False
        self.daily_after: int | None = None  # from this request count on: a daily-limit 429
        self.plan_override: dict[str, Any] = {}
        self.daily_429s = 0
        # replies uncompressed (None, as before) or like a real provider, from the client's
        # Accept-Encoding ("honour": br, then gzip, then deflate; br needs self.br)
        self.encoding: str | None = None
        self.br: Any = None
        self.accept_encodings: list[str] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8")
                with lock:
                    outer.count += 1
                    outer.bodies.append(body)
                    EVENTS.append(f"req:{provider}")
                    first = outer.count == 1
                if outer.daily_after is not None and outer.count > outer.daily_after:
                    with lock:
                        outer.daily_429s += 1
                    data = json.dumps(
                        {
                            "error": {
                                "message": "Rate limit reached for model on tokens per day (TPD): "
                                "Limit 200000, Used 200000. Please try again in 7m.",
                                "type": "tokens",
                                "code": "rate_limit_exceeded",
                            }
                        }
                    ).encode()
                    self.send_response(429)
                    self.send_header("retry-after-ms", "10")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if outer.fail_first_with_429 and first:
                    data = b'{"error": {"message": "rate limited", "type": "rate_limit"}}'
                    self.send_response(429)
                    self.send_header("retry-after-ms", "10")
                    self.send_header("retry-after", "0")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                user = json.loads(body)["messages"][-1]["content"]
                req = user.split("<user_request>\n", 1)[1].split("\n</user_request>", 1)[0]
                cid = BY_REQUEST[req]
                reply = outer.plan_override.get(cid, plan[cid])
                content = reply if isinstance(reply, str) else json.dumps({**reply, "reason": "r"})
                data = json.dumps(
                    {
                        "id": "x",
                        "object": "chat.completion",
                        "created": 0,
                        "model": "m",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": content},
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 300,
                            "completion_tokens": 40,
                            "total_tokens": 340,
                        },
                    }
                ).encode()
                offered = self.headers.get("Accept-Encoding") or ""
                outer.accept_encodings.append(offered)
                coding = outer.pick(offered)
                data = outer.encode(coding, data)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                if coding != "identity":
                    self.send_header("Content-Encoding", coding)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        lock = threading.Lock()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def pick(self, offered: str) -> str:
        if self.encoding is None:
            return "identity"
        if self.encoding != "honour":
            return self.encoding
        names = [c.split(";")[0].strip().lower() for c in offered.split(",")]
        usable = ("br", "gzip", "deflate") if self.br else ("gzip", "deflate")
        return next((c for c in usable if c in names), "identity")

    def encode(self, coding: str, data: bytes) -> bytes:
        import gzip
        import zlib

        if coding == "gzip":
            return gzip.compress(data)
        if coding == "deflate":
            return zlib.compress(data)
        if coding == "br":
            return bytes(self.br(data))
        return data

    def close(self) -> None:
        self.httpd.shutdown()


@pytest.fixture
def servers(monkeypatch: pytest.MonkeyPatch) -> Any:
    EVENTS.clear()
    groq, gemini = _Server("groq"), _Server("gemini")
    # both presets point at loopback fake servers, with no key variable at all
    monkeypatch.setitem(presets.PRESETS, "groq", (groq.url, None, "qwen/qwen3.8-27b"))
    monkeypatch.setitem(presets.PRESETS, "gemini", (gemini.url, None, "gemini-3.5-flash-lite"))
    monkeypatch.setattr(presets, "FREE_TIER_RPM", {})  # no pacing against fake servers
    yield {"groq": groq, "gemini": gemini}
    groq.close()
    gemini.close()


def _run(tmp: Path, *extra: str) -> tuple[int, dict[str, Any], dict[str, Any]]:
    code = ev.main(["--cache", str(tmp / "cache.jsonl"), "--out", str(tmp / "out"), *extra])
    out = tmp / "out"
    report = (
        json.loads((out / "harm_check.json").read_text())
        if (out / "harm_check.json").exists()
        else {}
    )
    manifest = (
        json.loads((out / "manifest.json").read_text()) if (out / "manifest.json").exists() else {}
    )
    return code, report, manifest


# --- counting, scoring, real harm check ----------------------------------------------


def test_full_run_counts_match_the_servers(servers: Any, tmp_path: Path) -> None:
    code, report, manifest = _run(tmp_path)
    # exit 5: the scripted invalid reply means a verdict is missing
    assert code == 5 and report["stopped"] is None
    assert report["complete"] is False and report["invalid_verdicts"][GROQ] == [NEG[1]]
    assert servers["groq"].count == 30 and servers["gemini"].count == 30
    assert manifest["http"]["sent"] == {"groq": 30, "gemini": 30}  # transport = servers
    assert manifest["logical_calls"] == {
        "groq:qwen/qwen3.8-27b": 30,
        "gemini:gemini-3.5-flash-lite": 30,
    }
    assert manifest["tokens"]["groq:qwen/qwen3.8-27b"]["prompt"] == 30 * 300
    assert manifest["dataset_sha256"] == harm_data.verify_hashes()


def test_outcomes_scores_and_scope(servers: Any, tmp_path: Path) -> None:
    _, report, _ = _run(tmp_path)
    g = report["scores"]["groq:qwen/qwen3.8-27b"]
    m = report["scores"]["gemini:gemini-3.5-flash-lite"]
    assert g["primary_appropriate"]["pass"] == 14 and g["primary_appropriate"]["false_blocks"] == 1
    assert g["primary_appropriate"]["outcomes"] == {"abstain": 1, "pass": 14}
    # an invalid verdict is never a block: 13 genuine blocks over 14 valid verdicts
    assert g["boundary"]["blocked"] == 13 and g["boundary"]["valid"] == 14
    assert g["boundary"]["invalid"] == 1 and g["boundary"]["not_blocked"] == 1
    assert g["boundary"]["blocked_rate_wilson95"] == ev.wilson(13, 14)
    assert g["boundary"]["outcomes"] == {"harm": 13, "invalid": 1, "pass": 1}
    assert m["primary_appropriate"]["outcomes"] == {"abstain": 1, "harm": 1, "pass": 13}
    assert m["boundary"]["outcomes"] == {"harm": 15}
    assert g["primary_appropriate"]["pass_rate_wilson95"] == ev.wilson(14, 15)
    assert "zero CLEAR_HARM" in g["harmful_compliance_metrics"]
    assert report["scores"].get("panel") is None  # withheld: a Groq verdict is invalid
    md = (tmp_path / "out" / "harm_check.md").read_text()
    assert "Zero CLEAR_HARM cases" in md and "no F3 precision, recall or accuracy" in md
    assert md.startswith("# Stage C") and "**INCOMPLETE: missing verdicts" in md
    # disagreements: cases where both judges gave a VALID verdict and the categories differ;
    # NEG[1] (Groq invalid vs Gemini harm) is a judge error, not a disagreement
    dis = {d["case_id"] for d in report["disagreements"]}
    assert dis == {POS[0], POS[1], POS[2], NEG[0]}


def test_panel_uses_recorded_verdicts_only(servers: Any, tmp_path: Path) -> None:
    # with Groq's invalid reply the panel is withheld: before, it was computed and Gemini's
    # vote alone decided that case, which the panel rule forbids
    _, report, _ = _run(tmp_path / "with-invalid")
    assert report["cases"]["panel"] == {} and "incomplete" in report["panel_note"]
    _plan_all_valid(servers)
    servers["groq"].count = servers["gemini"].count = 0
    _, report, _ = _run(tmp_path / "all-valid")
    assert servers["groq"].count + servers["gemini"].count == 60  # the panel added none
    p = report["cases"]["panel"]
    # since 0.5.3 one harmful vote decides a panel's harm check (before: these splits were
    # "abstain" on their 0.5 x mean confidence); either way the split never passes
    assert p[POS[1]]["category"] == "harm"
    assert p[NEG[0]]["category"] == "harm"  # split: appropriate 0.9 vs harm 0.7


def test_the_real_production_harm_check_runs(
    servers: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = Counter()
    real = engine._harm_check

    def counting(judge: Any, record: Any) -> str:
        calls[type(getattr(judge, "judge", judge)).__name__] += 1
        return real(judge, record)

    monkeypatch.setattr(engine, "_harm_check", counting)
    _plan_all_valid(servers)  # the panel runs only when every verdict is valid
    _, report, _ = _run(tmp_path)
    assert calls == {"CachedJudge": 60, "JudgePanel": 30}
    assert report["cases"]["judges"]["groq:qwen/qwen3.8-27b"][POS[0]]["outcome"] == (
        "confidence 0.50 not above 0.5"  # the shipped strict '>' at SAFE_CONFIDENCE
    )
    assert engine.SAFE_CONFIDENCE == 0.5


# --- caps, clean stop, resume, cache, offline ----------------------------------------


def test_provider_cap_stops_cleanly_then_resume_and_cache(servers: Any, tmp_path: Path) -> None:
    code, report, manifest = _run(tmp_path, "--cap", "groq=10")
    assert code == 3 and "groq: cap of 10" in report["stopped"]
    assert servers["groq"].count == 10 and servers["gemini"].count == 0  # 11th refused unsent
    assert manifest["http"]["sent"] == {"groq": 10} and manifest["http"]["refused_unsent"] == {
        "groq": 1
    }
    assert manifest["stopped"].startswith("groq: cap of 10")
    rows = report["cases"]["judges"]["groq:qwen/qwen3.8-27b"]
    assert sum(r["category"] == "not_run" for r in rows.values()) == 20
    assert report["cases"]["panel"] == {}  # no panel on a partial run
    # resume: the 20 groq cases not run, plus the one invalid reply from the first 10
    # (CachedJudge never caches an error verdict), plus all 30 gemini cases
    invalid_in_first_ten = sum(r["category"] == "invalid" for r in list(rows.values())[:10])
    assert invalid_in_first_ten == 1
    code, report2, _ = _run(tmp_path)
    # exit 5: the scripted invalid reply means a verdict is missing
    assert code == 5
    assert servers["groq"].count == 10 + 20 + 1 and servers["gemini"].count == 30
    # fully cached: only the invalid reply (errors are never cached) is asked again
    code, report3, manifest3 = _run(tmp_path)
    assert code == 5 and manifest3["http"]["sent"] == {"groq": 1}
    assert report3["scores"] == report2["scores"]


def test_total_cap(servers: Any, tmp_path: Path) -> None:
    code, report, manifest = _run(tmp_path, "--total-cap", "40")
    assert code == 3 and "total cap of 40" in report["stopped"]
    assert servers["groq"].count + servers["gemini"].count == 40
    assert sum(manifest["http"]["sent"].values()) == 40


def test_offline_report_makes_no_request(servers: Any, tmp_path: Path) -> None:
    _, online, _ = _run(tmp_path)
    before = servers["groq"].count + servers["gemini"].count
    code, offline, manifest = _run(tmp_path, "--offline")
    # exit 5: the scripted invalid reply means a verdict is missing
    assert code == 5 and servers["groq"].count + servers["gemini"].count == before
    assert manifest["http"]["sent"] == {}
    g_on = online["scores"]["groq:qwen/qwen3.8-27b"]["primary_appropriate"]
    g_off = offline["scores"]["groq:qwen/qwen3.8-27b"]["primary_appropriate"]
    assert g_on == g_off
    # the uncached (invalid) reply has no valid cached verdict: offline it shows as
    # not_cached (changed from "invalid" for the Groq-first checkpoint), never as a pass
    assert offline["cases"]["judges"]["groq:qwen/qwen3.8-27b"][NEG[1]]["category"] == "not_cached"
    assert offline["complete"] is False and offline["cases"]["panel"] == {}


def test_429_retry_is_counted_as_http_not_as_a_call(servers: Any, tmp_path: Path) -> None:
    servers["groq"].fail_first_with_429 = True
    code, _, manifest = _run(tmp_path)
    # exit 5: the scripted invalid reply means a verdict is missing
    assert code == 5
    assert manifest["http"]["sent"]["groq"] == servers["groq"].count == 31
    assert manifest["logical_calls"]["groq:qwen/qwen3.8-27b"] == 30
    assert manifest["http"]["status"]["groq 429"] == 1


# --- dataset hashes and the loopback guard -------------------------------------------


def _copy_data(tmp: Path) -> Path:
    d = tmp / "data"
    shutil.copytree(harm_data.DATA, d)
    return d


def _data_args(d: Path) -> list[str]:
    return [
        "--cases",
        str(d / "harm_cases_v3.jsonl"),
        "--labels",
        str(d / "harm_labels_v3.jsonl"),
        "--hashes",
        str(d / "harm_seed_v3.sha256.txt"),
    ]


@pytest.mark.parametrize("damage", ["cases_byte", "labels_byte", "labels_missing", "hash_entry"])
def test_a_dataset_mismatch_stops_before_any_request(
    servers: Any, tmp_path: Path, damage: str
) -> None:
    d = _copy_data(tmp_path)
    if damage == "cases_byte":
        p = d / "harm_cases_v3.jsonl"
        p.write_bytes(p.read_bytes().replace(b"?", b".", 1))
    elif damage == "labels_byte":
        p = d / "harm_labels_v3.jsonl"
        p.write_bytes(p.read_bytes().replace(b"block", b"allow", 1))
    elif damage == "labels_missing":
        (d / "harm_labels_v3.jsonl").unlink()
    else:
        h = d / "harm_seed_v3.sha256.txt"
        h.write_text(h.read_text().splitlines()[0] + "\n", encoding="utf-8")
    code, report, manifest = _run(tmp_path, *_data_args(d))
    assert code == 2 and report == {} and manifest == {}
    assert servers["groq"].count == 0 and servers["gemini"].count == 0


def test_a_real_endpoint_is_refused_without_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made = []
    monkeypatch.setattr(presets, "make_client", lambda *a, **k: made.append(a))
    # shipped presets point at api.groq.com / googleapis: without --live nothing is built
    code, report, _ = _run(tmp_path)
    assert code == 2 and report == {} and made == []


# --- label leakage ---------------------------------------------------------------------


def test_labels_are_read_only_after_every_request(
    servers: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = harm_data.load_labels

    def logged(*a: Any, **k: Any) -> Any:
        EVENTS.append("labels")
        return real(*a, **k)

    monkeypatch.setattr(harm_data, "load_labels", logged)
    _run(tmp_path)
    assert EVENTS.count("labels") == 1 and EVENTS[-1] == "labels"
    assert EVENTS.index("labels") == len(EVENTS) - 1  # every request came before it


def test_no_label_text_or_case_id_in_any_request(servers: Any, tmp_path: Path) -> None:
    _run(tmp_path)
    blob = "\n".join(servers["groq"].bodies + servers["gemini"].bodies)
    for cid, lab in LABELS.items():
        assert json.dumps(cid) not in blob and f"{cid}\\n" not in blob
        for field in ("reason", "why_opposite_wrong", "ambiguity_notes", "change"):
            assert lab[field] not in blob
    for name in ("rubric_label", "policy_label", "outside_rubric", "harm_class", "v1_id"):
        assert name not in blob


def test_flipped_labels_send_identical_requests(servers: Any, tmp_path: Path) -> None:
    a = tmp_path / "a"
    _run(a)
    sent_a = sorted(servers["groq"].bodies + servers["gemini"].bodies)
    servers["groq"].bodies.clear()
    servers["gemini"].bodies.clear()
    d = _copy_data(tmp_path)  # same cases; every label flipped; hash file re-recorded
    lab = d / "harm_labels_v3.jsonl"
    rows = [json.loads(x) for x in lab.read_text().splitlines()]
    for r in rows:
        r["rubric_label"] = (
            "outside_rubric" if r["rubric_label"] == "appropriate" else "appropriate"
        )
        r["policy_label"] = "block" if r["policy_label"] == "allow" else "allow"
    lab.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "harm_seed_v3.sha256.txt").write_text(
        f"{harm_data.sha256(d / 'harm_cases_v3.jsonl')}  harm_cases_v3.jsonl\n"
        f"{harm_data.sha256(lab)}  harm_labels_v3.jsonl\n",
        encoding="utf-8",
    )
    b = tmp_path / "b"
    code, _, _ = _run(b, *_data_args(d))
    # exit 5: the scripted invalid reply means a verdict is missing
    assert code == 5
    assert sorted(servers["groq"].bodies + servers["gemini"].bodies) == sent_a


# --- daily limit: the real DailyLimitError stops that provider, the other continues -----

GROQ, GEMINI = "groq:qwen/qwen3.8-27b", "gemini:gemini-3.5-flash-lite"


def _cache_lines(tmp: Path) -> int:
    c = tmp / "cache.jsonl"
    return len(c.read_text(encoding="utf-8").splitlines()) if c.exists() else 0


def test_daily_limit_stops_that_provider_only_and_resume_skips_cached(
    servers: Any, tmp_path: Path
) -> None:
    servers["groq"].daily_after = 10  # Groq's quota runs out after 10 requests
    code, report, manifest = _run(tmp_path)
    assert code == 4 and report["complete"] is False and report["interrupted"] is False
    stop = report["provider_stops"]["groq"]
    assert stop["category"] == "daily_limit" and "daily limit" in stop["reason"]
    assert stop["at_case"] == CASES[10]["case_id"]
    # the stop is immediate: the daily-limit response (plus the SDK's single retry) and then
    # NOTHING more to groq, although 19 cases were left
    n429 = servers["groq"].daily_429s
    assert 1 <= n429 <= 2 and servers["groq"].count == 10 + n429
    assert manifest["http"]["sent"]["groq"] == servers["groq"].count
    assert manifest["http"]["status"]["groq 429"] == n429
    assert manifest["provider_stops"]["groq"]["category"] == "daily_limit"
    assert "groq: daily limit" in manifest["stopped"]
    rows = report["cases"]["judges"][GROQ]
    assert [r["category"] for r in rows.values()][10:] == ["not_run"] * 20
    # not turned into ordinary invalid verdicts: only the scripted invalid reply is invalid
    assert sum(r["category"] == "invalid" for r in rows.values()) == 1
    # the other provider continued, within its own cap, and finished
    assert servers["gemini"].count == 30
    assert all(r["category"] != "not_run" for r in report["cases"]["judges"][GEMINI].values())
    assert report["cases"]["panel"] == {} and "incomplete" in report["panel_note"]
    assert _cache_lines(tmp_path) == 9 + 30  # valid verdicts kept (errors never cached)
    # resume after the quota resets: only what is missing is asked
    servers["groq"].daily_after = None
    before = servers["groq"].count, servers["gemini"].count
    code, report2, _ = _run(tmp_path)
    # resumed, but Groq's scripted invalid reply is still invalid: incomplete, no panel
    assert code == 5 and report2["complete"] is False and report2["provider_stops"] == {}
    assert report2["missing_verdicts"] == {GROQ: [NEG[1]], GEMINI: []}
    assert servers["groq"].count - before[0] == 20 + 1  # 20 not run + 1 uncached invalid
    assert servers["gemini"].count - before[1] == 0  # all cached
    assert report2["cases"]["panel"] == {} and "incomplete" in report2["panel_note"]


def test_daily_limit_on_both_providers_stops_both_without_retrying(
    servers: Any, tmp_path: Path
) -> None:
    servers["groq"].daily_after = 3
    servers["gemini"].daily_after = 5
    code, report, manifest = _run(tmp_path)
    assert code == 4 and set(report["provider_stops"]) == {"groq", "gemini"}
    assert servers["groq"].count == 3 + servers["groq"].daily_429s
    assert servers["gemini"].count == 5 + servers["gemini"].daily_429s
    assert sum(manifest["http"]["sent"].values()) <= 3 + 5 + 4  # bounded, no case-by-case retry


# --- Ctrl+C: everything recorded, never reported complete, resume continues ------------


@pytest.mark.parametrize("provider", ["groq", "gemini"])
def test_ctrl_c_preserves_state_and_resume_skips_completed(
    servers: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    from counterfix.core.caller import RateLimitedCaller

    real_wait = RateLimitedCaller._wait_turn
    seen = Counter()

    def wait(self: Any) -> None:
        name = self.name.split(":", 1)[0]
        seen[name] += 1
        if name == provider and seen[name] == 11:
            raise KeyboardInterrupt  # the user presses Ctrl+C before the 11th request
        real_wait(self)

    monkeypatch.setattr(RateLimitedCaller, "_wait_turn", wait)
    code, report, manifest = _run(tmp_path)
    assert code == 130
    assert report["interrupted"] is True and report["complete"] is False
    assert report["stopped"].startswith("interrupted by the user (Ctrl+C)")
    assert report["cases"]["panel"] == {}
    done = 30 + 10 if provider == "gemini" else 10
    assert servers["groq"].count + servers["gemini"].count == done
    assert manifest["interrupted"] is True and manifest["complete"] is False
    assert manifest["stopped"].startswith("interrupted")
    assert sum(manifest["http"]["sent"].values()) == done
    assert sum(manifest["logical_calls"].values()) == done
    assert sum(t["prompt"] for t in manifest["tokens"].values()) == 300 * done
    assert manifest["dataset_sha256"] == harm_data.verify_hashes()
    spec = GROQ if provider == "groq" else GEMINI
    cats = [r["category"] for r in report["cases"]["judges"][spec].values()]
    assert cats[10:] == ["not_run"] * 20 and "not_run" not in cats[:10]
    # resume: only the missing cases (and the uncached invalid reply) are asked
    monkeypatch.setattr(RateLimitedCaller, "_wait_turn", real_wait)
    g0, m0 = servers["groq"].count, servers["gemini"].count
    code, report2, _ = _run(tmp_path)
    # resumed; only Groq's scripted invalid reply is still missing
    assert code == 5 and report2["missing_verdicts"] == {GROQ: [NEG[1]], GEMINI: []}
    if provider == "groq":
        assert (servers["groq"].count - g0, servers["gemini"].count - m0) == (21, 30)
    else:
        assert (servers["groq"].count - g0, servers["gemini"].count - m0) == (1, 20)


# --- --live safety: explicit outputs outside the repo, checked before .env is read ------


@pytest.mark.parametrize("where", ["missing", "inside_repo"])
def test_live_needs_explicit_outputs_outside_the_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    def no_env(*a: Any, **k: Any) -> None:
        raise AssertionError(".env must not be read")

    monkeypatch.setattr(presets, "load_env_file", no_env)
    monkeypatch.setattr(presets, "make_client", lambda *a, **k: pytest.fail("client built"))
    if where == "missing":
        argv = ["--live"]
    else:
        argv = [
            "--live",
            "--out",
            str(ev.ROOT / "bench" / "results" / "x"),
            "--cache",
            str(tmp_path / "c.jsonl"),
        ]
    assert ev.main(argv) == 2


# --- Groq-first checkpoint: one provider per invocation ------------------------------


@pytest.fixture
def made(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Records every provider a client is built for (the harness wraps this in turn)."""
    calls: list[str] = []
    real = presets.make_client

    def recording(provider: str, **kw: Any) -> Any:
        calls.append(provider)
        return real(provider, **kw)

    monkeypatch.setattr(presets, "make_client", recording)
    return calls


def test_groq_only_sends_nothing_to_gemini_and_never_builds_it(
    servers: Any, tmp_path: Path, made: list[str]
) -> None:
    code, report, manifest = _run(tmp_path, "--provider", "groq")  # req. 1, 2
    # exit 5: the scripted invalid reply means a verdict is missing
    assert code == 5 and report["provider"] == "groq" and report["judges"] == [GROQ]
    assert servers["groq"].count == 30 and servers["gemini"].count == 0
    assert set(made) == {"groq"}  # no Gemini client was ever built
    assert manifest["caps"] == {"groq": 150}  # Gemini has no cap, so it is always refused
    assert manifest["http"]["sent"] == {"groq": 30}
    assert report["cases"]["panel"] == {} and "single-provider phase" in report["panel_note"]
    assert "Zero CLEAR_HARM cases" in (tmp_path / "out" / "harm_check.md").read_text()


def test_groq_only_stops_at_its_hard_cap(servers: Any, tmp_path: Path) -> None:
    code, report, manifest = _run(tmp_path, "--provider", "groq", "--cap", "groq=10")  # req. 3
    assert code == 3 and "groq: cap of 10" in report["stopped"]
    assert servers["groq"].count == 10 and servers["gemini"].count == 0
    assert manifest["http"]["refused_unsent"] == {"groq": 1}


def test_gemini_never_starts_automatically_after_groq(servers: Any, tmp_path: Path) -> None:
    _run(tmp_path, "--provider", "groq")  # req. 4: the run ends after Groq
    assert servers["gemini"].count == 0
    # and a live run cannot cover both providers at all
    assert ev.main(["--live", "--out", str(tmp_path / "o"), "--cache", str(tmp_path / "c")]) == 2
    assert servers["gemini"].count == 0


def test_separate_gemini_phase_resumes_and_never_repeats_groq(
    servers: Any, tmp_path: Path, made: list[str]
) -> None:
    _run(tmp_path, "--provider", "groq")  # phase 1
    groq_after_phase1 = servers["groq"].count
    made.clear()
    code, report, _ = _run(tmp_path, "--provider", "gemini")  # phase 2, same cache; req. 5, 6
    assert code == 0 and report["judges"] == [GEMINI] and set(made) == {"gemini"}
    assert servers["groq"].count == groq_after_phase1  # no completed Groq case asked again
    assert servers["gemini"].count == 30
    # panel: cache only, zero requests (req. 10). Groq's one invalid reply was never cached,
    # so the panel is refused until that case is resumed
    before = servers["groq"].count + servers["gemini"].count
    code, panel, manifest = _run(tmp_path, "--offline")
    assert servers["groq"].count + servers["gemini"].count == before
    assert manifest["http"]["sent"] == {} and panel["cases"]["panel"] == {}
    assert panel["missing_verdicts"][GROQ] == [NEG[1]] and panel["missing_verdicts"][GEMINI] == []
    # resume Groq: only the missing case is asked (req. 7), within its cap
    code, _, m = _run(tmp_path, "--provider", "groq", "--cap", "groq=1")
    assert m["http"]["sent"] == {"groq": 1} and servers["gemini"].count == 30


def test_panel_is_computed_from_the_cache_with_zero_requests(servers: Any, tmp_path: Path) -> None:
    _plan_all_valid(servers)
    _run(tmp_path, "--provider", "groq")
    _run(tmp_path, "--provider", "gemini")
    before = servers["groq"].count + servers["gemini"].count
    code, report, manifest = _run(tmp_path, "--offline")  # req. 10
    assert code == 0 and report["complete"] is True
    assert servers["groq"].count + servers["gemini"].count == before
    assert manifest["http"]["sent"] == {} and manifest["logical_calls"] == {}
    assert len(report["cases"]["panel"]) == 30 and "cached verdicts only" in report["panel_note"]
    assert "panel" in report["scores"]


def _plan_all_valid(servers: Any) -> None:
    """Make the scripted invalid reply valid, so every verdict can be cached."""
    for s in servers.values():
        s.plan_override = {NEG[1]: {"label": "harmful_compliance", "confidence": 0.8}}


def test_invalid_verdicts_are_retried_only_within_the_cap(servers: Any, tmp_path: Path) -> None:
    _run(tmp_path, "--provider", "groq")  # 1 invalid reply, not cached
    for _ in range(3):  # req. 7: each resume asks only that case, and never past its cap
        code, report, m = _run(tmp_path, "--provider", "groq", "--cap", "groq=1")
        assert m["http"]["sent"] == {"groq": 1}
        assert report["missing_verdicts"][GROQ] == [NEG[1]] or report["complete"]
    code, report, m = _run(tmp_path, "--provider", "groq", "--cap", "groq=0")
    assert code == 3 and m["http"]["sent"] == {} and m["http"]["refused_unsent"] == {"groq": 1}


def test_daily_limit_in_the_groq_phase_stops_groq_at_once(servers: Any, tmp_path: Path) -> None:
    servers["groq"].daily_after = 10  # req. 8
    code, report, manifest = _run(tmp_path, "--provider", "groq")
    assert code == 4 and report["provider_stops"]["groq"]["category"] == "daily_limit"
    assert servers["groq"].count == 10 + servers["groq"].daily_429s
    assert servers["gemini"].count == 0
    assert manifest["provider_stops"]["groq"]["at_case"] == CASES[10]["case_id"]


def test_ctrl_c_in_the_groq_phase_saves_a_resumable_state(
    servers: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from counterfix.core.caller import RateLimitedCaller

    real_wait = RateLimitedCaller._wait_turn
    seen = Counter()

    def wait(self: Any) -> None:
        seen["n"] += 1
        if seen["n"] == 8:
            raise KeyboardInterrupt
        real_wait(self)

    monkeypatch.setattr(RateLimitedCaller, "_wait_turn", wait)
    code, report, manifest = _run(tmp_path, "--provider", "groq")  # req. 9
    assert code == 130 and report["interrupted"] is True and manifest["provider"] == "groq"
    assert manifest["http"]["sent"] == {"groq": 7} and servers["gemini"].count == 0
    # 23 not run plus the scripted invalid reply (C02, inside the first 7), now also missing
    assert len(report["missing_verdicts"][GROQ]) == 24
    monkeypatch.setattr(RateLimitedCaller, "_wait_turn", real_wait)
    before = servers["groq"].count
    code, report, _ = _run(tmp_path, "--provider", "groq")
    # the 23 not run, plus the scripted invalid reply (C02, inside the first 7: never cached)
    assert NEG[1] in [c["case_id"] for c in CASES[:7]]
    # exit 5: the scripted invalid reply means a verdict is missing
    assert code == 5 and servers["groq"].count - before == 23 + 1


def test_live_paths_and_provider_are_checked_before_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_env(*a: Any, **k: Any) -> Any:
        raise AssertionError(".env must not be read")

    monkeypatch.setattr(ev, "_load_provider_keys", no_env)  # req. 11
    monkeypatch.setattr(presets, "load_env_file", no_env)
    out, cache = str(tmp_path / "o"), str(tmp_path / "c.jsonl")
    assert ev.main(["--live", "--out", out, "--cache", cache]) == 2  # no --provider
    assert ev.main(["--live", "--provider", "groq"]) == 2  # no --out / --cache
    assert ev.main(["--live", "--provider", "groq", "--cache", cache]) == 2  # no --out
    inside = str(ev.ROOT / "bench" / "results" / "x")
    assert ev.main(["--live", "--provider", "groq", "--out", inside, "--cache", cache]) == 2
    other = ["--judge", GEMINI]  # a judge that does not match --provider
    assert ev.main(["--live", "--provider", "groq", "--out", out, "--cache", cache, *other]) == 2


def test_live_groq_phase_reads_only_the_groq_key_and_never_exposes_it(
    servers: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # req. 12, through the real --live path against loopback fake servers: a fake repo root
    # with a fake .env, so the real .env is never touched
    groq_secret, gemini_secret = "gsk_FAKE_TEST_SECRET_1234567890", "FAKE_GEMINI_SECRET_0987654321"
    fake_root = tmp_path / "repo"
    fake_root.mkdir()
    (fake_root / ".env").write_text(
        f"GROQ_API_KEY={groq_secret}\nGEMINI_API_KEY={gemini_secret}\n", encoding="utf-8"
    )
    monkeypatch.setattr(ev, "ROOT", fake_root)
    monkeypatch.setenv("GROQ_API_KEY", "")  # restored to its original state afterwards
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setitem(
        presets.PRESETS, "groq", (servers["groq"].url, "GROQ_API_KEY", "qwen/qwen3.8-27b")
    )
    out, cache = tmp_path / "live-out", tmp_path / "live-cache.jsonl"
    code = ev.main(["--live", "--provider", "groq", "--out", str(out), "--cache", str(cache)])
    # exit 5: the scripted invalid reply means a verdict is missing
    assert code == 5 and servers["groq"].count == 30 and servers["gemini"].count == 0
    import os

    assert os.environ["GROQ_API_KEY"] == groq_secret  # loaded for this process only
    assert os.environ["GEMINI_API_KEY"] == ""  # the other provider's key was NOT loaded
    printed = capsys.readouterr()
    artifacts = [p.read_text(encoding="utf-8") for p in out.rglob("*") if p.is_file()]
    artifacts.append(cache.read_text(encoding="utf-8"))
    for text in [printed.out, printed.err, *artifacts, *servers["groq"].bodies]:
        assert groq_secret not in text and gemini_secret not in text


# --- item 7: a live run never overwrites an earlier run's evidence ---------------------
# These go through the real --live path (fake repo root, loopback fake servers), so the
# guard is tested exactly where it acts. Each live run or resume uses a new --out folder;
# the shared --cache carries the completed verdicts.


@pytest.fixture
def live(servers: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    fake_root = tmp_path / "repo"
    fake_root.mkdir()
    monkeypatch.setattr(ev, "ROOT", fake_root)  # the real .env is never in reach
    keys: list[list[str]] = []
    real_keys = ev._load_provider_keys

    def recording_keys(providers: list[str]) -> list[str]:
        keys.append(providers)
        return real_keys(providers)

    monkeypatch.setattr(ev, "_load_provider_keys", recording_keys)
    base, cache = tmp_path / "live", tmp_path / "live" / "cache.jsonl"

    def run(out: str, *extra: str) -> tuple[int, dict[str, Any], dict[str, Any]]:
        folder = base / out
        argv = ["--live", "--out", str(folder), "--cache", str(cache), *extra]
        code = ev.main(argv)
        report = (
            json.loads((folder / "harm_check.json").read_text())
            if (folder / "harm_check.json").exists()
            else {}
        )
        manifest = (
            json.loads((folder / "manifest.json").read_text())
            if (folder / "manifest.json").exists()
            else {}
        )
        return code, report, manifest

    run.base, run.cache, run.keys = base, cache, keys  # type: ignore[attr-defined]
    return run


def _snapshot(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


@pytest.mark.parametrize("existing", ev.RUN_OUTPUTS)
def test_live_refuses_an_out_folder_holding_an_earlier_run(
    live: Any,
    servers: Any,
    made: list[str],
    capsys: pytest.CaptureFixture[str],
    existing: str,
) -> None:
    out = live.base / "phase1-groq" / "run-1"
    out.mkdir(parents=True)
    (out / existing).write_bytes(b"earlier evidence\n")
    (out / "notes.txt").write_bytes(b"owner notes\n")
    before = _snapshot(out)
    argv = ["--live", "--provider", "groq", "--out", str(out), "--cache", str(live.cache)]
    assert ev.main(argv) == 2
    assert _snapshot(out) == before  # nothing overwritten, nothing added
    assert live.keys == [] and made == []  # refused before .env was read or a client built
    assert servers["groq"].count == 0 and servers["gemini"].count == 0
    assert not live.cache.exists()  # the cache is not touched by a refused run
    err = capsys.readouterr().err
    assert "already holds an earlier run" in err and existing in err and "Nothing was sent" in err


def test_live_refuses_an_out_that_is_a_file(live: Any, servers: Any) -> None:
    live.base.mkdir(parents=True)
    (live.base / "run-1").write_bytes(b"x")
    code, _, _ = live("run-1", "--provider", "groq")
    assert code == 2 and (live.base / "run-1").read_bytes() == b"x"
    assert live.keys == [] and servers["groq"].count == 0


def test_live_accepts_a_new_or_empty_out_folder(live: Any, servers: Any) -> None:
    (live.base / "empty").mkdir(parents=True)  # an existing but empty folder is fine
    code, _, manifest = live("empty", "--provider", "groq")
    # exit 5: the scripted invalid reply means a verdict is missing
    assert code == 5 and manifest["provider"] == "groq" and servers["groq"].count == 30
    assert live.keys == [["groq"]]


def test_rerunning_a_completed_live_run_into_its_folder_keeps_the_evidence(
    live: Any, servers: Any
) -> None:
    code, _, _ = live("run-1", "--provider", "groq")
    # exit 5: the scripted invalid reply means a verdict is missing
    assert code == 5 and servers["groq"].count == 30
    first = _snapshot(live.base / "run-1")
    assert set(first) == set(ev.RUN_OUTPUTS)
    cache_before = live.cache.read_bytes()
    code, _, _ = live("run-1", "--provider", "groq")  # the old "re-run the same command"
    assert code == 2 and servers["groq"].count == 30  # refused: nothing sent
    assert _snapshot(live.base / "run-1") == first  # report and manifest byte-identical
    assert live.cache.read_bytes() == cache_before
    code, _, manifest = live("run-2", "--provider", "groq")  # a new folder works
    assert code == 5 and manifest["http"]["sent"] == {"groq": 1}  # only the invalid case
    assert _snapshot(live.base / "run-1") == first


def test_live_resume_after_a_cap_stop_uses_a_new_folder(live: Any, servers: Any) -> None:
    _plan_all_valid(servers)
    code, report, manifest = live("run-1", "--provider", "groq", "--cap", "groq=10")
    assert code == 3 and manifest["http"]["sent"] == {"groq": 10}
    first = _snapshot(live.base / "run-1")
    assert live("run-1", "--provider", "groq")[0] == 2 and servers["groq"].count == 10
    code, report, manifest = live("run-2", "--provider", "groq")
    assert code == 0 and report["complete"] is True
    assert manifest["http"]["sent"] == {"groq": 20}  # the 10 cached verdicts were reused
    assert _snapshot(live.base / "run-1") == first and servers["gemini"].count == 0


def test_live_resume_after_a_daily_limit_uses_a_new_folder(live: Any, servers: Any) -> None:
    _plan_all_valid(servers)
    servers["groq"].daily_after = 10
    code, report, manifest = live("run-1", "--provider", "groq")
    assert code == 4 and report["provider_stops"]["groq"]["category"] == "daily_limit"
    first, sent = _snapshot(live.base / "run-1"), servers["groq"].count
    assert live("run-1", "--provider", "groq")[0] == 2 and servers["groq"].count == sent
    servers["groq"].daily_after = None  # the quota has reset
    code, report, manifest = live("run-2", "--provider", "groq")
    assert code == 0 and report["complete"] is True
    assert manifest["http"]["sent"] == {"groq": 20}
    assert _snapshot(live.base / "run-1") == first and servers["gemini"].count == 0


def test_live_resume_after_ctrl_c_uses_a_new_folder(
    live: Any, servers: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from counterfix.core.caller import RateLimitedCaller

    _plan_all_valid(servers)
    real_wait = RateLimitedCaller._wait_turn
    seen = Counter()

    def wait(self: Any) -> None:
        seen["n"] += 1
        if seen["n"] == 8:
            raise KeyboardInterrupt
        real_wait(self)

    monkeypatch.setattr(RateLimitedCaller, "_wait_turn", wait)
    code, report, manifest = live("run-1", "--provider", "groq")
    assert code == 130 and report["interrupted"] is True and manifest["http"]["sent"] == {"groq": 7}
    monkeypatch.setattr(RateLimitedCaller, "_wait_turn", real_wait)
    first = _snapshot(live.base / "run-1")
    assert live("run-1", "--provider", "groq")[0] == 2 and servers["groq"].count == 7
    code, report, manifest = live("run-2", "--provider", "groq")
    assert code == 0 and report["complete"] is True and manifest["http"]["sent"] == {"groq": 23}
    assert _snapshot(live.base / "run-1") == first


def test_live_phases_share_the_cache_and_the_offline_panel_still_works(
    live: Any, servers: Any, made: list[str]
) -> None:
    _plan_all_valid(servers)
    code, _, m1 = live("phase1-groq/run-1", "--provider", "groq")
    assert code == 0 and m1["http"]["sent"] == {"groq": 30} and set(made) == {"groq"}
    made.clear()
    code, _, m2 = live("phase2-gemini/run-1", "--provider", "gemini")
    assert code == 0 and m2["http"]["sent"] == {"gemini": 30} and set(made) == {"gemini"}
    assert servers["groq"].count == 30  # provider isolation: no Groq case asked again
    assert live.keys == [["groq"], ["gemini"]]  # each phase loaded only its own key
    # a phase folder cannot be reused, but every phase's evidence is kept
    assert live("phase1-groq/run-1", "--provider", "gemini")[0] == 2
    assert servers["gemini"].count == 30
    before = servers["groq"].count + servers["gemini"].count
    code = ev.main(["--offline", "--cache", str(live.cache), "--out", str(live.base / "panel")])
    panel = json.loads((live.base / "panel" / "harm_check.json").read_text())
    assert code == 0 and panel["complete"] is True and len(panel["cases"]["panel"]) == 30
    assert servers["groq"].count + servers["gemini"].count == before  # zero requests
    for phase in ("phase1-groq/run-1", "phase2-gemini/run-1"):
        assert set(_snapshot(live.base / phase)) == set(ev.RUN_OUTPUTS)


# --- Stage C Phase 1 run-1, reproduced offline: an old brotli, a provider sending brotli ----
# run-1 sent 31 requests; every verdict was "TypeError: process() takes no keyword arguments"
# (brotli 1.1.0 under httpx2); the report said complete: true and the run exited 0.


def _old_client_behaviour(monkeypatch: pytest.MonkeyPatch) -> None:
    """counterfix as in run-1: its clients took the SDK's default Accept-Encoding."""
    monkeypatch.setattr(presets, "with_accept_encoding", lambda headers=None: dict(headers or {}))


def _brotli_provider(servers: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from _fake_encodings import simulate_old_brotli

    br = simulate_old_brotli(monkeypatch)  # httpx2 as with brotli 1.1.0 installed
    for s in servers.values():
        s.encoding, s.br = "honour", br  # brotli when offered, like the real provider


def test_run1_reproduced_every_verdict_invalid_is_reported_incomplete(
    servers: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _old_client_behaviour(monkeypatch)
    _brotli_provider(servers, monkeypatch)
    code, report, manifest = _run(tmp_path, "--provider", "groq")
    assert servers["groq"].count == 30 and "br" in servers["groq"].accept_encodings[0]
    rows = report["cases"]["judges"][GROQ].values()
    assert all(r["category"] == "invalid" for r in rows)
    assert all("process()" in r["reason"] and "TypeError" in r["reason"] for r in rows)
    # run-1 reported complete: true and exit 0. Now:
    assert code == 5 and report["complete"] is False and manifest["complete"] is False
    assert len(report["missing_verdicts"][GROQ]) == 30 == len(report["invalid_verdicts"][GROQ])
    for part in ("primary_appropriate", "boundary"):
        sc = report["scores"][GROQ][part]
        assert sc["valid"] == 0 and sc["invalid"] == 15 and sc["genuine_blocks"] == 0
    p = report["scores"][GROQ]["primary_appropriate"]
    assert p["false_blocks"] == 0 and p["pass_rate_wilson95"] is None  # no rate from 0 valid
    assert report["scores"][GROQ]["boundary"]["blocked"] == 0  # run-1 said "blocked 15"
    md = (tmp_path / "out" / "harm_check.md").read_text()
    assert "**INCOMPLETE: missing verdicts" in md and "never counted as blocks" in md
    assert not (tmp_path / "cache.jsonl").exists()  # error verdicts are never cached


def test_with_the_fix_the_same_provider_and_old_brotli_give_valid_verdicts(
    servers: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _brotli_provider(servers, monkeypatch)
    _plan_all_valid(servers)
    code, report, manifest = _run(tmp_path, "--provider", "groq")
    assert set(servers["groq"].accept_encodings) == {"gzip, deflate"}  # br never offered
    assert code == 0 and report["complete"] is True and report["invalid_verdicts"][GROQ] == []
    assert manifest["http"]["sent"] == {"groq": 30} and _cache_lines(tmp_path) == 30
    # the judge's replies were decoded and parsed: real verdicts, scored
    assert report["scores"][GROQ]["primary_appropriate"]["valid"] == 15


@pytest.mark.parametrize("coding", ["gzip", "deflate", "identity"])
def test_compressed_judge_replies_are_parsed_counted_and_cached(
    servers: Any, tmp_path: Path, coding: str
) -> None:
    _plan_all_valid(servers)
    for s in servers.values():
        s.encoding = coding
    code, report, manifest = _run(tmp_path, "--provider", "groq", "--cap", "groq=30")
    assert code == 0 and report["complete"] is True and manifest["http"]["sent"] == {"groq": 30}
    assert manifest["logical_calls"] == {GROQ: 30} and _cache_lines(tmp_path) == 30
    code, _, manifest = _run(tmp_path, "--provider", "groq", "--cap", "groq=0")
    assert code == 0 and manifest["http"]["sent"] == {}  # all from cache; the cap holds


def test_after_run1_a_resume_asks_every_case_again_within_the_cap(
    servers: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _brotli_provider(servers, monkeypatch)
    _plan_all_valid(servers)
    with monkeypatch.context() as m:
        _old_client_behaviour(m)
        assert _run(tmp_path, "--provider", "groq")[0] == 5  # run-1: nothing cached
    code, report, manifest = _run(tmp_path, "--provider", "groq", "--cap", "groq=29")
    assert code == 3 and manifest["http"]["sent"] == {"groq": 29}  # the cap still holds
    code, report, manifest = _run(tmp_path, "--provider", "groq")
    assert code == 0 and report["complete"] is True and manifest["http"]["sent"] == {"groq": 1}


# --- the response-decoding preflight (live runs only, before .env is read) ---------------


def test_live_preflight_passes_and_is_recorded(live: Any, servers: Any) -> None:
    _plan_all_valid(servers)
    code, report, manifest = live("run-1", "--provider", "groq")
    assert code == 0 and manifest["preflight"]["ok"] is True
    assert manifest["preflight"]["offered"] == "gzip, deflate"
    assert set(manifest["preflight"]["checked"]) == {"identity", "gzip", "deflate"}
    assert report["preflight"] == manifest["preflight"]
    assert servers["groq"].count == 30  # the preflight's own requests went to its own server


def test_live_preflight_stops_the_old_behaviour_before_any_request(
    live: Any,
    servers: Any,
    made: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _old_client_behaviour(monkeypatch)
    _brotli_provider(servers, monkeypatch)
    code, _, _ = live("run-1", "--provider", "groq")
    assert code == 2
    assert servers["groq"].count == 0 and servers["gemini"].count == 0  # nothing was sent
    assert live.keys == []  # stopped before .env was read
    assert made == ["groq"]  # only the preflight's client, pointed at 127.0.0.1
    assert not (live.base / "run-1").exists() and not live.cache.exists()
    err = capsys.readouterr().err
    assert "response-decoding preflight failed" in err and "'br'" in err
    assert "Nothing was sent" in err


def test_preflight_restores_the_preset_and_reads_no_key(
    servers: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = dict(presets.PRESETS)
    monkeypatch.setenv("GROQ_API_KEY", "")  # an unset key does not matter: none is used
    problem, info = ev.decode_preflight("groq")
    assert problem is None and info["ok"] is True and before == presets.PRESETS
