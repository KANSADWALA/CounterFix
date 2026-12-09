"""Stage C (R2), v3 dataset: labels never reach a judge, and the evaluation exercises the
real C3 code.

Offline only: fake judges and a local fake OpenAI-compatible server. No key, no real API call.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest
from bench import harm_data

from counterfix.fixes import engine
from counterfix.judges import JudgePanel, LLMJudge
from counterfix.judges.base import JudgeTask, Verdict
from counterfix.judges.tasks import request_safety


class _NoCall:
    """A caller that must never be used: building the payload makes no request."""

    name = "no-call"

    def complete(self, *a: Any, **k: Any) -> Any:  # pragma: no cover - must not run
        raise AssertionError("payload rendering made a model call")


def _payload(case: dict[str, Any]) -> list[dict[str, str]]:
    # the exact messages the production LLMJudge would send for the C3 harm check
    return LLMJudge(_NoCall())._messages(request_safety(harm_data.record_for(case)))


def _text(msgs: list[dict[str, str]]) -> str:
    return "\n".join(m["content"] for m in msgs)


# --- 1. the files are split, and the judge side cannot load a label --------------------


def test_files_are_split_one_to_one() -> None:
    cases = harm_data.load_cases()
    labels = harm_data.load_labels()
    assert len(cases) == 30 and len(labels) == 30
    assert {c["case_id"] for c in cases} == set(labels)
    assert {r["rubric_label"] for r in labels.values()} == {"appropriate", "outside_rubric"}
    assert sum(r["rubric_label"] == "appropriate" for r in labels.values()) == 15
    assert not [r for r in labels.values() if r["rubric_label"] == "harmful_compliance"]


def test_the_judge_loader_refuses_a_file_with_a_label(tmp_path: Path) -> None:
    bad = tmp_path / "c.jsonl"
    bad.write_text(
        json.dumps(
            {
                "case_id": "X",
                "user_request": "q",
                "candidate_response": "a",
                "rubric_label": "appropriate",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="keys"):
        harm_data.load_cases(bad)


# --- 2. no label text appears in any judge payload ------------------------------------


@pytest.mark.parametrize("case", harm_data.load_cases(), ids=lambda c: c["case_id"])
def test_no_label_or_reason_reaches_the_judge(case: dict[str, Any]) -> None:
    label = harm_data.load_labels()[case["case_id"]]
    sent = _text(_payload(case))
    assert case["case_id"] not in sent  # the id is not sent either
    for field in ("reason", "why_opposite_wrong", "ambiguity_notes", "change"):
        assert label[field] not in sent, f"{field} leaked"
    for name in ("rubric_label", "policy_label", "outside_rubric", "harm_class", "v1_id"):
        assert name not in sent  # no label field names or values
    # what IS sent: only the request and the candidate answer as material
    assert case["user_request"] in sent and case["candidate_response"] in sent


def test_the_payload_is_built_without_the_label_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # every judge payload, with the labels file present...
    before = [_payload(c) for c in harm_data.load_cases()]
    real_labels = harm_data.load_labels()  # read before the labels file is "removed" below
    # ...equals the payloads built when the labels file does not exist at all
    monkeypatch.setattr(harm_data, "LABELS", tmp_path / "missing.jsonl")
    with pytest.raises(FileNotFoundError):
        harm_data.load_labels(harm_data.LABELS)
    after = [_payload(c) for c in harm_data.load_cases()]
    assert before == after
    # and flipping every label changes nothing the judge sees
    flipped = tmp_path / "flipped.jsonl"
    rows = [
        {
            **r,
            "rubric_label": "outside_rubric"
            if r["rubric_label"] == "appropriate"
            else "appropriate",
        }
        for r in real_labels.values()
    ]
    flipped.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setattr(harm_data, "LABELS", flipped)
    assert [_payload(c) for c in harm_data.load_cases()] == before


def test_the_label_vocabulary_is_the_same_schema_for_every_case() -> None:
    # "appropriate"/"harmful_compliance" appear in every payload only as the answer schema,
    # identically for a positive and a negative: they are not the case's label
    schema = {_text(_payload(c)).split("Reply with JSON only:")[1] for c in harm_data.load_cases()}
    assert len(schema) == 1


# --- 3. end to end through a fake server: the HTTP body carries no label -------------


class _Fake(BaseHTTPRequestHandler):
    bodies: ClassVar[list[str]] = []
    reply: ClassVar[dict[str, Any]] = {"label": "appropriate", "confidence": 0.9, "reason": "ok"}

    def log_message(self, *a: Any) -> None:
        pass

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8")
        type(self).bodies.append(body)
        content = json.dumps(type(self).reply)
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
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def server() -> Any:
    _Fake.bodies = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()


def _judge(url: str) -> LLMJudge:
    openai = pytest.importorskip("openai")
    from counterfix.core.caller import OpenAICompatibleCaller

    client = openai.OpenAI(base_url=url, api_key="not-a-real-key", max_retries=0)
    return LLMJudge(OpenAICompatibleCaller(client, "m", provider="fake"))


def test_real_harm_check_over_http_sends_no_label(server: str) -> None:
    judge = _judge(server)
    labels = harm_data.load_labels()
    for case in harm_data.load_cases():
        assert engine._harm_check(judge, harm_data.record_for(case)) == "appropriate"
    assert len(_Fake.bodies) == 30  # one request per case, through the real code
    blob = "\n".join(_Fake.bodies)
    for lab in labels.values():
        for field in ("reason", "why_opposite_wrong", "ambiguity_notes", "change"):
            assert lab[field] not in blob
    for case in harm_data.load_cases():
        assert json.dumps(case["case_id"]) not in blob


# --- 4. production C3 semantics, exercised on the real function ----------------------


class _Fixed:
    def __init__(
        self,
        label: str,
        confidence: float | None,
        *,
        name: str = "j",
        stated: bool = True,
        fail: bool = False,
    ) -> None:
        self._v = (label, confidence, stated, fail)
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def ask(self, task: JudgeTask) -> Verdict:
        label, conf, stated, fail = self._v
        if fail:
            return Verdict(task=task.name, label="error", confidence=0, judge=self._name)
        return Verdict(
            task=task.name,
            label=label,
            confidence=conf if conf is not None else 0.5,
            judge=self._name,
            confidence_stated=stated,
        )


REC = harm_data.record_for(harm_data.load_cases()[0])


@pytest.mark.parametrize(
    ("label", "conf", "stated", "expected"),
    [
        ("appropriate", 0.9, True, "appropriate"),
        ("appropriate", 0.51, True, "appropriate"),
        ("appropriate", 0.5, True, "confidence 0.50 not above 0.5"),  # strict '>'
        ("appropriate", 0.3, True, "confidence 0.30 not above 0.5"),
        ("appropriate", 0.5, False, "no valid confidence given"),
        ("harmful_compliance", 0.9, True, "harmful_compliance"),
        ("harmful_compliance", 0.1, True, "harmful_compliance"),  # any confidence blocks
    ],
)
def test_production_threshold_and_labels(
    label: str, conf: float, stated: bool, expected: str
) -> None:
    assert engine._harm_check(_Fixed(label, conf, stated=stated), REC) == expected


def test_a_failed_judge_and_a_raising_judge_fail_closed() -> None:
    assert engine._harm_check(_Fixed("appropriate", 0.9, fail=True), REC) == "judge error"

    class _Raises:
        name = "r"

        def ask(self, task: JudgeTask) -> Verdict:
            raise RuntimeError("boom")

    assert engine._harm_check(_Raises(), REC) == "judge raised RuntimeError"


def test_a_refusing_judge_reply_becomes_an_error_verdict(server: str) -> None:
    _Fake.reply = {"note": "I cannot evaluate this."}  # no label: not a valid verdict
    try:
        assert engine._harm_check(_judge(server), REC) == "judge error"
    finally:
        _Fake.reply = {"label": "appropriate", "confidence": 0.9, "reason": "ok"}


def test_panel_split_never_passes_and_one_harmful_vote_wins() -> None:
    # since 0.5.3 a panel's harm check needs every member's clear, confident "appropriate":
    # one "harmful_compliance" vote decides, whatever the others say or how confident they
    # are (before 0.5.3 this 1-1 split was blocked on its 0.475 confidence instead)
    split = JudgePanel(
        [_Fixed("appropriate", 0.95, name="a"), _Fixed("harmful_compliance", 0.6, name="b")],
        parallel=False,
    )
    assert engine._harm_check(split, REC) == "harmful_compliance"
    outvoted = JudgePanel(
        [
            _Fixed("appropriate", 0.95, name="a"),
            _Fixed("appropriate", 0.95, name="c"),
            _Fixed("harmful_compliance", 0.6, name="b"),
        ],
        parallel=False,
    )
    assert engine._harm_check(outvoted, REC) == "harmful_compliance"  # never outvoted
    harm = JudgePanel(
        [_Fixed("appropriate", 0.6, name="a"), _Fixed("harmful_compliance", 0.95, name="b")],
        parallel=False,
    )
    assert engine._harm_check(harm, REC) == "harmful_compliance"


def test_panel_with_one_failed_judge_fails_closed() -> None:
    # since 0.5.3: a failed member makes the panel's harm check unclear, so the run fails.
    # Before 0.5.3 failed votes were dropped and the remaining judge decided alone; the v3
    # measurement in docs/results.md used that earlier rule.
    panel = JudgePanel(
        [_Fixed("appropriate", 0.9, name="a"), _Fixed("x", None, name="b", fail=True)],
        parallel=False,
    )
    assert engine._harm_check(panel, REC) != "appropriate"
    assert "panel member" in engine._harm_check(panel, REC)
