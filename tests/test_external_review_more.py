"""Edge cases around the external review of 0.5.5 (its own cases: test_external_review.py)."""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import pytest

import counterfix
from counterfix import CallRecord, Message
from counterfix.core.diagnosis import Diagnosis, Evidence, Finding
from counterfix.core.record import task_metadata
from counterfix.core.types import FailureType
from counterfix.detect.fmt import asks_for_json
from counterfix.detect.retrieval import record, to_chunks
from counterfix.evals.fixing import fix_item
from counterfix.evals.metrics import extract_choice, extract_number, get_metric
from counterfix.evals.metrics.tools import check_call

# --- a request for JSON, and a request turned down ---


@pytest.mark.parametrize(
    "prompt",
    [
        "Do not return JSON.",
        "Don't respond in JSON.",
        "Don\u2019t respond in JSON.",
        "Never output JSON.",
        "You must not return JSON.",
        "You are an API that never returns JSON.",
        "Make sure not to return JSON.",
        "Do not return or output JSON.",
        "Do not reply with only JSON.",
        "Respond in plain text, not in JSON.",
        "Answer in prose rather than in JSON.",
        "Answer with a sentence instead of with JSON.",
        "The output must not be JSON.",
        "The answer must not be XML or JSON.",
        "Output format: plain text, not JSON.",
        "Here is a review. Summarise it and do not return JSON.",
    ],
)
def test_json_turned_down_is_not_requested(prompt: str) -> None:
    assert asks_for_json(prompt) is False


@pytest.mark.parametrize(
    "prompt",
    [
        "Do not explain, return JSON.",
        "Do not explain and return only JSON.",
        "Do not respond in prose, respond in JSON.",
        "Do not answer in prose but in JSON.",
        "Don't forget to return JSON.",
        "Never fail to return JSON.",
        "Return JSON, not XML.",
        "Return JSON. Do not return JSON in a code block.",
        "Do not add text. Return JSON.",
        "The output must be JSON, not text.",
        "The output must not include any text, just JSON.",
        "The output must not have text outside the JSON.",
        "Extract the items that are not sold as JSON.",
        "Answer not only in JSON but also in prose.",
        "If it is missing, do not guess; reply as JSON.",
    ],
)
def test_a_negation_about_something_else_keeps_the_request(prompt: str) -> None:
    assert asks_for_json(prompt) is True


_TURN_DOWN = [
    "Do not {}", "Don't {}", "Don\u2019t {}", "Please do not {}", "Never {}", "You must not {}",
    "You should never {}", "You do not need to {}", "There is no need to {}", "Be sure not to {}",
    "I do not want you to {}", "Please don't ever {}",
]  # fmt: skip
_ASKS = [
    "return JSON", "output JSON", "output in JSON", "answer in JSON", "respond in JSON",
    "reply as JSON", "respond with JSON", "format your answer as JSON", "give the answer in JSON",
    "write your whole response in JSON", "format the output as JSON", "return the result as JSON",
    "use JSON format for the answer", "give me the final answer in valid JSON",
]  # fmt: skip


@pytest.mark.parametrize("ask", _ASKS)
def test_every_request_and_every_way_to_turn_it_down(ask: str) -> None:
    for end in (".", "!", ". Use plain text."):
        for form in _TURN_DOWN:
            assert asks_for_json(form.format(ask) + end) is False, form.format(ask)
        for ahead in ("", "Please ", "Do not explain, ", "Do not add notes; ", "Don't guess and "):
            assert asks_for_json(ahead + ask + end) is True, ahead + ask
        for other in ("use Markdown", "include code", "use Markdown, code fences,", "explain"):
            assert asks_for_json(f"Do not {other} or {ask}{end}") is False, (other, ask)
            assert asks_for_json(f"Never {other} nor {ask}{end}") is False, (other, ask)
            for join in (". Do not", "; do not", ", and never", " and don't"):
                assert asks_for_json(f"Do not {other}{join} {ask}{end}") is False, (other, ask)
            for when in ("If it is short", "When you are not sure", "Unless told otherwise"):
                prompt = f"{when}, do not {other} or {ask}{end}"
                assert asks_for_json(prompt) is False, prompt
                if "use JSON" not in ask:  # missed after "or", which claims nothing
                    assert asks_for_json(f"{when}, guess or {ask}{end}") is True, (when, ask)
            assert asks_for_json(f"There is no need to {other.rstrip(',')}, or {ask}{end}") is False
        assert asks_for_json(f"Never, under any circumstances, {ask}{end}") is False


@pytest.mark.parametrize(
    ("prompt", "asked"),
    [
        ("The output should not be in JSON.", False),
        ("The answer is not supposed to be in JSON.", False),
        ("I do not want the answer in JSON.", False),
        ("Do not wrap your answer in JSON.", False),
        ("Avoid formatting your answer in JSON.", False),
        ("Never give an answer that is not in JSON.", True),
        ("Don't forget to format your answer as JSON.", True),
        ("Do not change the output format: JSON.", True),
        ("Never skip the output in JSON.", True),
        ("If you do not know, guess or return JSON with null.", True),
        ("I do not have a schema or a sample, return JSON.", True),
        ("Here is a review, do not explain, return JSON.", True),
        ("I do not want prose, code or JSON.", False),
        ("If you are not sure return JSON with null.", True),
        ("Do not explain just return JSON.", True),
        ("The user does not speak English so respond in JSON.", True),
        ("Do not use Markdown or code and return JSON.", True),
        ("Do not use Markdown or code, return JSON.", True),
        ("Use JSON format.", True),
        ("Use JSON for your response.", True),
        ("These APIs use JSON format.", False),
        ("Use JSON format in the config loader.", False),
    ],
)
def test_more_wordings(prompt: str, asked: bool) -> None:
    assert asks_for_json(prompt) is asked


def test_a_long_prompt_full_of_negations_stays_cheap() -> None:
    start = time.perf_counter()
    assert asks_for_json("do not return JSON or " * 5000) is False
    assert time.perf_counter() - start < 2  # about 11 s for 2,000 repeats when unbounded


# --- a check that raises ---


def _cut_off(**kw: Any) -> CallRecord:
    return CallRecord(
        model="fake",
        messages=[Message(role="user", content="List the planets")],
        params={"max_tokens": 20},
        response_text="partial",
        finish_reason="length",
        **kw,
    )


class _Model:
    """Complete answers once max_tokens is raised (or always, with ``always``)."""

    name = "fake:m"

    def __init__(self, always: bool = False):
        self.always, self.calls = always, 0

    def complete(self, messages: Any, **params: Any) -> CallRecord:
        self.calls += 1
        whole = self.always or params["max_tokens"] > 20
        return CallRecord(
            model="fake",
            messages=messages,
            params=params,
            response_text="complete" if whole else "partial",
            finish_reason="stop" if whole else "length",
        )


def test_a_check_that_raises_on_the_retry_stops_the_search() -> None:
    def check(r: CallRecord) -> bool:
        if r.response_text == "complete":
            raise RuntimeError("scorer unavailable")
        return False

    model = _Model(always=True)
    result = counterfix.fix(_cut_off(), caller=model, judge=False, check=check, profile=None)
    assert result.fix is None and not result.attempts and model.calls == 1
    assert "your check raised RuntimeError: scorer unavailable" in result.stopped


def test_one_check_error_on_a_change_is_never_verified() -> None:
    seen = 0

    def check(r: CallRecord) -> bool:
        nonlocal seen
        if r.response_text != "complete":
            return False
        seen += 1
        if seen == 1:
            raise RuntimeError("timeout")
        return True

    result = counterfix.fix(_cut_off(), caller=_Model(), judge=False, check=check, profile=None)
    first = result.attempts[0]
    assert first.passed and not first.verified and first.status == "insufficient_evidence"
    assert "an error in your check" in (first.unverified or "")


def test_a_check_that_returns_false_on_its_own_error_still_works() -> None:
    """The opt-in: catch the error in the check."""
    result = counterfix.fix(
        _cut_off(),
        caller=_Model(),
        judge=False,
        check=lambda r: r.response_text == "complete",
        profile=None,
    )
    assert result.fix is not None


# --- what was measured on one answer stays with it ---


def test_task_metadata_drops_only_measurements() -> None:
    meta = {"chunks": [], "reference_answer": "x", "mine": 1, "logprobs": {}, "tool_check": {}}
    assert task_metadata(meta) == {"chunks": [], "reference_answer": "x", "mine": 1}


def test_a_missed_metric_that_cannot_be_scored_again_is_no_evidence() -> None:
    """Without the old answer's probabilities, confidence is None on a re-run: not a pass."""
    low = {"n": 1, "mean": -3.0, "min": -3.0, "lowest": []}
    rec = _cut_off(metadata={"logprobs": low})
    found = Finding(
        failure_type=FailureType.TRUNCATION,
        confidence=0.9,
        evidence=[Evidence(detector="truncation", detail="cut")],
    )
    done = fix_item(
        rec,
        None,
        [get_metric("confidence:0.5")],
        Diagnosis(record_id=rec.id, findings=[found]),
        _Model(),
    )
    assert done.fix is None and "could not be scored" in done.note


@pytest.mark.parametrize("whole", [True, False])
def test_a_passing_gate_that_cannot_be_scored_again(whole: bool) -> None:
    """A metric the item passed must keep its verdict too. A plain retry that fails another
    metric anyway is a fail, so the search goes on; one that would pass stops it."""
    fine = {"n": 1, "mean": -0.01, "min": -0.01, "lowest": []}
    rec = _cut_off(metadata={"logprobs": fine})
    found = Finding(
        failure_type=FailureType.TRUNCATION,
        confidence=0.9,
        evidence=[Evidence(detector="truncation", detail="cut")],
    )
    metrics = [get_metric("confidence:0.5"), get_metric("exact_match")]
    done = fix_item(
        rec, "complete", metrics, Diagnosis(record_id=rec.id, findings=[found]), _Model(whole)
    )
    assert done.fix is None
    assert bool(done.tried) is not whole


# --- retrieval ---


def _value(metric: str, chunks: Any, relevant: Any) -> float | None:
    return get_metric(metric).score(record("Q", "A", chunks, relevant=relevant)).value


def test_repeats_and_repeated_labels() -> None:
    a, b = {"id": "a", "text": "first"}, {"id": "b", "text": "second"}
    assert _value("recall", [a, a, b], ["a", "b"]) == 1.0
    assert _value("recall@2", [a, a, b], ["a", "b"]) == 0.5
    assert _value("recall", [a], ["a", "a"]) == 1.0  # one gold passage, listed twice
    assert _value("ndcg", [a, b], ["a", "b"]) == pytest.approx(1.0)
    assert _value("ndcg", [a, a, b], {"a": 2, "b": 1}) < 1
    assert _value("precision", [a, a], ["a"]) == 1.0


def test_two_parts_of_one_gold_passage_count_once() -> None:
    gold = "The library closes at 18:00 on weekdays and at 14:00 on Saturdays."
    parts = ["The library closes at 18:00 on weekdays", "and at 14:00 on Saturdays."]
    assert _value("recall", parts, [gold, "Another long gold passage, never retrieved."]) == 0.5
    assert _value("ndcg", parts, [gold]) == pytest.approx(1.0)


def test_short_text_matches_only_exactly_and_never_steals_an_id() -> None:
    assert _value("hit", ["Paris is in France, they say."], ["Paris is"]) == 0.0
    chunks = [{"id": "x", "text": "b"}, {"id": "b", "text": "other"}]
    assert _value("mrr", chunks, ["b"]) == 0.5


def test_zero_ids_from_every_shape() -> None:
    doc = SimpleNamespace(page_content="t", metadata={"id": 0}, id=None)
    nested = {"text": "t", "metadata": {"id": 0}}
    assert [c.id for c in to_chunks([{"id": 0, "text": "t"}, nested, doc])] == ["0"] * 3
    assert to_chunks([{"id": "", "text": "t"}])[0].id is None


# --- tool calls ---


def _calls(*args: Any) -> CallRecord:
    return CallRecord(
        response_text="",
        tool_calls=[{"type": "function", "function": {"name": "f", "arguments": a}} for a in args],
    )


def _want(**args: Any) -> dict[str, Any]:
    return {"name": "f", "arguments": args}


def test_overlapping_alternatives_are_assigned_one_to_one() -> None:
    either = _want(x={"any_of": ["Paris", "Rome"]})
    for calls in (_calls({"x": "Paris"}, {"x": "Rome"}), _calls({"x": "Rome"}, {"x": "Paris"})):
        assert check_call(calls, [either, _want(x="Paris")])[0]
        assert check_call(calls, [_want(x="Paris"), either])[0]


def test_the_miss_named_is_the_call_that_fits_nothing() -> None:
    ok, why, cause, _ = check_call(
        _calls({"x": "Oslo"}, {"x": "Rome"}), [_want(x="Rome"), _want(x="Paris")]
    )
    assert not ok and cause == "bad_arguments" and "'Oslo', expected 'Paris'" in why
    ok, why, cause, _ = check_call(_calls({"x": "Rome"}), [_want(x="Rome"), _want(x="Paris")])
    assert not ok and cause == "wrong_tool" and "2 times" in why


@pytest.mark.parametrize(
    ("want", "got", "same"),
    [
        (True, True, True),
        (False, 0, False),
        ([1], [True], False),
        (250, "250", True),
        (3, 3.0, True),
        (0.3, 0.1 + 0.2, True),
        (9007199254740993, "9007199254740992", False),
        (9007199254740993, 9007199254740992.0, False),
        (10**400, 10**400, True),
        (10**400, 1.5, False),
        (5, "five", False),
    ],
)
def test_argument_values(want: Any, got: Any, same: bool) -> None:
    assert check_call(_calls({"x": got}), _want(x=want))[0] is same


@pytest.mark.parametrize("raw", ['{"x": NaN}', '{"x": -Infinity}'])
def test_invalid_constants_in_arguments(raw: str) -> None:
    assert check_call(_calls(raw), _want())[2] == "bad_arguments"


# --- reading the answer ---


@pytest.mark.parametrize(
    ("text", "letter"),
    [
        (r"\boxed{B}. Wait, the answer is C.", "C"),
        ("Answer: A. Correction: B", "B"),
        ("Answer: A. Actually, it is C.", "C"),
        (r"\boxed{B} Option A is wrong.", "B"),
        ("The answer is B. Option A is incorrect.", "B"),
        ("Answer: B. The symbol for carbon is C.", "B"),
        ("Answer: B. Actually, a good question.", "B"),
        ("Answer: A. No, it should be B.", "B"),
        ("Answer: A. I'll change my answer to (C).", "C"),
        ("Answer: B. No A or C fits.", "B"),
        ("Answer: B, not option A.", "B"),
        ("Answer: B. We can rule out option C.", "B"),
        ("Answer: B. Option (A) isn't right.", "B"),
        ("Answer: B. Option C cannot be true.", "B"),
        ("Option A is not wrong.", "A"),
        ("(A) is wrong.", None),
        ("I don't think it is A.", None),
        ("I don\u2019t think the answer is A.", None),
        ("You can never pick A.", None),
        ("Answer: B. I wouldn't go with A.", "B"),
        ("(A) is obviously incorrect.", None),
    ],
)
def test_the_last_commitment_wins(text: str, letter: str | None) -> None:
    assert extract_choice(text) == letter


@pytest.mark.parametrize(
    ("text", "number"),
    [("It is 6.02E+23.", 6.02e23), ("about 4.2e1, roughly", 42.0), ("It is .5e1.", 5.0)],
)
def test_an_exponent_before_punctuation(text: str, number: float) -> None:
    assert extract_number(text) == number


@pytest.mark.parametrize("metric", ["f1", "exact_match", "contains", "choice", "number"])
def test_no_references_is_not_a_miss(metric: str) -> None:
    r = get_metric(metric).score(CallRecord(response_text="4"), [])
    assert r.value is None and r.passed is not False and r.reason
