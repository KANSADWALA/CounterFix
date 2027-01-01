"""Offline regression probes for counterfix 0.5.5. Run with pytest."""

import counterfix as cf
from counterfix.detect.retrieval import record
from counterfix.evals.metrics import get_metric


def call(prompt="Answer", answer="ok", **kw):
    return cf.CallRecord(
        model="fake", messages=[cf.Message(role="user", content=prompt)], response_text=answer, **kw
    )


def failures(r):
    return [f.failure_type.value for f in cf.diagnose(r, judge=False).model_failures]


def test_duplicate_recall():
    r = record("Q", "A", [{"id": "a", "text": "first"}] * 2, relevant=["a", "b"])
    assert get_metric("recall").score(r).value == 0.5


def test_ndcg_range():
    r = record("Q", "A", [{"id": "a", "text": "first"}] * 2, relevant=["a"])
    assert get_metric("ndcg").score(r).value <= 1


def test_short_passage():
    r = record("Q", "A", ["Paris is in France."], relevant=["Paris is in France."])
    assert get_metric("hit").score(r).value == 1


def test_zero_id():
    r = record("Q", "A", [{"id": 0, "text": "first"}], relevant=[0])
    assert get_metric("hit").score(r).value == 1


def test_choice_correction():
    assert get_metric("choice").score(call(answer=r"Answer: A. Correction: \boxed{B}"), "B").passed


def test_number_punctuation():
    assert get_metric("number").score(call(answer="The answer is 4.2e1."), "42").passed


def test_empty_refs():
    assert get_metric("f1").score(call(), []).value is None


def test_negation():
    assert not failures(call("Please do not return JSON. Use plain text.", "Paris"))


def test_tool_json():
    r = call(
        answer=None,
        finish_reason="tool_calls",
        params={
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "calc",
                        "parameters": {
                            "type": "object",
                            "properties": {"x": {"type": "number"}},
                        },
                    },
                }
            ]
        },
        tool_calls=[
            {
                "id": "1",
                "type": "function",
                "function": {"name": "calc", "arguments": '{"x":NaN}'},
            }
        ],
    )
    assert failures(r), "Invalid JSON tool arguments went undetected"


class Model:
    name = "fake:m"

    def complete(self, messages, **params):
        return cf.CallRecord(
            model="fake",
            messages=messages,
            params=params,
            response_text="complete",
            finish_reason="stop",
        )


def test_broken_baseline_check():
    r = call(answer="partial", params={"max_tokens": 20}, finish_reason="length")

    def check(rec):
        if rec.response_text == "partial":
            return False
        if rec.params["max_tokens"] == 20:
            raise RuntimeError("scorer unavailable")
        return True

    result = cf.fix(r, caller=Model(), judge=False, check=check, profile=None)
    assert result.fix is None, result.explain()


def tool_record(*values):
    return call(
        answer=None,
        finish_reason="tool_calls",
        tool_calls=[
            {"type": "function", "function": {"name": "lookup", "arguments": {"x": v}}}
            for v in values
        ],
    )


def expected(x):
    return {"name": "lookup", "arguments": {"x": x}}


def test_parallel_tool_order():
    assert (
        get_metric("tool_call")
        .score(tool_record("Paris", "Rome"), [expected("Rome"), expected("Paris")])
        .passed
    )


def test_tool_boolean():
    assert not get_metric("tool_call").score(tool_record(True), expected(1)).passed


def test_large_tool_id():
    assert (
        not get_metric("tool_call")
        .score(tool_record(9007199254740993), expected(9007199254740992))
        .passed
    )


def test_fix_respects_no_json():
    class FormatModel:
        name = "fake:m"

        def complete(self, messages, **params):
            answer = '{"answer":"Paris"}' if "response_format" in params else "Paris"
            return cf.CallRecord(
                model="fake",
                messages=messages,
                params=params,
                response_text=answer,
                finish_reason="stop",
            )

    r = call(
        "Name the capital of France. Please do not return JSON. Use plain text.",
        "Paris",
        finish_reason="stop",
    )
    result = cf.fix(r, caller=FormatModel(), judge=False, profile=None)
    assert result.fix is None, result.explain()


def test_rerun_has_own_confidence():
    r = call(
        answer="partial",
        params={"max_tokens": 20},
        finish_reason="length",
        metadata={"logprobs": {"n": 1, "mean": -0.01, "min": -0.01, "lowest": []}},
    )
    seen = []

    def check(rec):
        if rec.response_text == "complete":
            seen.append(get_metric("confidence").score(rec).value)
        return False

    cf.fix(r, caller=Model(), judge=False, check=check, profile=None)
    assert seen and all(value is None for value in seen), seen
