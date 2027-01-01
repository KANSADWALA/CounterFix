"""Independent offline probes for CounterFix PR 4, fd9b81f."""

import pytest

import counterfix as cf
from counterfix.evals.metrics import get_metric


class Model:
    name = "fake:m"

    def complete(self, messages, **params):
        return cf.CallRecord(
            model="fake",
            messages=messages,
            params=params,
            response_text=('{"answer":"Paris"}' if "response_format" in params else "Paris"),
            finish_reason="stop",
        )


@pytest.mark.parametrize(
    "instruction",
    [
        "Do not use Markdown or return JSON.",
        "Do not use Markdown or respond in JSON.",
        "Do not use Markdown or output JSON.",
        "Do not use Markdown. Do not return JSON.",
        "Do not include code or return JSON.",
    ],
)
def test_plain_text(instruction):
    m = Model()
    r = m.complete(
        [
            cf.Message(
                role="user",
                content=f"Name the capital of France. {instruction} Use plain text.",
            )
        ]
    )
    result = cf.fix(r, caller=m, profile=None, judge=False)
    assert result.fix is None, result.explain()
    assert not cf.diagnose(r, judge=False).model_failures


@pytest.mark.parametrize(
    "prompt",
    ["Return JSON.", "Use JSON format for the answer.", "Do not explain, return JSON."],
)
def test_json_request(prompt):
    r = Model().complete([cf.Message(role="user", content=prompt)])
    assert "F2" in [f.failure_type.value for f in cf.diagnose(r, judge=False).model_failures]


@pytest.mark.parametrize(
    "text",
    [
        "Do not pick A.",
        "Don't pick A.",
        "I do not choose A.",
        "I don't choose A.",
        "I wouldn't choose A.",
        "I didn't select A.",
        "Answer: B. I don't choose option A.",
        "Answer: B. Option (A) is wrong.",
        "Answer: B. " + chr(92) + "boxed{A} is wrong.",
    ],
)
def test_rejected_a(text):
    r = cf.CallRecord(response_text=text)
    assert not get_metric("choice").score(r, "A").passed


class VariableModel:
    name = "fake:m"

    def __init__(self, missing):
        self.missing = missing
        self.n = 0

    def complete(self, messages, **params):
        whole = params["max_tokens"] > 20
        self.n += int(whole)
        omit = whole and self.n == self.missing
        return cf.CallRecord(
            model="fake",
            messages=messages,
            params=params,
            response_text="complete" if whole else "partial",
            finish_reason="stop" if whole else "length",
            metadata=(
                {} if omit else {"logprobs": {"n": 1, "mean": -0.01, "min": -0.01, "lowest": []}}
            ),
        )


@pytest.mark.parametrize("missing", [None, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("reverse", [True, False])
def test_one_missing_score(missing, reverse):
    metrics = ["exact_match", "confidence:0.5"]
    if reverse:
        metrics.reverse()
    run = cf.evaluate(
        [{"question": "List the planets", "answer": "complete"}],
        model=VariableModel(missing),
        params={"max_tokens": 20},
        metrics=metrics,
        fix=1,
        judge=False,
    )
    result = run.items[0].fix
    assert result is not None
    assert result.tried[0].verified == (missing is None), result
    if missing is not None:
        assert "confidence could not be scored" in result.tried[0].why_not
        assert result.fix is None or result.fix.name != result.tried[0].name


@pytest.mark.parametrize("crash_at", range(1, 7))
def test_exception_on_each_retry(crash_at):
    model = VariableModel(None)
    original = model.complete([cf.Message(role="user", content="List the planets")], max_tokens=20)
    seen = 0

    def check(r):
        nonlocal seen
        if r is original:
            return False
        seen += 1
        if seen == crash_at:
            raise RuntimeError("scorer unavailable")
        return r.response_text == "complete"

    result = cf.fix(original, caller=model, check=check, profile=None, judge=False)
    assert seen == crash_at and not result.attempts and "scorer unavailable" in result.stopped
