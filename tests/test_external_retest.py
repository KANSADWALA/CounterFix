"""Offline CounterFix follow-up probes against e2a083c. Run with pytest."""

import pytest

import counterfix as cf
from counterfix.evals.metrics import get_metric


class FormatModel:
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
        "Please do not return JSON.",
        "Do not output in JSON.",
        "Never answer in JSON.",
        "Do not format your answer as JSON.",
    ],
)
def test_plain_text_request(instruction):
    model = FormatModel()
    original = model.complete(
        [
            cf.Message(
                role="user",
                content=f"Name the capital of France. {instruction} Use plain text.",
            )
        ]
    )
    result = cf.fix(original, caller=model, judge=False, profile=None)
    assert result.fix is None, result.explain()
    assert not cf.diagnose(original, judge=False).model_failures


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Option A is wrong.", None),
        ("Option (A) is wrong.", None),
        ("Answer: B. Option A is clearly wrong.", "B"),
        ("The answer is A. Actually, I choose B.", "B"),
    ],
)
def test_choice(text, expected):
    record = cf.CallRecord(response_text=text, messages=[])
    metric = get_metric("choice")
    matches = [x for x in "ABCD" if metric.score(record, x).passed]
    assert matches == ([] if expected is None else [expected])


class ConfidenceModel:
    name = "fake:m"

    def __init__(self, level):
        self.level = level

    def complete(self, messages, **params):
        whole = params["max_tokens"] > 20
        lp = self.level if whole else -0.01
        metadata = {} if lp is None else {"logprobs": {"n": 1, "mean": lp, "min": lp, "lowest": []}}
        return cf.CallRecord(
            model="fake",
            messages=messages,
            params=params,
            response_text="complete" if whole else "partial",
            finish_reason="stop" if whole else "length",
            metadata=metadata,
        )


@pytest.mark.parametrize("level,should_verify", [(-0.01, True), (-3.0, False), (None, False)])
def test_required_confidence_gate(level, should_verify):
    run = cf.evaluate(
        [{"question": "List the planets", "answer": "complete"}],
        model=ConfidenceModel(level),
        params={"max_tokens": 20},
        metrics=["confidence:0.5", "exact_match"],
        fix=1,
        judge=False,
    )
    search = run.items[0].fix
    assert search is not None
    assert (search.fix is not None) == should_verify, search


def test_retrieval_against_unique_ids():
    from itertools import product
    from math import log2

    from counterfix.detect.retrieval import record

    recall, ndcg = get_metric("recall"), get_metric("ndcg")
    gold = {"0": 3, "a": 2, "b": 1}
    ideal = sum(g / log2(i + 2) for i, g in enumerate([3, 2, 1]))
    for ids in product([0, "a", "b", "c"], repeat=5):
        rec = record("Q", "A", [{"id": x, "text": "doc"} for x in ids], relevant=gold)
        expected = sum(gold.get(str(x), 0) / log2(ids.index(x) + 2) for x in set(ids))
        n = len({str(x) for x in ids} & gold.keys())
        assert recall.score(rec).value == pytest.approx(n / 3), ids
        assert ndcg.score(rec).value == pytest.approx(expected / ideal), ids


def test_parallel_calls_against_all_permutations():
    from itertools import permutations, product

    tool = get_metric("tool_call")
    choices = [(1,), (2,), (1, 2), (2, 3)]
    for values in product([1, 2, 3], repeat=3):
        rec = cf.CallRecord(
            messages=[],
            tool_calls=[{"function": {"name": "lookup", "arguments": {"id": v}}} for v in values],
        )
        for accepted in product(choices, repeat=3):
            reference = [
                {"name": "lookup", "arguments": {"id": {"any_of": list(opts)}}} for opts in accepted
            ]
            possible = any(
                all(v in opts for v, opts in zip(order, accepted, strict=True))
                for order in permutations(values)
            )
            assert tool.score(rec, reference).passed == possible, (values, accepted)


def test_retry_exception_with_new_truncation():
    """Check the unconditional stop promised in docs/your-check.md."""

    class Model:
        name = "fake:m"

        def complete(self, messages, **params):
            changed = "response_format" in params
            return cf.CallRecord(
                model="fake",
                messages=messages,
                params=params,
                response_text="{}" if changed else "{",
                finish_reason="stop" if changed else "length",
            )

    original = cf.CallRecord(
        model="fake",
        messages=[cf.Message(role="user", content="Return JSON.")],
        response_text="wrong",
        finish_reason="stop",
    )

    def check(response):
        if response.response_text == "{":
            raise RuntimeError("scorer unavailable")
        return response.response_text == "{}"

    result = cf.fix(original, caller=Model(), judge=False, profile=None, check=check)
    assert not result.attempts, result.explain()
