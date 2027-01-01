"""Run with pytest against PR #4. All callers are offline."""

from itertools import product

import pytest

import counterfix as cf
from counterfix.detect.fmt import asks_for_json
from counterfix.evals.metrics.extract import extract_choice


class Caller:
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
        "If the answer is Paris, do not return JSON.",
        "If the answer is Paris, do not use Markdown or return JSON.",
        "If the answer is Paris, do not include explanations or respond in JSON.",
    ],
)
def test_conditional_plain_text(instruction):
    caller = Caller()
    prompt = f"Name the capital of France. {instruction} Use plain text."
    original = caller.complete([cf.Message(role="user", content=prompt)])
    result = cf.fix(original, caller=caller, judge=False, profile=None)
    assert result.fix is None, result.explain()
    assert not asks_for_json(instruction)


def test_choice_controls():
    for neg, verb in product(
        [
            "I don't",
            "I wouldn't",
            "I can't",
            "I won't",
            "I didn't",
            "I do not",
            "I would not",
            "I cannot",
        ],
        ["choose", "pick", "select", "go with"],
    ):
        assert extract_choice(f"{neg} {verb} A.") is None


def test_positive_controls():
    for prompt in [
        "If you are not sure, return JSON.",
        "Do not explain, return JSON.",
        "Do not use Markdown. Return JSON.",
        "Use JSON format for the answer.",
    ]:
        assert asks_for_json(prompt), prompt
