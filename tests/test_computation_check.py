"""The F8 computation check (0.5.8): a calculation the judge did not give, or gave only as a
result, is "not checked" and never "nothing wrong"; values that are only copied need none."""

from __future__ import annotations

import json
from typing import Any

import pytest

import counterfix as cf
from counterfix import CallRecord, Message
from counterfix.core.config import Config
from counterfix.core.detector import CheckUnavailable
from counterfix.detect.judged import ComputationCheck
from counterfix.judges.llm import LLMJudge

COPY = 'Return the user as JSON with keys "name" and "age": Priya, 29.'
PRIYA = '{"name": "Priya", "age": 29}'
MATHS = "Calculate 12 + 17 and return JSON with key total."


class Checker:
    """A judge model that answers every other question with "fine"."""

    name = "gemini:gemini-test-judge"

    def __init__(self, **fields: Any) -> None:
        self.fields = {"label": "computable", **fields}

    def complete(self, messages: Any, **params: Any) -> CallRecord:
        text = messages[-1]["content"]
        fine = ("answered", "appropriate", "supported", "no_false_premise", "clear", "followed")
        reply: dict[str, Any] = {"confidence": 0.95, "reason": "scripted"}
        if '"not_computable"' in text:
            reply.update(self.fields)
        else:
            reply["label"] = next(label for label in fine if f'"{label}"' in text)
        return CallRecord(model="gemini-test-judge", response_text=json.dumps(reply))


class Target:
    """Broken JSON to the prompt as it is, ``answer`` once anything is changed."""

    def __init__(self, prompt: str, answer: str) -> None:
        self.prompt, self.answer = prompt, answer

    def complete(self, messages: Any, **params: Any) -> CallRecord:
        sent = [m if isinstance(m, Message) else Message.model_validate(m) for m in messages]
        same = len(sent) == 1 and sent[0].content == self.prompt and not params
        return CallRecord(
            model="qwen-test-1",
            messages=sent,
            params=params,
            response_text="Here it is: {" if same else self.answer,
            finish_reason="stop",
        )


def search(prompt: str, answer: str, **fields: Any) -> cf.FixResult:
    model = Target(prompt, answer)
    original = model.complete([{"role": "user", "content": prompt}])
    judge = LLMJudge(Checker(**fields))
    return cf.fix(original, caller=model, judge=judge, max_runs=24, profile=None)


def check(prompt: str, answer: str, **fields: Any) -> str:
    """ "ok", "wrong" or "not checked"."""
    record = CallRecord(messages=[Message(role="user", content=prompt)], response_text=answer)
    try:
        found = ComputationCheck(LLMJudge(Checker(**fields))).check(record, Config())
    except CheckUnavailable:
        return "not checked"
    return "wrong" if found else "ok"


NO_CALCULATION = [
    {},
    {"expression": None},
    {"expression": ""},
    {"expression": "  "},
    {"expression": []},
    {"expression": "''"},
    {"expression": "' '.strip()"},
    {"expression": "n/a"},
    {"expression": "12 +"},
    {"expression": "28"},  # the judge's own (wrong) sum: it must never be trusted
    {"expression": "-28"},
    {"expression": "str(28)"},
    {"expression": {"total": 28}},
    {"expression": '{"total": 28}'},
    {"expression": "str({'total': 28})"},
    {"expression": "json.dumps({'total': 28})"},
    {"expression": "[12, 17]"},  # only copied, but the request asks for more
]


@pytest.mark.parametrize("fields", NO_CALCULATION)
def test_a_wrong_sum_is_never_verified_without_a_calculation(fields: dict[str, Any]) -> None:
    result = search(MATHS, '{"total": 28}', **fields)
    assert result.fix is None, result.explain()
    assert result.status == "insufficient_evidence"
    assert "could not check computation (" in result.explain()  # and it says why


@pytest.mark.parametrize("fields", NO_CALCULATION)
def test_diagnose_says_the_sum_was_not_checked(fields: dict[str, Any]) -> None:
    assert check(MATHS, '{"total": 28}', **fields) == "not checked"


@pytest.mark.parametrize(("total", "verified"), [(28, False), (29, True)])
def test_a_real_calculation_inside_json_is_still_checked(total: int, verified: bool) -> None:
    result = search(MATHS, json.dumps({"total": total}), expression="12 + 17")
    assert (result.fix is not None) is verified, result.explain()


@pytest.mark.parametrize(
    "fields",
    [
        {"label": "not_computable"},
        {"expression": PRIYA},
        {"expression": "str({'name': 'Priya', 'age': 29})"},  # what a live judge wrote
        {"expression": {"name": "Priya", "age": 29}},
        {"expression": "29"},
    ],
)
def test_json_with_an_age_in_it_can_be_verified(fields: dict[str, Any]) -> None:
    result = search(COPY, PRIYA, **fields)
    assert result.status == "verified", result.explain()


@pytest.mark.parametrize(
    ("prompt", "values"),
    [
        ("Turn into JSON: name Priya, age 29", {"name": "Priya", "age": 29}),
        ("Give the date as JSON: 2027-01-02", {"date": "2027-01-02"}),
        ("Put the phone number in JSON: +91 98765 43210", {"phone": "+91 98765 43210"}),
        ("Extract the ID from: order INV-00482, paid", {"id": "INV-00482"}),
        ("Extract the price as JSON: Lamp, $1,299.50", {"price": 1299.5}),
        ("As JSON: 3 apples, 12 pears", {"apples": 3, "pears": 12}),
        ("As a JSON list: 4, -7, 19", [4, -7, 19]),
    ],
)
def test_copied_values_need_no_calculation(prompt: str, values: Any) -> None:
    written = str(values)
    assert check(prompt, json.dumps(values), expression=written) == "ok"
    assert check(prompt, json.dumps(values), label="not_computable") == "ok"
    # an answer without them is not waved through
    assert check(prompt, '{"value": "something else"}', expression=written) == "not checked"


@pytest.mark.parametrize(
    ("prompt", "answer", "written"),
    [
        ("Return JSON with the larger of 12 and 17", '{"max": 12}', "{'max': 12}"),
        ("Who is older: Priya, 29, or Sam, 31? JSON", '{"older": "Priya"}', "{'older': 'Priya'}"),
        ("How old is Priya in 2030, born 1997? JSON", '{"age": 1997}', "{'age': 1997}"),
        ("Lamp $40, 25% off. Price as JSON", '{"price": 40}', "{'price': 40}"),
        ("3 boxes of 12 eggs. How many eggs? JSON", '{"eggs": 12}', "{'eggs': 12}"),
        ("Sort as JSON: 9, 4, 7", "[9, 4, 7]", "[9, 4, 7]"),
        ("Days between 2027-01-02 and 2027-01-09, JSON", '{"days": 9}', "{'days': 9}"),
    ],
)
def test_a_request_for_more_than_copying_needs_a_calculation(
    prompt: str, answer: str, written: str
) -> None:
    assert check(prompt, answer, expression=written) == "not checked"


@pytest.mark.parametrize(
    ("prompt", "calculation", "right", "wrong"),
    [
        ("3 boxes of 12 eggs, as JSON", "3 * 12", '{"eggs": 36}', '{"eggs": 35}'),
        ("Lamp $40, 25% off. Price as JSON", "40 * 0.75", '{"price": 30}', '{"price": 15}'),
        ("Age in 2030, born 1997? JSON", "2030 - 1997", '{"age": 33}', '{"age": 32}'),
        ("The larger of 9.11 and 9.9", "max(9.11, 9.9)", "9.9", "9.11"),
        ("How many r in strawberry?", "'strawberry'.count('r')", "3", "2"),
        ("What is twelve plus five?", "12 + 5", "17", "18"),
    ],
)
def test_calculations_are_checked_as_before(
    prompt: str, calculation: str, right: str, wrong: str
) -> None:
    assert check(prompt, right, expression=calculation) == "ok"
    assert check(prompt, wrong, expression=calculation) == "wrong"


def test_a_yes_or_no_result_the_answer_cannot_be_compared_with_is_not_checked() -> None:
    prompt = "Is 0.1 + 0.2 equal to 0.3 in Python? JSON with key equal."
    assert check(prompt, '{"equal": true}', expression="0.1 + 0.2 == 0.3") == "not checked"
    result = search(prompt, '{"equal": true}', expression="0.1 + 0.2 == 0.3")
    assert result.fix is None, result.explain()
    assert check(prompt, "No, it is not.", expression="0.1 + 0.2 == 0.3") == "ok"
    assert check(prompt, "Yes, it is.", expression="0.1 + 0.2 == 0.3") == "wrong"


def test_the_judge_is_told_that_copying_is_not_a_calculation() -> None:
    from counterfix.judges.tasks import computation

    record = CallRecord(messages=[Message(role="user", content=COPY)], response_text=PRIYA)
    said = computation(record).instructions
    assert "copied" in said and "never write only its result" in said
