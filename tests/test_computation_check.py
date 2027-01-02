"""The F8 computation check (0.5.8): a calculation the judge did not give, or gave only as a
result, is "not checked" and never "nothing wrong"; values that are only copied need none."""

from __future__ import annotations

import json
import time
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
        ("Put the phone in JSON: +91 98765 43210", {"phone": "+91 98765 43210"}),
        ("Extract the customer ID as JSON: INV-00482", {"id": "INV-00482"}),
        ("Extract the ID as JSON: 9007199254740993", {"id": 9007199254740993}),
        ("Extract the price as JSON: 1,299.50", {"price": 1299.5}),
        ('JSON with keys "apples" and "pears": 3, 12', {"apples": 3, "pears": 12}),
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
    ("prompt", "values"),
    [  # correct copies, but the request holds words or signs that could ask for more
        ("As JSON: 3 apples, 12 pears", {"apples": 3, "pears": 12}),
        ("Extract the price as JSON: Lamp, $1299.50", {"price": 1299.5}),
        ("Put the phone number in JSON: 98765", {"phone": 98765}),
    ],
)
def test_when_it_is_not_clear_that_copying_is_all_the_answer_is_not_checked(
    prompt: str, values: Any
) -> None:
    assert check(prompt, json.dumps(values), expression=str(values)) == "not checked"
    assert check(prompt, json.dumps(values), label="not_computable") == "ok"  # as usual


@pytest.mark.parametrize(
    ("prompt", "wrong"),
    [  # the judge writes down the model's own wrong answer
        ("Return 12/3 as JSON with key result.", {"result": 12}),
        ("Return 12-3 as JSON with key result.", {"result": 12}),
        ("Return 12-3 as JSON with key value.", {"value": "12-3"}),
        ("Return 12*3 as JSON with keys a and b.", {"a": 12, "b": 3}),
        ("Return 29 squared as JSON with key value.", {"value": 29}),
        ("Return 29 as JSON with key squared.", {"squared": 29}),
        ("Return the age 29 as JSON with key ageInMonths.", {"ageInMonths": 29}),
        ("Return the opposite of 29 as JSON with key opposite.", {"opposite": 29}),
        ("Return the price 5 as JSON with key cents.", {"cents": 5}),
        ("Return JSON with key value: 12, 17", {"value": 17}),
        ("Return JSON with keys items and all: 12, 17", {"items": [12, 17], "all": 12}),
        ("Return the list as JSON, sorted: 9, 4, 7", [9, 4, 7]),
        ("Return 1e3 as JSON with key value.", {"value": 1}),
        ("Return double 29 as JSON with key value.", {"value": "double 29"}),
        ("Return 29! as JSON with key value.", {"value": 29}),
        ("Return -29 as JSON with key value.", {"value": 29}),
        ("Return true JSON with key value: 29", {"value": True}),
    ],
)
def test_a_wrong_answer_the_judge_repeats_is_never_accepted(prompt: str, wrong: Any) -> None:
    for written in (str(wrong), json.dumps(wrong), f"str({wrong!r})"):
        assert check(prompt, json.dumps(wrong), expression=written) == "not checked"


def test_a_copied_id_must_match_to_the_last_digit() -> None:
    prompt = "Extract the ID as JSON: 9007199254740992"
    off_by_one = '{"id": 9007199254740993}'
    assert check(prompt, off_by_one, expression="{'id': 9007199254740992}") == "not checked"
    result = search(prompt, off_by_one, expression="{'id': 9007199254740992}")
    assert result.fix is None, result.explain()


@pytest.mark.parametrize("number", ["29", "29.0", "2.9e1", "2.9E+1"])
def test_the_same_number_written_another_way_is_the_same(number: str) -> None:
    answer = '{"age": ' + number + "}"
    assert check("Extract age 29 as JSON", answer, expression="{'age': 29}") == "ok"
    assert check("Add 12 and 17, JSON", answer, expression="12 + 17", field="age") == "ok"


@pytest.mark.parametrize(
    ("answer", "field", "outcome"),
    [
        ('{"total": 29}', "", "ok"),
        ('{"total": 28}', "", "wrong"),
        ('{"total": 28, "id": 29}', "", "wrong"),  # the prompt names the key
        ('{"total": 28, "id": 29}', "total", "wrong"),
        ('{"total": 29, "id": 5}', "total", "not checked"),  # where does the 5 come from?
        ('{"a": 12, "b": 17, "total": 29}', "total", "ok"),
        ('{"a": 12, "b": 17, "total": 29}', "", "ok"),
        ('{"id": 29}', "", "not checked"),  # no "total" at all
        ('{"Total": 29}', "total", "not checked"),
        ('{"total": 29}', "id", "not checked"),  # the judge contradicts the prompt
        ("[29]", "", "not checked"),
        ('{"total": 29, "difference": 12}', "total", "not checked"),
        ('{"total": 29} or really 28', "total", "not checked"),
        ('{"total": 1e999999999}', "total", "not checked"),
        ('{"total": "not 29"}', "total", "not checked"),
        ('{"total": "12 or 29"}', "total", "not checked"),
        ('{"total": "29 thousand"}', "total", "not checked"),
        ('{"total": "28"}', "total", "wrong"),
        ('{"total": "29"}', "total", "ok"),
        ('{"total": "29.0"}', "total", "ok"),
        ('{"total": 2.9e1}', "total", "ok"),
        ('{"total": true}', "total", "wrong"),
        ('{"total": 29, "note": "12 + 17 = 29"}', "total", "ok"),
        ('{"total": 28, "note": "12 + 17 = 29"}', "total", "wrong"),
        ('{"total": "28, or 29"}', "total", "not checked"),
        ('{"total": null}', "total", "wrong"),
        ('{"result": {"total": 29}}', "total", "ok"),
        ('[{"total": 29}, {"total": 28}]', "total", "not checked"),
        ('{"total": 29, "total": 28}', "total", "not checked"),
        ('{"id": 29}', "total", "not checked"),
        ('```json\n{"total": 28, "id": 29}\n```', "total", "wrong"),
        ('Here it is: {"total": 28, "id": 29}', "total", "wrong"),
        ('{"total": 29, "even": true}', "total", "not checked"),
    ],
)
def test_the_result_must_stand_in_its_own_json_field(answer: str, field: str, outcome: str) -> None:
    assert check(MATHS, answer, expression="12 + 17", field=field) == outcome


@pytest.mark.parametrize(
    "sham", ["+28", "- -28", "28 + 0", "0 + 28", "28 * 1", "max(28)", "round(28.0)", "sum([28])"]
)
def test_a_result_dressed_up_as_a_calculation_is_not_trusted(sham: str) -> None:
    assert check(MATHS, '{"total": 28}', expression=sham) == "not checked"


def test_a_word_dressed_up_as_a_calculation_is_not_trusted() -> None:
    prompt = "Write 'abc' backwards. How many letters stay in place?"
    assert check(prompt, "bca", expression="'bca'.strip()") == "not checked"
    assert check(prompt, "cba", expression="'abc'[::-1]") == "ok"


def test_big_results_are_compared_exactly() -> None:
    prompt = "What is 9007199254740992 + 1?"
    assert check(prompt, "9007199254740993", expression="9007199254740992 + 1") == "ok"
    assert check(prompt, "9007199254740992", expression="9007199254740992 + 1") == "wrong"
    assert check("What is 2 ** 900?", "2", expression="2 ** 900") == "wrong"
    assert check("What is 1 / 0.0?", "0", expression="1e308 * 10") == "not checked"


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
    field = next(iter(json.loads(right))) if right.startswith("{") else ""
    assert check(prompt, right, expression=calculation, field=field) == "ok"
    assert check(prompt, wrong, expression=calculation, field=field) == "wrong"
    if field:  # neither the prompt nor the judge says which key holds the result
        assert check(prompt, right, expression=calculation) == "not checked"


def test_a_yes_or_no_result_the_answer_cannot_be_compared_with_is_not_checked() -> None:
    prompt = "Is 0.1 + 0.2 equal to 0.3 in Python? JSON with key equal."
    said = {"expression": "0.1 + 0.2 == 0.3"}
    assert check(prompt, "0.1 + 0.2 makes 0.3", **said) == "not checked"
    assert check(prompt, '{"equal": "perhaps"}', **said) == "not checked"
    assert check(prompt, '{"equal": true}', **said) == "wrong"
    assert check(prompt, '{"equal": false}', **said) == "ok"
    result = search(prompt, '{"equal": true}', expression="0.1 + 0.2 == 0.3")
    assert result.fix is None, result.explain()
    assert check(prompt, "No, it is not.", expression="0.1 + 0.2 == 0.3") == "ok"
    assert check(prompt, "Yes, it is.", expression="0.1 + 0.2 == 0.3") == "wrong"


def test_an_amount_the_judge_cannot_work_out_is_not_checked() -> None:
    # a live judge said "not_computable" here (2027-01-02), and the wrong 30 passed
    prompt = 'How many days are there from 2027-01-02 to 2027-01-30? JSON with key "days".'
    assert check(prompt, '{"days": 30}', label="not_computable") == "not checked"
    assert check("How many days has a week? 1 word", "Seven", label="not_computable") == "ok"


def test_the_judge_is_told_that_copying_is_not_a_calculation() -> None:
    from counterfix.judges.tasks import computation

    record = CallRecord(messages=[Message(role="user", content=COPY)], response_text=PRIYA)
    said = computation(record).instructions
    assert "copied" in said and "never write only its result" in said


@pytest.mark.parametrize(
    ("value", "outcome"),
    [
        ("pmal", "ok"),
        ("pmalx", "not checked"),
        ("not pmal", "not checked"),
        ("PMAL", "not checked"),
        ("lamp", "wrong"),
    ],
)
def test_a_text_result_must_be_the_whole_field(value: str, outcome: str) -> None:
    prompt = 'Return JSON with key "reversed" for the word lamp, reversed.'
    answer = json.dumps({"reversed": value})
    assert check(prompt, answer, expression="'lamp'[::-1]", field="reversed") == outcome


@pytest.mark.parametrize(
    ("value", "outcome"),
    [
        (1234567, "ok"),
        ("1,234,567", "ok"),
        ("$1,234,567", "ok"),
        ("\u20ac1,234,567", "not checked"),
    ],
)
def test_usual_number_formats_are_accepted_in_a_field(value: Any, outcome: str) -> None:
    prompt = "What is $1,234,560 + 7? JSON with key sum."
    assert check(prompt, json.dumps({"sum": value}), expression="1234560 + 7") == outcome


@pytest.mark.parametrize(
    ("prompt", "written", "answer"),
    [
        ("Return JSON with key id: 1", {"id": 1}, {"id": True}),
        ("Return JSON with key id: 0", {"id": 0}, {"id": False}),
        ("Return JSON with key list: 1, 0", {"list": [1, 0]}, {"list": [True, False]}),
        ("Return JSON with key user: id 1", {"user": {"id": 1}}, {"user": {"id": True}}),
    ],
)
def test_true_and_false_are_not_copies_of_1_and_0(prompt: str, written: Any, answer: Any) -> None:
    assert check(prompt, json.dumps(written), expression=str(written)) == "ok"
    assert check(prompt, json.dumps(answer), expression=str(written)) == "not checked"


@pytest.mark.parametrize(
    "prompt",
    [
        MATHS,
        "What is 348 + 277?",
        "Return 12/3 as JSON with key result.",
        "Return 12-3 as JSON with key result.",
        "What is 91 - 46?",
        "What is seventeen plus twenty-six?",
        "Multiply 27 by 43.",
        "Divide 924 by 12.",
        "Add 105 and 96",
        "What is 15% of 240?",
        "What is the average of 14, 22 and 30?",
        "Return 29 squared as JSON",
        "What is twelve squared?",
        "Write the word planet backwards.",
        "How many letters are in the word lamp?",
    ],
)
def test_clear_arithmetic_called_not_computable_is_not_checked(prompt: str) -> None:
    assert check(prompt, "28", label="not_computable") == "not checked"


@pytest.mark.parametrize(
    "prompt",
    [
        COPY,
        "Extract the date as JSON: 2027-01-02",
        "Extract the date as JSON: 02/01/2027",
        "Put the phone in JSON: +91 98765 43210",
        "Extract the phone: 555-1234",
        "Summarise pages 10-20 in 3 sentences.",
        "Extract the total from this receipt: tax 5, total 45",
        "Extract the discount: 25% today only",
        "Add a title and write 2 paragraphs about cats.",
        "We offer 24/7 support. Translate to French in 1 line.",
        "Resize notes: the image is 1920x1080.",
        "Name three films released in 1999.",
    ],
)
def test_other_prompts_with_numbers_need_no_calculation(prompt: str) -> None:
    assert check(prompt, "some answer", label="not_computable") == "ok"


@pytest.mark.parametrize(
    "piece",
    ["1", "1,", "1 ", " ", "what is ", "calculate ", "sum of ", "divide ", "key ", "-", "1*"],
)
def test_long_prompts_are_read_quickly(piece: str) -> None:
    from counterfix.detect.computed import needs_calculation, the_requested_key

    start = time.perf_counter()
    for text in (piece * 20_000, "key" + piece * 20_000, "add 1" + piece * 20_000):
        needs_calculation(text)
        the_requested_key(text)
    assert time.perf_counter() - start < 5
