"""A fix is verified only on answers of one model: the one that gave the failed answer
(0.5.7). Offline: scripted models that answer as whichever model the test says."""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

import counterfix
from counterfix import CallRecord, Message
from counterfix.core.budget import Budget
from counterfix.core.caller import OpenAICompatibleCaller
from counterfix.evals.fixing import fix_item
from counterfix.evals.metrics import get_metric
from counterfix.judges.budget import counted
from counterfix.judges.llm import JudgePanel, LLMJudge
from counterfix.judges.model_names import may_be_same_model, names_a_router, same_model
from counterfix.runtime.perf import speed_fix

PROMPT = "Return the user as JSON with keys name and age: Priya, 29."
GPT, GEMMA = "openai/gpt-oss-20b", "google/gemma-4-31b-it"


def call(model: str | None, text: str = "Name: Priya", asked: str | None = None) -> CallRecord:
    return CallRecord(
        model=model,
        requested_model=asked,
        messages=[Message(role="user", content=PROMPT)],
        response_text=text,
        finish_reason="stop",
        latency_ms=900.0,
    )


class Provider:
    """The unchanged prompt fails and any change passes; ``who(changed, n)`` names the model
    that answers call ``n`` (from 1)."""

    name = "provider"

    def __init__(self, who: Callable[[bool, int], str | None]):
        self.who, self.calls = who, 0

    def complete(self, messages: Any, **params: Any) -> CallRecord:
        self.calls += 1
        changed = len(messages) > 1 or messages[0].content != PROMPT or bool(params)
        new = call(self.who(changed, self.calls), '{"name": "Priya", "age": 29}' if changed else "")
        new.response_text = new.response_text or "Name: Priya"
        new.latency_ms = 50.0 if changed else 900.0
        return new


def fix(target: Any, caller: Any, **kw: Any) -> Any:
    kw.setdefault("judge", False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return counterfix.fix(target, caller=caller, profile=None, **kw)


def test_one_model_throughout_is_still_verified_and_named() -> None:
    result = fix(call(GPT), Provider(lambda changed, n: GPT))
    assert result.status == "verified" and result.models == [GPT]


def test_a_better_model_answering_the_changes_is_not_a_fix() -> None:
    """The false VERIFIED of 0.5.6: the model made the difference, not the change."""
    result = fix(call(GPT), Provider(lambda changed, n: GEMMA if changed else GPT))
    assert result.fix is None and result.retry.observed == 6
    assert {a.status for a in result.attempts} == {"insufficient_evidence"}
    assert all(f"{GEMMA} answered" in a.unverified for a in result.attempts)
    assert not any(f.prescription and f.prescription.verified for f in result.diagnosis.findings)
    assert "not compared" in result.explain()


def test_the_failed_call_came_from_another_model_than_every_re_run() -> None:
    provider = Provider(lambda changed, n: GEMMA)
    result = fix(call(GPT), provider)
    assert result.fix is None and not result.attempts
    assert provider.calls == 1  # no more calls are spent on a comparison that cannot count
    assert GPT in result.stopped and GEMMA in result.stopped


def test_the_model_changes_midway_through_the_plain_retry() -> None:
    result = fix(call(GPT), Provider(lambda changed, n: GPT if n < 4 else GEMMA))
    assert result.fix is None and not result.attempts and result.retry.observed == 3


def test_the_model_changes_midway_through_a_change() -> None:
    result = fix(call(GPT), Provider(lambda changed, n: GPT if n < 8 else GEMMA))
    assert result.fix is None
    first = result.attempts[0]
    assert first.passed == first.observed == 1 and first.status == "insufficient_evidence"


def test_without_a_plain_retry_the_failed_call_is_still_compared() -> None:
    result = fix(call(GPT), Provider(lambda changed, n: GEMMA), check_retry=False)
    assert result.fix is None


def test_your_own_check_does_not_skip_the_model_check() -> None:
    def is_json(r: CallRecord) -> bool:
        return r.answer_text.startswith("{")

    swapped = Provider(lambda changed, n: GEMMA if changed else GPT)
    assert fix(call(GPT), swapped, check=is_json).fix is None
    assert fix(call(GPT), Provider(lambda changed, n: GPT), check=is_json).fix is not None


@pytest.mark.parametrize("original", ["openrouter/free", GEMMA])
def test_a_router_that_does_not_say_who_answered(original: str) -> None:
    result = fix(call(original), Provider(lambda changed, n: "openrouter/free"))
    assert result.fix is None and "openrouter/free" in result.stopped


def test_a_router_that_gave_every_answer_to_one_model_can_be_compared() -> None:
    target = call(GEMMA, asked="openrouter/free")
    assert fix(target, Provider(lambda changed, n: GEMMA)).fix is not None


def test_answers_that_name_no_model() -> None:
    """A custom caller may return none: allowed when no answer names one (``models`` is then
    empty), refused when only some do."""
    result = fix(call(GPT), Provider(lambda changed, n: None))
    assert result.fix is not None and result.models == []
    assert fix(call(GPT), Provider(lambda changed, n: GPT if changed else None)).fix is None
    assert fix(call(GPT), Provider(lambda changed, n: None if changed else GPT)).fix is None
    assert fix(call(None), Provider(lambda changed, n: GPT)).fix is not None


@pytest.mark.parametrize("reported", [None, "", "gpt-4o-mini-2024-07-18"])
def test_the_openai_client_path(reported: str | None) -> None:
    """A provider that omits the model is taken at the name the call asked for."""

    def create(**request: Any) -> Any:
        changed = request["messages"][0]["content"] != PROMPT or "response_format" in request
        message = SimpleNamespace(content='{"name": "P", "age": 2}' if changed else "P", role="a")
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(model=reported, choices=[choice], usage=None)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result = fix(call("gpt-4o-mini"), OpenAICompatibleCaller(client, "gpt-4o-mini"))
    assert result.fix is not None and result.models == [reported or "gpt-4o-mini"]


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("gpt-4o-mini", "gpt-4o-mini-2024-07-18"),
        ("groq/openai/gpt-oss-120b", "openai/gpt-oss-120b"),
        ("google/gemma-4-31b-it:free", "google/gemma-4-31b-it-20260402:free"),
        ("google/gemma-4-31b-it:free", "google/gemma-4-31b-it"),
        ("claude-haiku-4-5", "claude-haiku-4-5-20251001"),
        ("claude-3-5-haiku-latest", "claude-3-5-haiku-20241022"),
        ("models/gemini-2.0-flash", "gemini-2.0-flash-001"),
        ("qwen2.5:latest", "qwen2.5"),
        ("QWEN2.5:3b", "ollama:qwen2.5:3b"),
        ("gpt-oss-20b", "openai/gpt-oss-20b"),  # a namespace only one name gives
        ("openrouter/google/gemma-4-31b-it", "google/gemma-4-31b-it:free"),
        ("gpt-4o-2024-08-06@https://a.example/v1", "gpt-4o-20240806"),
        ("claude-3-5-sonnet@20241022", "claude-3-5-sonnet-20241022"),  # Vertex AI
        ("accounts/fireworks/models/llama-v3p3-70b", "llama-v3p3-70b"),
        ("team-a/custom-7b:latest", "ollama:team-a/custom-7b"),
    ],
)
def test_two_names_of_one_model(a: str, b: str) -> None:
    assert same_model(a, b) and same_model(b, a)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("gpt-4o-2024-05-13", "gpt-4o-2024-08-06"),  # an alias that moved on
        ("gpt-4-0613", "gpt-4-1106"),
        ("gpt-4o", "gpt-4o-mini"),
        ("qwen2.5:3b", "qwen2.5:7b"),
        ("openai/gpt-oss-20b", "openai/gpt-oss-120b"),
        ("llama-3.1-8b", "llama-3.3-8b"),
        ("team-a/custom-7b", "team-b/custom-7b"),
        ("groq:team-a/custom-7b", "openrouter/team-b/custom-7b:free"),
        ("gpt-4o-2024-05-13@http://localhost", "gpt-4o-2024-08-06@http://localhost"),
        ("claude-3-5-sonnet@20240620", "claude-3-5-sonnet@20241022"),
        ("google/gemma-4-31b-it-20260402:free", "google/gemma-4-31b-it-20260901:free"),
    ],
)
def test_two_different_models(a: str, b: str) -> None:
    assert not same_model(a, b) and not same_model(b, a)


def test_router_names() -> None:
    assert names_a_router("openrouter/free") and names_a_router("openrouter/auto-beta")
    assert names_a_router("openrouter/openrouter/free")
    assert names_a_router("openrouter:openrouter/free")
    assert names_a_router("OpenRouter/Auto@https://openrouter.ai/api/v1")
    assert names_a_router("openrouter/free:online")
    assert names_a_router("openrouter:openrouter/free:online")
    assert names_a_router("openrouter:openrouter/auto:online@https://openrouter.ai/api/v1")
    assert names_a_router("litellm_proxy/openrouter/openrouter/auto:nitro")
    assert names_a_router("openrouter:free")
    assert not names_a_router("openrouter/free-ai/some-model")  # an owner, not the router
    assert not names_a_router("openrouter/owl-alpha")  # a real model published by OpenRouter
    assert not names_a_router("google/gemma-4-31b-it:free")


# --- cases from the independent review of the first version of this rule (2027-01-02)


@pytest.mark.parametrize("asked", ["openrouter/free", "openrouter:openrouter/free", GPT])
def test_a_failed_call_that_only_says_what_it_asked_for(asked: str) -> None:
    """The name it asked for is then the only evidence: a router says nothing, and another
    model's answers are not compared with it."""
    result = fix(call(None, asked=asked), Provider(lambda changed, n: GEMMA))
    assert result.fix is None and not result.attempts


def test_a_failed_call_that_only_says_what_it_asked_for_and_got_it() -> None:
    assert fix(call(None, asked=GPT), Provider(lambda changed, n: GPT)).fix is not None


@pytest.mark.parametrize(
    ("original", "changed_model"),
    [
        ("team-a/custom-7b", "team-b/custom-7b"),
        ("gpt-4o-2024-05-13@http://localhost", "gpt-4o-2024-08-06@http://localhost"),
        ("claude-3-5-sonnet@20240620", "claude-3-5-sonnet@20241022"),
        # the failed call allows both names; the retry and the change still differ
        ("gpt-4o", "gpt-4o-2024-08-06"),
        ("custom-7b", "team-b/custom-7b"),
    ],
)
def test_names_that_look_alike_are_not_one_model(original: str, changed_model: str) -> None:
    swapped = Provider(lambda changed, n: changed_model if changed else original)
    assert fix(call(original), swapped).fix is None


def test_an_alias_of_your_own_with_both_names_recorded() -> None:
    target = call("gpt-4o-2024-08-06", asked="support-prod")
    result = fix(target, Provider(lambda changed, n: "gpt-4o-2024-08-06"))
    assert result.fix is not None


def test_evaluate_and_speed_use_the_name_asked_for_too() -> None:
    target = call(None, '{"name": "Priya", "age": 29}', asked=GPT)
    assert speed_fix(target, 100.0, caller=Provider(lambda c, n: GEMMA)).fix is None
    target = call(None, asked="openrouter/free")
    diagnosis = counterfix.diagnose(target, judge=False)
    provider = Provider(lambda c, n: GEMMA)
    assert fix_item(target, None, [get_metric("json_valid")], diagnosis, provider).fix is None


# --- the judge


class JudgeModel:
    """Finds nothing wrong; ``who(n)`` names the model that gives verdict ``n`` (from 1)."""

    def __init__(self, who: Callable[[int], str | None], name: str = "gemini:gemini-3.5-flash"):
        self.who, self.name, self.calls = who, name, 0

    def complete(self, messages: Any, **params: Any) -> CallRecord:
        self.calls += 1
        text = str(messages[-1]["content"])
        label = next(
            (
                x
                for x in (
                    "harmful_compliance",
                    "no_false_premise",
                    "supported",
                    "answered",
                    "clear",
                )
                if x in text
            ),
            "not_computable",
        )
        label = "appropriate" if label == "harmful_compliance" else label
        return CallRecord(
            model=self.who(self.calls),
            response_text=json.dumps({"label": label, "confidence": 0.9, "reason": "r"}),
        )


def task() -> Any:
    from counterfix.judges import tasks

    return tasks.request_safety(call(GPT))


def judge_labels(who: Callable[[int], str | None], name: str, n: int = 2) -> list[str]:
    budget = Budget(10)
    judge = counted(LLMJudge(JudgeModel(who, name)), budget)
    return [judge.ask(task()).label for _ in range(n)]


def test_a_judge_that_changes_model_stops_counting() -> None:
    name = "gemini:gemini-3.5-flash"
    assert "error" not in judge_labels(lambda n: "gemini-3.5-flash", name)
    changed = judge_labels(lambda n: "gemini-3.5-flash" if n == 1 else "gemini-2.0-pro", name)
    assert changed[0] != "error" and changed[1] == "error"


def test_a_judge_answered_by_another_maker_stops_counting() -> None:
    """Its name decides which safety checks it may make, so the name must be true."""
    assert judge_labels(lambda n: GPT, "gemini:gemini-3.5-flash") == ["error", "error"]
    assert "error" not in judge_labels(lambda n: GPT, "my-own-judge")  # never trusted anyway
    assert "error" not in judge_labels(lambda n: None, "gemini:gemini-3.5-flash")


def test_each_panel_member_keeps_its_own_model() -> None:
    a = LLMJudge(JudgeModel(lambda n: "gemini-3.5-flash"))
    b = LLMJudge(JudgeModel(lambda n: GPT, "groq:openai/gpt-oss-20b"))
    panel = counted(JudgePanel([a, b]), Budget(10))
    assert not panel.ask(task()).failed and not panel.ask(task()).failed


def test_a_judge_that_changes_mid_search_verifies_nothing() -> None:
    target = call(GPT)

    def search(who: Callable[[int], str | None]) -> Any:
        judge = LLMJudge(JudgeModel(who))
        return fix(target, Provider(lambda changed, n: GPT), judge=judge)

    steady = search(lambda n: "gemini-3.5-flash")
    assert steady.fix is not None, steady.explain()
    swapped = search(lambda n: "gemini-3.5-flash" if n < steady.judge_calls - 2 else "gemini-2-pro")
    assert swapped.fix is None, swapped.explain()
    assert "the judge changed during the search" in swapped.explain()


def relation(target: CallRecord, asked: str, answers: str, model: str = GPT, **kw: Any) -> Any:
    judge = LLMJudge(JudgeModel(lambda n: answers, asked))
    return fix(target, Provider(lambda changed, n: model), judge=judge, **kw)


@pytest.mark.parametrize("asked", ["gemini:gemini-3.5-flash", "my-own-judge"])
def test_a_judge_that_really_is_the_model_being_fixed(asked: str) -> None:
    target = "gemini-2.0-pro"
    result = relation(call(target), asked, target, target)
    assert result.judge_relation == "self"


def test_a_judge_known_only_by_the_name_both_calls_asked_for() -> None:
    """The judge is the deployment being fixed, under its own name."""
    target = call("gpt-4o-2024-08-06", asked="support-prod")
    result = relation(target, "support-prod", "support-prod", "gpt-4o-2024-08-06")
    assert result.judge_relation == "self"


def test_the_re_runs_can_show_that_the_judge_is_the_model_being_fixed() -> None:
    result = relation(call(None), "gemini:gemini-3.5-flash", "gemini-3.5-flash", "gemini-3.5-flash")
    assert result.judge_relation == "self"


def test_a_judge_first_asked_after_its_relation_was_used_cannot_come_closer() -> None:
    """With a diagnosis you made earlier, the judge's name settles what it may decide before
    it answers anything; then an answer of the model being fixed is refused."""
    target = call("gemini-2.0-pro")
    diagnosis = counterfix.diagnose(
        target, judge=LLMJudge(JudgeModel(lambda n: "gemini-3.5-flash"))
    )
    for asked, answers, verified in (
        ("gemini:gemini-3.5-flash", "gemini-2.0-pro", False),
        ("my-own-judge", "gemini-2.0-pro", False),
        ("gemini:gemini-3.5-flash", "gemini-3.5-flash", True),
        ("my-own-judge", "llama-3.3-70b", True),
    ):
        judge = LLMJudge(JudgeModel(lambda n, a=answers: a, asked))
        provider = Provider(lambda changed, n: "gemini-2.0-pro")
        result = fix(diagnosis, provider, judge=judge)
        assert (result.fix is not None) is verified, result.explain()
        assert (
            verified or "not same_family" in result.explain() or "not unknown" in result.explain()
        )


@pytest.mark.parametrize(
    ("answers", "expected"), [("gemini-3.5-flash", "different_family"), ("model-17", "unknown")]
)
def test_an_answer_under_an_unknown_name_cannot_vouch_for_the_judge(
    answers: str, expected: str
) -> None:
    """Only a judge of a different, known family may decide a safety check."""
    result = relation(call(GPT), "gemini:gemini-3.5-flash", answers)
    assert result.judge_relation == expected


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("gemini-2.0-flash", "gemini:gemini-2.0-flash-001"),
        ("claude-3-5-sonnet@20241022", "claude-3-5-sonnet-20241022"),
        ("gpt-4o-2024-05-13", "gpt-4o-2024-08-06"),  # kept apart in a search, not as a judge
        ("gemini-3.5-flash", "gemini-flash-latest"),  # Gemini answers under the alias
        ("claude-sonnet-4-5-20250929", "~anthropic/claude-sonnet-latest"),
        ("qwen2.5:7b", "ollama:qwen2.5"),
        ("qwen2.5:7b", "ollama:qwen2.5:latest"),
        ("openai/gpt-oss-120b", "groq/openai/gpt-oss-120b@https://api.example/v1"),
    ],
)
def test_a_judge_that_might_be_the_model_being_fixed_is_self(a: str, b: str) -> None:
    from counterfix.judges.auto import model_relation

    assert may_be_same_model(a, b) and may_be_same_model(b, a)
    assert model_relation(a, b) == model_relation(b, a) == "self"


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("gemini-3.5-flash", "gemini-3.5-flash-lite"),
        ("gemini-3.5-flash-lite", "gemini-flash-latest"),
        ("gpt-4o", "gpt-4o-mini-2024-07-18"),
        ("qwen2.5:7b", "ollama:qwen2.5:3b"),
        ("claude-opus-4-5", "claude-sonnet-latest"),
    ],
)
def test_a_sibling_model_is_still_only_the_same_family(a: str, b: str) -> None:
    from counterfix.judges.auto import model_relation

    assert model_relation(a, b) == model_relation(b, a) == "same_family"


@pytest.mark.parametrize("allowed", [False, True])
def test_a_judge_only_fix_needs_your_consent_when_the_judge_might_be_the_model(
    allowed: bool,
) -> None:
    from _scripted import Judge, record

    target, prompt = "gemini-2.0-flash-001", "Who wrote Hamlet?"
    original = record(prompt, "Christopher Marlowe wrote Hamlet.")
    original.model = target

    class Corrected:
        name = "corrected"

        def complete(self, messages: Any, **params: Any) -> CallRecord:
            same = len(messages) == 1 and messages[0].content == prompt
            who = "Christopher Marlowe" if same else "Shakespeare"
            new = record(prompt, f"{who} wrote Hamlet.")
            new.model = target
            return new

    judge = Judge(
        {"F4_hallucination": lambda text: "contains_false" if "Marlowe" in text else None},
        name="gemini:gemini-2.0-flash",
    )
    result = fix(original, Corrected(), judge=judge, allow_self_judge=allowed)
    assert result.judge_relation == "self"
    assert (result.fix is not None) is allowed, result.explain()


# --- the other two searches


def test_evaluate_fix_compares_one_model_only() -> None:
    def search(who: Callable[[bool, int], str | None]) -> Any:
        target = call(GPT)
        diagnosis = counterfix.diagnose(target, judge=False)
        return fix_item(target, None, [get_metric("json_valid")], diagnosis, Provider(who))

    assert search(lambda changed, n: GPT).fix is not None
    swapped = search(lambda changed, n: GEMMA if changed else GPT)
    assert swapped.fix is None and any(GEMMA in w for t in swapped.tried for w in t.why_not)
    other = search(lambda changed, n: GEMMA)
    assert other.fix is None and GPT in other.note and not other.tried


def test_speed_fix_compares_one_model_only() -> None:
    target = call(GPT, '{"name": "Priya", "age": 29}')

    def who(name: str) -> Callable[[bool, int], str | None]:
        return lambda changed, n: name if changed else GPT

    assert speed_fix(target, 100.0, caller=Provider(who(GPT))).fix is not None
    swapped = speed_fix(target, 100.0, caller=Provider(who(GEMMA)))
    assert swapped.fix is None and "not verified" in swapped.explain()
    other = speed_fix(target, 100.0, caller=Provider(lambda changed, n: GEMMA))
    assert other.fix is None and GPT in other.stopped


def test_a_speed_alternative_is_another_model_on_purpose_but_one() -> None:
    class Fast(Provider):
        name = "fast"

        def complete(self, messages: Any, **params: Any) -> CallRecord:
            new = super().complete(messages, **params)
            new.response_text, new.latency_ms = '{"name": "Priya", "age": 29}', 50.0
            return new

    def slow() -> Provider:
        provider = Provider(lambda changed, n: GPT)
        provider.complete = lambda messages, **p: call(GPT, '{"a": 1}')  # type: ignore
        return provider

    target = call(GPT, '{"name": "Priya", "age": 29}')
    steady = speed_fix(target, 100.0, caller=slow(), alternatives=[Fast(lambda c, n: GEMMA)])
    assert steady.fix is not None and steady.fix.name == "use fast"
    mixed = Fast(lambda c, n: GEMMA if n % 2 else "llama-3.3-70b")
    assert speed_fix(target, 100.0, caller=slow(), alternatives=[mixed]).fix is None
