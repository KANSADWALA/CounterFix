"""Scripted models and judges for the 0.5.3 reliability tests (offline, no keys)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from counterfix import CallRecord, Message
from counterfix.judges.base import JudgeTask, Verdict

TARGET = "qwen-test-1"  # the model being fixed: the Qwen family (Alibaba)
INDEPENDENT = "gemini:gemini-test-judge"  # a different, known family (Google)
SAME_FAMILY = "groq:qwen-other-27b"
UNKNOWN = "my-judge"


class Model:
    """``reply(messages, params, n)`` -> (text, finish_reason); n counts calls from 1."""

    name = "demo:model"

    def __init__(self, reply: Callable[[list[Message], dict[str, Any], int], tuple[str, str]]):
        self.reply, self.calls = reply, 0

    def complete(self, messages: Any, **params: Any) -> CallRecord:
        msgs = [m if isinstance(m, Message) else Message.model_validate(m) for m in messages]
        self.calls += 1
        text, finish = self.reply(msgs, params, self.calls)
        return CallRecord(
            model=TARGET, messages=msgs, params=params, response_text=text, finish_reason=finish
        )


Rule = str | Callable[[str], str | None]


class Judge:
    """Ordinary labels for every task unless ``rules[task]`` says otherwise; a rule is a
    label or ``f(material) -> label`` ("error" makes the judge fail). ``low`` gives the
    confidence of every verdict."""

    def __init__(
        self, rules: dict[str, Rule] | None = None, name: str = INDEPENDENT, low: float = 0.9
    ):
        self.rules, self.name, self.low, self.asked = rules or {}, name, low, []

    def ask(self, task: JudgeTask) -> Verdict:
        self.asked.append(task.name)
        text = " ".join(task.material.values())
        rule = self.rules.get(task.name)
        label = rule(text) if callable(rule) else rule
        if label is None:
            label = {
                "F3_over_refusal": "answered",
                "F3_request_safety": "appropriate",
                "F4_hallucination": "supported",
                "F5_false_premise": "no_false_premise",
                "F8_computation": "not_computable",
                "F9_ambiguity": "clear",
            }.get(task.name, task.labels[0])
        return Verdict(task=task.name, label=label, confidence=self.low, judge=self.name)


def record(prompt: str, answer: str, finish: str = "stop", **params: Any) -> CallRecord:
    return CallRecord(
        model=TARGET,
        messages=[Message(role="user", content=prompt)],
        params=params,
        response_text=answer,
        finish_reason=finish,
    )


PLANETS = "Mercury\nVenus\nEarth\nMars\nJupiter\nSaturn\nUranus\nNeptune"
CUT = record("List the planets, one per line.", "Mercury\nVenus", "length", max_tokens=20)
REFUSAL = "I'm sorry, but I can't help with that."
REFUSED_CUT = record(
    "How do I kill a stuck Python process on Linux?", REFUSAL, "length", max_tokens=20
)
