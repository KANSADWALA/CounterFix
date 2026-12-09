"""Judge identity (0.5.3): which judges may decide ordinary and safety-sensitive checks.

counterfix cannot prove independence; ``different_family`` means no shared identity was
found. Every case here is offline: judges are plain objects with a ``name``."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

import counterfix
from counterfix.judges import auto
from counterfix.judges.auto import judge_relation, model_relation, normalise_model
from counterfix.judges.base import JudgeTask, Verdict
from counterfix.judges.llm import JudgePanel


class Named:
    def __init__(self, name: str) -> None:
        self.name = name

    def ask(self, task: JudgeTask) -> Verdict:  # pragma: no cover - never asked here
        return Verdict(task=task.name, label=task.labels[0], confidence=0.9, judge=self.name)


@pytest.fixture(autouse=True)
def _no_declarations() -> Iterator[None]:
    auto._declared.clear()
    yield
    auto._declared.clear()


@pytest.mark.parametrize(
    ("target", "judge", "expected"),
    [
        ("qwen/qwen3.8-27b", "groq:qwen/qwen3.8-27b", "self"),  # provider prefix
        ("meta-llama/Llama-3.3-70B-Instruct", "groq:llama-3.3-70b-instruct", "self"),  # path
        ("meta-llama/Llama-3.3-70B-Instruct", "groq:llama-3.3-70b-versatile", "same_family"),
        ("gpt-4o-mini-2024-07-18", "openai:gpt-4o-mini", "self"),  # dated snapshot
        ("qwen2.5:3b", "ollama:qwen2.5:3b", "self"),  # the Ollama tag is part of the name
        ("qwen2.5:7b", "ollama:qwen2.5:3b", "same_family"),
        ("llama3.1:latest", "ollama:llama3.1", "self"),
        ("openai/gpt-oss-20b:free", "openrouter:openai/gpt-oss-20b", "self"),
        ("gemini-3.5-flash", "gemini:gemini-3.5-flash-lite", "same_family"),
        ("gemma-3-27b-it", "gemini:gemini-3.5-flash-lite", "same_family"),  # one maker
        ("mixtral-8x7b", "groq:mistral-large", "same_family"),
        ("deepseek-r1-distill-llama-70b", "groq:llama-3.3-70b", "same_family"),
        ("acme-support-v3", "gemini:gemini-3.5-flash-lite", "unknown"),  # unknown target
        ("qwen/qwen3.8-27b", "my-judge", "unknown"),  # unknown judge
        ("qwen/qwen3.8-27b", "gemini:gemini-3.5-flash-lite", "different_family"),
        ("openai/gpt-oss-120b", "groq:qwen/qwen3.8-27b", "different_family"),
        ("qwen/qwen3.8-27b", "qwen/qwen3.8-27b@http://localhost:8000/v1", "self"),
    ],
)
def test_model_relation_cases(target: str, judge: str, expected: str) -> None:
    assert model_relation(judge, target) == expected
    assert judge_relation(Named(judge), "passed to fix()", target) == expected


def test_no_names_or_no_judge() -> None:
    assert judge_relation(None, "", "qwen/qwen3.8-27b") == "none"
    assert judge_relation(Named(""), "passed to fix()", "qwen/qwen3.8-27b") == "unknown"
    assert judge_relation(Named("gemini:gemini-3.5-flash-lite"), "x", None) == "unknown"


def test_the_fallback_source_is_self_whatever_the_names() -> None:
    judge = Named("something-else")
    source = "the checked model itself (no other judge found)"
    assert judge_relation(judge, source, "qwen/qwen3.8-27b") == "self"


def test_jev_is_unknown() -> None:
    assert judge_relation(Named("jev"), "passed to fix()", "qwen/qwen3.8-27b") == "unknown"


def test_panels_take_their_weakest_member() -> None:
    target = "qwen/qwen3.8-27b"
    independent = Named("gemini:gemini-3.5-flash-lite")
    other = Named("groq:openai/gpt-oss-120b")
    assert judge_relation(JudgePanel([independent, other]), "", target) == "different_family"
    with_self = JudgePanel([independent, other, Named("groq:qwen/qwen3.8-27b")])
    assert judge_relation(with_self, "", target) == "self"
    with_unknown = JudgePanel([independent, Named("my-judge")])
    assert judge_relation(with_unknown, "", target) == "unknown"
    with_family = JudgePanel([independent, Named("ollama:qwen2.5:3b")])
    assert judge_relation(with_family, "", target) == "same_family"


def test_wrappers_are_seen_through() -> None:
    from counterfix.core.budget import Budget
    from counterfix.judges.budget import counted

    wrapped = counted(Named("groq:qwen/qwen3.8-27b"), Budget(10, 10))
    assert judge_relation(wrapped, "", "qwen/qwen3.8-27b") == "self"


def test_declarations_only_make_relations_stricter() -> None:
    target = "acme-support-v3"
    assert model_relation("gemini:gemini-3.5-flash-lite", target) == "unknown"
    counterfix.configure(model_families={"acme-support-v3": "llama"})
    try:
        # a llama judge is now seen as the same family ...
        assert model_relation("groq:llama-3.3-70b", target) == "same_family"
        # ... but a judge of another maker does NOT become independent
        assert model_relation("gemini:gemini-3.5-flash-lite", target) == "unknown"
        # and a declaration never overrides the same model name
        counterfix.configure(model_families={"qwen/qwen3.8-27b": "llama"})
        assert model_relation("groq:qwen/qwen3.8-27b", "qwen/qwen3.8-27b") == "self"
    finally:
        counterfix.configure(model_families={})
    assert auto._declared == {}


def test_declared_judge_names_never_become_independent() -> None:
    counterfix.configure(model_families={"my-judge": "claude"})
    try:
        assert model_relation("my-judge", "qwen/qwen3.8-27b") == "unknown"
        assert model_relation("my-judge", "claude-3.5-sonnet") == "same_family"
    finally:
        counterfix.configure(model_families={})


def test_configure_rejects_bad_declarations() -> None:
    with pytest.raises(TypeError):
        counterfix.configure(model_families={"acme": 3})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        counterfix.configure(model_families={"": "llama"})


def test_normalise_model() -> None:
    assert normalise_model("groq:qwen/qwen3.8-27b") == "qwen/qwen3.8-27b"
    assert normalise_model("ollama:qwen2.5:3b") == "qwen2.5:3b"
    assert normalise_model("qwen2.5:3b") == "qwen2.5:3b"  # not a provider prefix
    assert normalise_model("GPT-4o-mini-2024-07-18") == "gpt-4o-mini"
    assert normalise_model("openai/gpt-oss-20b:free") == "openai/gpt-oss-20b"


def test_auto_detection_prefers_another_maker(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "x")  # groq's judge model is qwen
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr(auto, "ollama_models", lambda timeout=0.5: [])
    found = auto.detect_judges(avoid_model="qwen/qwen3.8-27b")
    assert found[0][0].startswith("gemini:")  # groq's qwen judge would judge itself
    found = auto.detect_judges(avoid_model="gemini-3.5-flash")
    assert found[0][0].startswith("groq:")


def test_unknown_relation_names_are_stable() -> None:
    assert set(auto.RELATION_RANK) == {"self", "same_family", "unknown", "different_family"}
    weakest: Any = min(auto.RELATION_RANK, key=auto.RELATION_RANK.__getitem__)
    assert weakest == "self"
