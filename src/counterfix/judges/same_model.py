"""One model per experiment: a fix search may only compare answers of the same model.

A provider can send each request to a different model (a router such as ``openrouter/free``,
a fallback, an alias that moved to a new version). Then "the change passed more often" may
only mean "a better model answered". counterfix never picks another model itself; this
module notices when the provider did.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from counterfix.core.budget import Budget, CountedCaller
from counterfix.core.record import CallRecord, Message
from counterfix.judges.auto import _DATE_SUFFIX, model_identity, normalise_model

# OpenRouter names that stand for "some model": an answer that gives one of these as its
# model does not say who answered. (Other openrouter/... names are real models.)
_ROUTER = re.compile(r"(?:^|/)openrouter/(?:auto|free|fusion|pareto|bodybuilder)(?![a-z])")
# the same model, served another way
_VARIANT = re.compile(r"(?::(?:free|nitro|floor|exacto|online|latest)|-latest)$")
_VERSION = re.compile(rf"(?:{_DATE_SUFFIX.pattern[:-1]}|-\d{{3}})$")


class ModelChanged(RuntimeError):
    """An answer came from another model than the answers it would be compared with."""


def names_a_router(name: str) -> bool:
    """True for a name that stands for "some model", such as ``openrouter/free``."""
    return bool(_ROUTER.search(name.strip().lower()))


def same_model(a: str, b: str) -> bool:
    """Whether two names can be one model. The provider, a ``:free`` tag, ``-latest`` and a
    version one of them leaves out do not matter ("gpt-4o-mini" answers as
    "gpt-4o-mini-2024-07-18"); two different versions are two models."""

    def split(name: str) -> tuple[str, str]:
        name = name.strip().lower()
        while (shorter := _VARIANT.sub("", name)) != name:
            name = shorter
        version = _VERSION.search(name)
        base = name[: version.start()] if version else name
        return normalise_model(base).rsplit("/", 1)[-1], version[0] if version else ""

    (base_a, version_a), (base_b, version_b) = split(a), split(b)
    return base_a == base_b and (not version_a or not version_b or version_a == version_b)


class SameModelCaller(CountedCaller):
    """A counted caller that raises :class:`ModelChanged` when an answer comes from another
    model than ``original`` (the call being fixed) or than its own earlier answers.

    An answer that names no model at all (some custom callers) is accepted only while no
    answer names one. ``asked`` is for a judge: the model it was chosen as, whose maker
    decides which safety checks it may make, so an answer of another maker is refused."""

    def __init__(
        self,
        caller: Any,
        budget: Budget,
        kind: str = "model",
        *,
        original: str | None = None,
        asked: str | None = None,
    ):
        super().__init__(caller, budget, kind)
        self.original, self.asked = original, asked
        self.models: list[str] = []
        """The models that answered, as the provider names them."""
        self.unnamed = False
        """Some answer did not name its model."""

    def complete(self, messages: Sequence[Message | dict[str, Any]], **params: Any) -> CallRecord:
        record = super().complete(messages, **params)
        problem = self._problem(record.model or record.requested_model)
        if problem is not None:
            if self.kind == "judge":
                self.budget.judge_changed = problem
            raise ModelChanged(problem)
        return record

    def _problem(self, name: str | None) -> str | None:
        who = "the judge" if self.kind == "judge" else "the model"
        if self.original and names_a_router(self.original):
            return f"the call being fixed names a router ({self.original}), not who answered it"
        if not name:
            self.unnamed = True
            return (
                f"an answer does not say which model gave it ({self.models[0]} gave others)"
                if (self.models)
                else None
            )
        if names_a_router(name):
            return f"the provider did not say which model answered (only {name})"
        if self.unnamed:
            return f"{name} gave an answer, and others do not say which model gave them"
        if self.original and not same_model(self.original, name):
            return f"{name} answered, but the call being fixed was answered by {self.original}"
        for seen in self.models:
            if not same_model(seen, name):
                return f"{who} changed during the search ({seen}, then {name})"
        if self.asked:
            asked, got = model_identity(self.asked), model_identity(name)
            if asked.trusted and got.makers and not asked.makers & got.makers:
                return f"{name} answered instead of the judge {self.asked}"
        if name not in self.models:
            self.models.append(name)
        return None


__all__ = ["ModelChanged", "SameModelCaller", "names_a_router", "same_model"]
