"""One model per experiment: a fix search may only compare answers of the same model.

A provider can send each request to a different model (a router such as ``openrouter/free``,
a fallback, an alias that moved to a new version). Then "the change passed more often" may
only mean "a better model answered". counterfix never picks another model itself; this
module notices when the provider did.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from counterfix.core.budget import Budget, CountedCaller
from counterfix.core.record import CallRecord, Message
from counterfix.judges.auto import RELATION_RANK, model_identity, model_relation
from counterfix.judges.model_names import names_a_router, same_model


class ModelChanged(RuntimeError):
    """An answer came from another model than the answers it would be compared with."""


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
        self.answered_by: list[str] = []
        """The models that answered, as the provider names them."""
        self.unnamed = False
        """Some answer did not name its model."""
        self.judges: str | None = None
        """For a judge: the model being fixed, set once the judge's relation to it is used."""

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
                f"an answer does not say which model gave it ({self.answered_by[0]} gave others)"
                if (self.answered_by)
                else None
            )
        if names_a_router(name):
            return f"the provider did not say which model answered (only {name})"
        if self.unnamed:
            return f"{name} gave an answer, and others do not say which model gave them"
        if self.original and not same_model(self.original, name):
            return f"{name} answered, but the call being fixed was answered by {self.original}"
        for seen in self.answered_by:
            if not same_model(seen, name, exact=True):
                return f"{who} changed during the search ({seen}, then {name})"
        if self.asked:
            asked, got = model_identity(self.asked), model_identity(name)
            if asked.trusted and got.makers and not asked.makers & got.makers:
                return f"{name} answered instead of the judge {self.asked}"
            if self.judges and not self.answered_by:  # the name asked for settled its relation
                before = model_relation(self.asked, self.judges)
                now = model_relation(name, self.judges)
                if RELATION_RANK[now] < RELATION_RANK[before]:
                    return (
                        f"{name} answered instead of the judge {self.asked}; its relation to the "
                        f"model being fixed is {now}, not {before}"
                    )
        if name not in self.answered_by:
            self.answered_by.append(name)
        return None


__all__ = ["ModelChanged", "SameModelCaller", "names_a_router", "same_model"]
