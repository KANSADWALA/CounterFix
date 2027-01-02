"""One budget for every call a fix search makes: to the model being fixed and to the judge.

Every call goes through a counting wrapper, so the counts are the calls that were really
made (F7 rewordings, retries inside a judge, a panel's members), not loop iterations. A
call over the limit is refused with :class:`BudgetExceeded` before it is sent.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

from counterfix.core.record import CallRecord, Message


class BudgetExceeded(RuntimeError):
    """The search used up its calls; this one was not sent."""


class Budget:
    """Limits and counts for one search. ``judge_calls=None`` means no judge limit."""

    def __init__(self, model_calls: int, judge_calls: int | None = None):
        self.max_model, self.max_judge = max(0, model_calls), judge_calls
        self.model = 0
        self.judge = 0
        self.judge_changed: str | None = None  # why a judge answer was refused, if one was
        self._lock = threading.Lock()  # panels call their judges in parallel

    def take(self, kind: str) -> None:
        with self._lock:
            if kind == "model":
                if self.model >= self.max_model:
                    raise BudgetExceeded(f"the budget of {self.max_model} model calls is used up")
                self.model += 1
            else:
                if self.max_judge is not None and self.judge >= self.max_judge:
                    raise BudgetExceeded(f"the budget of {self.max_judge} judge calls is used up")
                self.judge += 1

    @property
    def model_left(self) -> int:
        return self.max_model - self.model

    @property
    def judge_used_up(self) -> bool:
        return self.max_judge is not None and self.judge >= self.max_judge


class CountedCaller:
    """A ModelCaller that takes one unit of ``kind`` from the budget per call it sends."""

    def __init__(self, caller: Any, budget: Budget, kind: str = "model"):
        self.caller, self.budget, self.kind = caller, budget, kind

    @property
    def name(self) -> str:
        return str(getattr(self.caller, "name", type(self.caller).__name__))

    def complete(self, messages: Sequence[Message | dict[str, Any]], **params: Any) -> CallRecord:
        self.budget.take(self.kind)
        result: CallRecord = self.caller.complete(messages, **params)
        return result

    def __getattr__(self, name: str) -> Any:  # adapters read attributes of the real caller
        return getattr(self.caller, name)

    def __repr__(self) -> str:
        return f"CountedCaller({self.caller!r})"


__all__ = ["Budget", "BudgetExceeded", "CountedCaller"]
