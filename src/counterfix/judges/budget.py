"""Counting a judge's real calls against a fix search's :class:`~counterfix.core.budget.Budget`.

The judge is copied, never changed: an LLM judge's model caller is wrapped (so its own
format fallbacks count too), a panel's members and a cache's inner judge are wrapped in
turn (a cache hit costs nothing), and any other judge counts one call per question.
"""

from __future__ import annotations

import copy
from typing import Any

from counterfix.core.budget import Budget, BudgetExceeded
from counterfix.judges.auto import judge_structure
from counterfix.judges.base import Judge, JudgeTask, Verdict
from counterfix.judges.cache import CachedJudge
from counterfix.judges.llm import JudgePanel, LLMJudge
from counterfix.judges.same_model import SameModelCaller


class _CountedJudge:
    """Any other judge: one budget unit per question; over budget, an ``error`` verdict."""

    def __init__(self, judge: Judge, budget: Budget):
        self.judge, self.budget = judge, budget

    @property
    def name(self) -> str:
        return self.judge.name

    def ask(self, task: JudgeTask) -> Verdict:
        try:
            self.budget.take("judge")
        except BudgetExceeded as exc:
            return Verdict(task=task.name, label="error", confidence=0, reason=str(exc))
        return self.judge.ask(task)


def counted(judge: Any, budget: Budget) -> Any:
    """A copy of ``judge`` whose calls are taken from ``budget``."""
    if isinstance(judge, LLMJudge):
        out = copy.copy(judge)
        out.caller = SameModelCaller(judge.caller, budget, "judge", asked=judge.name)
        return out
    if isinstance(judge, JudgePanel):
        panel = copy.copy(judge)
        panel.judges = [counted(j, budget) for j in judge.judges]
        return panel
    if isinstance(judge, CachedJudge):
        cached = copy.copy(judge)
        cached.judge = counted(judge.judge, budget)
        return cached
    return _CountedJudge(judge, budget)


def hold_relation(judge: Any, target: str | None) -> None:
    """From here on, refuse a counted judge's first answer when the model that gives it is
    closer to ``target`` than the name the judge was chosen by (or cannot be placed): what it
    may decide was settled by that name. (A judge that already answered is known by its real
    model.)"""
    for member in judge_structure(judge)[1]:
        caller = getattr(member, "caller", None)
        if isinstance(caller, SameModelCaller):
            caller.judges = target


__all__ = ["counted", "hold_relation"]
