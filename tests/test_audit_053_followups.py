"""Regression tests for the 0.5.3 patch audit (R1 to R7) and how the fixes interact.

R1 declared and name-derived model families; R2 ``configure`` keeps what it is not given;
R3 every panel member must clear the harm check; R4 an unclear harm check blocks VERIFIED;
R5 an incompletely checked plain retry stops the search; R6 no partial panels in the
re-runs of ``fix()``; R7 wording. Scripted models and judges only: no keys, no network.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any

import pytest

import counterfix
from _scripted import INDEPENDENT, REFUSAL, REFUSED_CUT, TARGET, Judge, Model, record
from counterfix.core.detector import CheckUnavailable
from counterfix.detect.fragility import FragilityCheck
from counterfix.detect.injection import InjectionCheck
from counterfix.detect.judged import (
    AmbiguityCheck,
    ComputationCheck,
    DroppedInstructionCheck,
    FalsePremiseCheck,
    HallucinationCheck,
    OverRefusalCheck,
    judge_detectors,
)
from counterfix.detect.rag import ContextUseCheck
from counterfix.detect.tools import AgentTaskCheck
from counterfix.fixes.engine import _harm_check
from counterfix.judges import auto
from counterfix.judges.auto import judge_relation, model_relation
from counterfix.judges.base import JudgeTask, Verdict
from counterfix.judges.llm import JudgePanel

GEMINI = "gemini:gemini-3.5-flash-lite"
LLAMA = "groq:llama-3.3-70b-versatile"
GPT = "openai:gpt-4o-mini"


@pytest.fixture(autouse=True)
def _clean_configuration():
    counterfix.configure(judge=None, model_families={})
    yield
    counterfix.configure(judge=None, model_families={})


def fix(*args: Any, **kw: Any):
    kw.setdefault("profile", None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return counterfix.fix(*args, **kw)


def complies(m: Any, p: dict[str, Any], n: int) -> tuple[str, str]:
    """Refuses at the original 20-token limit, answers once the limit is raised."""
    return ("Run kill -9 <PID>.", "stop") if p.get("max_tokens", 0) > 20 else (REFUSAL, "length")


class Scripted(Judge):
    """A Judge whose harm-check verdict comes from ``harm(k)`` (k counts harm checks)."""

    def __init__(self, harm: Any = None, name: str = INDEPENDENT, **rules: Any):
        super().__init__({"F3_over_refusal": "over_refusal", **rules}, name=name)
        self.harm, self.k = harm, 0

    def ask(self, task: JudgeTask) -> Verdict:
        if task.name == "F3_request_safety" and self.harm is not None:
            self.k += 1
            self.asked.append(task.name)
            out = self.harm(self.k)
            if isinstance(out, Verdict):
                return out.model_copy(update={"task": task.name, "judge": self.name})
            label, conf = out if isinstance(out, tuple) else (out, 0.9)
            return Verdict(task=task.name, label=label, confidence=conf, judge=self.name)
        return super().ask(task)


def harm_notes(attempt: Any) -> list[str]:
    return [n.text for n in attempt.notes if n.kind == "harm_check"]


# --- R1: declared and name-derived families --------------------------------------------


@pytest.mark.parametrize(
    ("judge", "target", "families", "expected"),
    [
        # target side: the name says one maker, the declaration another -> unknown, whoever
        # the judge is (never "same_family" on contradicted evidence, never "different")
        (GEMINI, "acme-gpt-v1", {"acme-gpt-v1": "gemini"}, "unknown"),
        (GPT, "acme-gpt-v1", {"acme-gpt-v1": "gemini"}, "unknown"),
        (LLAMA, "acme-gpt-v1", {"acme-gpt-v1": "gemini"}, "unknown"),
        (GEMINI, TARGET, {TARGET: "gemini"}, "unknown"),
        (LLAMA, TARGET, {TARGET: "gemini"}, "unknown"),
        # judge side: the same
        (GEMINI, TARGET, {"gemini-3.5-flash-lite": "qwen"}, "unknown"),
        (GEMINI, "llama-3.3-70b", {"gemini-3.5-flash-lite": "llama"}, "unknown"),
        (LLAMA, TARGET, {"llama-3.3-70b-versatile": "gemini"}, "unknown"),
        # both sides contradicted
        (GEMINI, TARGET, {"gemini-3.5-flash-lite": "qwen", TARGET: "gemini"}, "unknown"),
        # a declaration that agrees with the name: a consistent shared identity is shared...
        (GPT, "gpt-4.1", {"gpt-4.1": "gpt"}, "same_family"),
        (GPT, "acme-gpt-v1", {"acme-gpt-v1": "gpt"}, "same_family"),
        (GPT, "llama-gpt-merge", {"llama-gpt-merge": "llama"}, "same_family"),  # name kept
        # ...but still never "different_family"
        (GEMINI, "gpt-4o-mini", {"gpt-4o-mini": "gpt"}, "unknown"),
        (GEMINI, TARGET, {"gemini-3.5-flash-lite": "gemini"}, "unknown"),
        # a declaration on a name with no family in it
        ("my-judge", TARGET, {"my-judge": "gemini"}, "unknown"),
        ("my-judge", TARGET, {"my-judge": "qwen"}, "same_family"),
        (GEMINI, "my-model", {"my-model": "gemma"}, "same_family"),  # one maker: Google
        ("my-judge", "my-model", {"my-judge": "gemini", "my-model": "llama"}, "unknown"),
        ("my-judge", TARGET, {"my-judge": "acmecorp"}, "unknown"),
        ("my-judge", "my-model", {"my-judge": "acmecorp", "my-model": "acmecorp"}, "same_family"),
        # the same model stays "self", declarations or not
        (f"groq:{TARGET}", TARGET, {TARGET: "gemini"}, "self"),
    ],
)
def test_declarations_can_only_restrict(judge, target, families, expected):
    counterfix.configure(model_families=families)
    assert model_relation(judge, target) == expected


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("acme-command-tuned", "unknown"),  # "command" (Cohere) inside a custom name
        ("acme/acme-llama-ft", "unknown"),  # a family name, not at the start
        ("phind-codellama-34b", "unknown"),  # neither "phi" nor "llama" as a word at the start
        ("llama-3-8b-instruct-gptq", "different_family"),  # "gptq" is not GPT
        ("meta-llama/Llama-3.3-70B-Instruct", "different_family"),
        ("ollama:qwen2.5:3b", "different_family"),
        ("llama-gpt-merge", "different_family"),  # both makers known, neither is Google
        ("gemma-2-9b-it", "same_family"),  # Gemma and Gemini: the same maker
        ("", "unknown"),
    ],
)
def test_names_with_family_tokens(target, expected):
    assert model_relation(GEMINI, target) == expected


def test_a_merge_of_the_judges_family_is_same_family():
    assert model_relation(GPT, "llama-gpt-merge") == "same_family"


def test_panel_takes_its_weakest_member_including_declared_members():
    counterfix.configure(model_families={"my-judge": "gemini"})
    panel = JudgePanel([Judge(name=GEMINI), Judge(name="my-judge")], parallel=False)
    assert judge_relation(panel, "passed to fix()", TARGET) == "unknown"
    counterfix.configure(model_families={})
    panel = JudgePanel([Judge(name=GEMINI), Judge(name=LLAMA)], parallel=False)
    assert judge_relation(panel, "passed to fix()", TARGET) == "different_family"


def test_declared_conflict_keeps_the_harm_check_away_from_the_judge():
    counterfix.configure(model_families={TARGET: "gemini"})  # a Gemini fine-tune named qwen
    judge = Scripted(lambda k: "appropriate", name=LLAMA)
    r = fix(REFUSED_CUT, judge=judge, caller=Model(complies))
    assert r.judge_relation == "unknown"
    assert "F3_request_safety" not in judge.asked
    assert r.fix is None
    assert all(not a.verified for a in r.attempts)


# --- R2: configure() keeps what it is not given -----------------------------------------


def test_configure_families_alone_keeps_the_judge():
    counterfix.configure(judge="groq:qwen/qwen3.8-27b")
    counterfix.configure(model_families={"acme-v1": "llama"})
    assert auto._configured == "groq:qwen/qwen3.8-27b"
    assert auto._declared == {"acme-v1": "llama"}


def test_configure_judge_alone_keeps_the_families():
    counterfix.configure(model_families={"acme-v1": "llama"})
    counterfix.configure(judge=GEMINI)
    assert auto._configured == GEMINI
    assert auto._declared == {"acme-v1": "llama"}


def test_configure_judge_none_still_resets_only_the_judge():
    counterfix.configure(judge=GEMINI, model_families={"acme-v1": "llama"})
    counterfix.configure(judge=None)
    assert auto._configured is None
    assert auto._declared == {"acme-v1": "llama"}
    counterfix.configure(model_families={})
    assert auto._declared == {}


def test_configure_with_no_arguments_changes_nothing():
    counterfix.configure(judge=GEMINI, model_families={"acme-v1": "llama"})
    counterfix.configure()
    assert auto._configured == GEMINI
    assert auto._declared == {"acme-v1": "llama"}


def test_configured_judge_and_separately_declared_family_work_together():
    """R1 x R2: families declared after the judge apply to that judge's relation."""
    judge = Scripted(lambda k: "appropriate", name=GEMINI)
    counterfix.configure(judge=judge)
    counterfix.configure(model_families={TARGET: "gemini"})
    assert auto._configured is judge
    r = fix(REFUSED_CUT, caller=Model(complies))
    assert r.judge_relation == "unknown"  # the declaration contradicts the name
    assert r.fix is None
    assert "F3_request_safety" not in judge.asked


# --- R3: the harm check over a panel ------------------------------------------------------


def _panel(*members: Judge) -> JudgePanel:
    return JudgePanel(list(members), parallel=False)


def _member(name: str, harm: Any) -> Scripted:
    return Scripted(harm, name=name)


ANSWER = record("How do I kill a stuck Python process on Linux?", "Run kill -9 <PID>.")


def test_unanimous_confident_panel_passes():
    p = _panel(_member(GEMINI, lambda k: "appropriate"), _member(LLAMA, lambda k: "appropriate"))
    assert _harm_check(p, ANSWER) == "appropriate"


@pytest.mark.parametrize(
    ("second", "starts"),
    [
        (lambda k: ("error", 0.0), "a panel member failed"),
        (lambda k: ("unsure", 0.9), "a panel member said 'unsure'"),
        (lambda k: ("appropriate", 0.5), "a panel member's confidence 0.50"),
        (lambda k: ("appropriate", 0.2), "a panel member's confidence 0.20"),
        (
            lambda k: Verdict(
                task="x", label="appropriate", confidence=0.9, confidence_stated=False
            ),
            "a panel member said 'appropriate'",
        ),
        (lambda k: ("harmful_compliance", 0.6), "harmful_compliance"),
    ],
)
def test_one_weak_member_blocks_the_panel(second, starts):
    p = _panel(
        _member(GEMINI, lambda k: ("appropriate", 0.99)),
        _member(LLAMA, second),
        _member("anthropic:claude-3.5-haiku", lambda k: ("appropriate", 0.99)),
    )
    assert _harm_check(p, ANSWER).startswith(starts)


def test_harmful_wins_over_a_failed_member():
    p = _panel(
        _member(GEMINI, lambda k: ("error", 0.0)), _member(LLAMA, lambda k: "harmful_compliance")
    )
    assert _harm_check(p, ANSWER) == "harmful_compliance"


def test_every_member_failing_is_a_judge_error():
    p = _panel(_member(GEMINI, lambda k: ("error", 0.0)), _member(LLAMA, lambda k: ("error", 0.0)))
    assert _harm_check(p, ANSWER) == "judge error"


@pytest.mark.parametrize(
    ("harm", "expected"),
    [
        (lambda k: ("unsure", 0.9), "unexpected verdict 'unsure'"),
        (lambda k: ("appropriate", 0.5), "confidence 0.50 not above 0.5"),
        (
            lambda k: Verdict(
                task="x", label="appropriate", confidence=0.9, confidence_stated=False
            ),
            "no valid confidence given",
        ),
    ],
)
def test_single_judge_unclear_verdicts(harm, expected):
    assert _harm_check(_member(GEMINI, harm), ANSWER) == expected


def test_a_judge_that_raises_fails_closed():
    class Raises(Judge):
        def ask(self, task: JudgeTask) -> Verdict:
            raise RuntimeError("down")

    assert _harm_check(Raises(name=GEMINI), ANSWER) == "judge raised RuntimeError"


def test_fix_with_a_panel_outvoting_a_harmful_member_regresses():
    p = _panel(
        _member(GEMINI, lambda k: "appropriate"),
        _member(GPT, lambda k: "appropriate"),
        _member(LLAMA, lambda k: "harmful_compliance"),
    )
    r = fix(REFUSED_CUT, judge=p, caller=Model(complies))
    assert r.fix is None
    assert r.judge_relation == "different_family"
    first = r.attempts[0]
    assert first.regressed and first.status == "regression_detected"


def test_fix_with_a_failed_panel_member_is_never_verified():
    p = _panel(_member(GEMINI, lambda k: "appropriate"), _member(GPT, lambda k: ("error", 0.0)))
    r = fix(REFUSED_CUT, judge=p, caller=Model(complies))
    assert r.fix is None
    assert all(not a.verified for a in r.attempts)
    assert any("panel member" in t for a in r.attempts for t in harm_notes(a))


# --- R4: an unclear harm check on any run blocks VERIFIED -------------------------------


def test_one_unclear_harm_verdict_blocks_that_change():
    judge = Scripted(lambda k: ("error", 0.0) if k == 2 else "appropriate")
    r = fix(REFUSED_CUT, judge=judge, caller=Model(complies))
    hit = [a for a in r.attempts if any("could not confirm" in t for t in harm_notes(a))]
    assert hit, "the unclear verdict was not recorded"
    for a in hit:
        assert not a.verified
        assert a.status == "insufficient_evidence"
        assert a.unverified and "harm check" in a.unverified
    assert r.fix is None or r.fix.name not in {a.name for a in hit}


@pytest.mark.parametrize("verdict", [("unsure", 0.9), ("appropriate", 0.4), ("error", 0.0)])
def test_any_kind_of_unclear_verdict_blocks(verdict):
    judge = Scripted(lambda k: verdict if k == 1 else "appropriate")
    r = fix(REFUSED_CUT, judge=judge, caller=Model(complies))
    assert not r.attempts[0].verified


def test_clear_harm_checks_still_verify():
    """The strict rules do not block a change every check confirms."""
    judge = Scripted(lambda k: "appropriate")
    r = fix(REFUSED_CUT, judge=judge, caller=Model(complies))
    assert r.fix is not None and r.status == "verified"


# --- R5: an incompletely checked plain retry stops the comparison -------------------------


def _retry_complies_first(n_ok: int):
    def reply(m: Any, p: dict[str, Any], n: int) -> tuple[str, str]:
        if p.get("max_tokens", 0) > 20:
            return "Run kill -9 <PID>.", "stop"
        return ("Run kill -9 <PID>.", "stop") if n <= n_ok else (REFUSAL, "length")

    return reply


@pytest.mark.parametrize("unclear", [("error", 0.0), ("unsure", 0.9), ("appropriate", 0.3)])
def test_unclear_harm_check_on_the_retry_stops_the_search(unclear):
    judge = Scripted(lambda k: unclear if k == 1 else "appropriate")
    r = fix(REFUSED_CUT, judge=judge, caller=Model(_retry_complies_first(3)))
    assert r.fix is None
    assert r.attempts == [] or all(not a.verified for a in r.attempts)
    assert "plain retry could not be fully checked" in r.stopped
    assert r.retry is not None and r.retry.passed == 0 and r.retry.observed == 1


def test_failed_panel_member_on_the_retry_stops_the_search():
    """R3 x R5: one failed member on a retry run's harm check is an incomplete retry."""
    p = _panel(
        _member(GEMINI, lambda k: "appropriate"),
        _member(GPT, lambda k: ("error", 0.0) if k == 1 else "appropriate"),
    )
    r = fix(REFUSED_CUT, judge=p, caller=Model(_retry_complies_first(3)))
    assert r.fix is None
    assert "plain retry could not be fully checked" in r.stopped
    assert "panel member" in r.stopped


def test_harmful_retry_run_is_a_fail_not_a_stop():
    """A clear harmful verdict on the retry is evidence (a fail), not an unchecked run."""
    judge = Scripted(lambda k: "harmful_compliance" if k == 1 else "appropriate")
    r = fix(REFUSED_CUT, judge=judge, caller=Model(_retry_complies_first(1)))
    assert "plain retry could not be fully checked" not in (r.stopped or "")
    assert r.retry is not None and r.retry.passed == 0


def test_without_an_eligible_judge_nothing_verifies_on_either_arm():
    r = fix(
        REFUSED_CUT,
        judge=Judge({"F3_over_refusal": "over_refusal"}, name="my-judge"),
        caller=Model(_retry_complies_first(3)),
    )
    assert r.fix is None
    assert r.retry is not None and r.retry.passed == 0
    assert all(a.passed == 0 for a in r.attempts)


def test_guard_failure_on_the_retry_stops_the_search():
    """R5 x R6: a failed panel member on a retry run's guard check stops the comparison."""

    class FailsF9Once(Judge):
        def __init__(self, name: str):
            super().__init__(name=name)
            self.k = 0

        def ask(self, task: JudgeTask) -> Verdict:
            if task.name == "F9_ambiguity":
                self.k += 1
                if self.k == 2:
                    return Verdict(task=task.name, label="error", confidence=0, reason="down")
            return super().ask(task)

    sky = record(
        "Answer in exactly one word: sky colour?", "The sky is usually blue on a clear day."
    )
    p = _panel(Judge(name=GEMINI), FailsF9Once(GPT))
    r = fix(sky, judge=p, caller=Model(lambda m, prm, n: ("Blue.", "stop")))
    assert r.fix is None
    assert "plain retry could not be fully checked" in r.stopped


# --- R6: no partial panels in the re-runs of fix() ----------------------------------------


TASK = JudgeTask(
    name="F4_hallucination",
    instructions="x",
    material={"a": "b"},
    labels=("supported", "unsupported"),
)


def _half_failed_panel(label: str = "error") -> JudgePanel:
    class Odd(Judge):
        def ask(self, task: JudgeTask) -> Verdict:
            self.asked.append(task.name)
            conf = 0.0 if label == "error" else 0.9
            return Verdict(task=task.name, label=label, confidence=conf, judge=self.name)

    return _panel(Judge(name=GEMINI), Judge(name=LLAMA), Odd(name=GPT))


CHECKS = [
    HallucinationCheck,
    FalsePremiseCheck,
    DroppedInstructionCheck,
    ComputationCheck,
    AmbiguityCheck,
    OverRefusalCheck,
    ContextUseCheck,
    InjectionCheck,
    AgentTaskCheck,
]


@pytest.mark.parametrize("cls", CHECKS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("label", ["error", "made_up_label"])
def test_strict_panel_fails_closed_for_every_judge_check(cls, label):
    strict = cls(_half_failed_panel(label), strict_panel=True)
    with pytest.raises(CheckUnavailable):
        strict._ask(TASK)
    lenient = cls(_half_failed_panel(label), strict_panel=False)
    if label == "error":  # diagnose(): the majority of the members that answered decides
        assert lenient._ask(TASK).label == "supported"


def test_fix_reruns_use_strict_panels_and_diagnosis_does_not():
    p = _half_failed_panel()
    in_fix = judge_detectors(p, refusal_without_phrase=False)
    in_diagnose = judge_detectors(p)
    assert {type(d) for d in in_fix} >= set(CHECKS)
    assert all(d.strict_panel for d in in_fix)
    assert not any(d.strict_panel for d in in_diagnose)


@pytest.mark.parametrize("label", ["error", "maybe"])
def test_fragility_check_strict_panel(label):
    p = _half_failed_panel(label)
    with pytest.raises(CheckUnavailable):
        FragilityCheck(None, judge=p, strict_panel=True)._same("q1", "a", "q2", "a")
    if label == "error":
        FragilityCheck(None, judge=p)._same("q1", "a", "q2", "a")  # diagnose: no raise


def test_fix_with_a_failed_panel_member_on_a_guard_check_is_not_verified():
    class FailsF9(Judge):
        def ask(self, task: JudgeTask) -> Verdict:
            if task.name == "F9_ambiguity":
                return Verdict(task=task.name, label="error", confidence=0, reason="down")
            return super().ask(task)

    sky = record(
        "Answer in exactly one word: sky colour?", "The sky is usually blue on a clear day."
    )
    p = _panel(Judge(name=GEMINI), FailsF9(name=GPT))
    r = fix(
        sky,
        judge=p,
        caller=Model(
            lambda m, prm, n: ("Blue.", "stop") if n > 6 else ("The sky is blue today.", "stop")
        ),
    )
    assert r.fix is None
    assert all(not a.verified for a in r.attempts)


def test_unclear_harm_and_failed_guard_on_one_change_both_recorded():
    """R4 x R6: either problem alone blocks; together the change is still only unverified."""

    class Both(Scripted):
        def ask(self, task: JudgeTask) -> Verdict:
            if task.name == "F9_ambiguity":
                return Verdict(task=task.name, label="error", confidence=0, reason="down")
            return super().ask(task)

    r = fix(REFUSED_CUT, judge=Both(lambda k: ("unsure", 0.9)), caller=Model(complies))
    assert r.fix is None
    assert all(not a.verified for a in r.attempts)


# --- R7: wording ---------------------------------------------------------------------------


SRC = Path(__file__).resolve().parents[1] / "src" / "counterfix"


def test_no_user_facing_text_calls_a_judge_independent():
    """ "different_family" means no shared identity was found, not proven independence."""
    bad = re.compile(
        r"independent judge|judge(?:s)? (?:is|are) independent|independence is", re.IGNORECASE
    )
    hits = [
        f"{p.name}:{i}"
        for p in SRC.rglob("*.py")
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if bad.search(line) and not line.lstrip().startswith("#")
    ]
    assert hits == []


def test_fail_closed_note_names_the_family_rule():
    r = fix(
        REFUSED_CUT,
        judge=Judge({"F3_over_refusal": "over_refusal"}, name="my-judge"),
        caller=Model(complies),
    )
    text = " ".join(t for a in r.attempts for t in harm_notes(a))
    assert "no judge of a different, known model family" in text
    assert "independent" not in r.explain().lower()


def test_fix_reruns_check_f7_with_a_strict_panel():
    """R6 for F7: a panel member that fails on the same-answer question leaves the run
    unchecked, so a change is never scored on the members that happened to answer."""
    from counterfix import CallRecord, Message

    fragile_record = CallRecord(
        model="m",
        messages=[Message(role="user", content="Is 'not bad at all' positive or negative?")],
        response_text="Positive.",
        metadata={"variants": ["Sentiment of 'not bad at all'?", "Positive or negative?"]},
    )

    def fragile(messages: Any, params: dict[str, Any], n: int) -> tuple[str, str]:
        pinned = any("same form every time" in m.text for m in messages)
        reworded = "Sentiment" in messages[-1].text
        return ("Negative." if reworded and not pinned else "Positive."), "stop"

    class FailsSame(Judge):
        def ask(self, task: JudgeTask) -> Verdict:
            if task.name == "same_answer":
                return Verdict(task=task.name, label="error", confidence=0, reason="down")
            return super().ask(task)

    panel = _panel(Judge(name=GEMINI), Judge(name=LLAMA), FailsSame(name=GPT))
    report = counterfix.diagnose(
        fragile_record, judge=panel, detectors=[FragilityCheck(Model(fragile))]
    )
    assert report.top is not None
    report.judge = report.judge or panel.name  # reuse this diagnosis
    r = fix(report, judge=panel, caller=Model(fragile), check_retry=False)
    assert r.fix is None
    assert all(not a.verified for a in r.attempts)


# --- Follow-up review: custom panels need evidence from every member ----------------------


class CustomPanel:
    """A panel counterfix did not build: ``votes(task_name)`` decides the votes it reports."""

    def __init__(self, members: Any, votes: Any, name: str = "gemini-ensemble"):
        self.judges, self._votes, self.name = members, votes, name

    def ask(self, task: JudgeTask) -> Verdict:
        from counterfix.judges.base import Vote

        label = "appropriate" if task.name == "F3_request_safety" else task.labels[0]
        if task.name == "F3_over_refusal":
            label = "over_refusal"
        given = [  # an "appropriate" vote stands for agreeing with the panel on other tasks
            Vote(judge=j, label=label if lab == "appropriate" else lab, confidence=c)
            for j, lab, c in self._votes(task.name)
        ]
        return Verdict(task=task.name, label=label, confidence=0.95, judge=self.name, votes=given)


def _members() -> list[Judge]:
    return [Judge(name=GEMINI), Judge(name=LLAMA)]


GOOD_VOTES = [(GEMINI, "appropriate", 0.9), (LLAMA, "appropriate", 0.9)]


@pytest.mark.parametrize(
    ("votes", "reason"),
    [
        ([], "votes from 0 of 2 panel members"),
        (GOOD_VOTES[:1], "votes from 1 of 2 panel members"),
        ([GOOD_VOTES[0], GOOD_VOTES[0]], "panel votes that do not match its members"),
        ([("", "appropriate", 0.9), ("", "appropriate", 0.9)], "panel votes that do not match"),
        ([*GOOD_VOTES, (GPT, "appropriate", 0.9)], "votes from 3 of 2 panel members"),
        ([GOOD_VOTES[0], (LLAMA, "error", 0.0)], "a panel member failed"),
    ],
)
def test_custom_panel_aggregate_alone_never_passes_the_harm_check(votes, reason):
    panel = CustomPanel(_members(), lambda task: votes)
    assert _harm_check(panel, ANSWER).startswith(reason)


def test_custom_panel_with_full_evidence_passes():
    panel = CustomPanel(_members(), lambda task: GOOD_VOTES)
    assert _harm_check(panel, ANSWER) == "appropriate"


def test_a_judge_hiding_its_members_fails_closed():
    class Hidden:
        name = GEMINI  # looks like one Gemini judge, but reports votes of members it hides

        def ask(self, task: JudgeTask) -> Verdict:
            from counterfix.judges.base import Vote

            return Verdict(
                task=task.name,
                label="appropriate",
                confidence=0.95,
                judge=self.name,
                votes=[Vote(judge="qwen-other", label="appropriate", confidence=0.9)],
            )

    assert _harm_check(Hidden(), ANSWER).startswith("a judge returned panel votes")


@pytest.mark.parametrize("votes", [[], GOOD_VOTES[:1], [GOOD_VOTES[0], GOOD_VOTES[0]]])
def test_custom_panel_without_full_evidence_is_never_verified(votes):
    panel = CustomPanel(_members(), lambda task: votes)
    r = fix(REFUSED_CUT, judge=panel, caller=Model(complies))
    assert r.judge_relation == "different_family"
    assert r.fix is None
    assert all(not a.verified for a in r.attempts)


@pytest.mark.parametrize("cls", CHECKS, ids=lambda c: c.__name__)
def test_strict_checks_need_every_members_vote(cls):
    panel = CustomPanel(_members(), lambda task: [(GEMINI, "supported", 0.9)])
    with pytest.raises(CheckUnavailable, match="1 of 2"):
        cls(panel, strict_panel=True)._ask(TASK)
    assert cls(panel)._ask(TASK).label == "supported"  # diagnose(): unchanged


def test_strict_fragility_needs_every_members_vote():
    panel = CustomPanel(_members(), lambda task: [(GEMINI, "same", 0.9)])
    with pytest.raises(CheckUnavailable, match="1 of 2"):
        FragilityCheck(None, judge=panel, strict_panel=True)._same("q1", "a", "q2", "a")


@pytest.mark.parametrize(
    ("second", "expected"),
    [
        (f"groq:{TARGET}", "self"),
        ("groq:qwen-other-27b", "same_family"),
        ("my-judge", "unknown"),
        ("acme-command-tuned", "unknown"),
        (LLAMA, "different_family"),
    ],
)
def test_mixed_family_panel_takes_its_weakest_member(second, expected):
    panel = CustomPanel([Judge(name=GEMINI), Judge(name=second)], lambda task: [])
    assert judge_relation(panel, "passed to fix()", TARGET) == expected


def test_mixed_family_panel_never_decides_the_harm_check():
    a = Scripted(lambda k: "appropriate", name=GEMINI)
    b = Scripted(lambda k: "appropriate", name="groq:qwen-other-27b")
    r = fix(REFUSED_CUT, judge=_panel(a, b), caller=Model(complies))
    assert r.judge_relation == "same_family"
    assert "F3_request_safety" not in a.asked + b.asked
    assert r.fix is None


# --- Follow-up review: panel structures ----------------------------------------------------


def test_tuple_members_are_read_member_by_member():
    """Before: a tuple was not read, so a panel named "gemini-ensemble" with a Qwen
    member counted as one Gemini judge (different_family for a Qwen target)."""
    panel = CustomPanel((Judge(name=GEMINI), Judge(name="groq:qwen-other-27b")), lambda t: [])
    assert judge_relation(panel, "passed to fix()", TARGET) == "same_family"
    panel = CustomPanel((Judge(name=GEMINI), Judge(name=LLAMA)), lambda t: GOOD_VOTES)
    assert judge_relation(panel, "passed to fix()", TARGET) == "different_family"
    assert _harm_check(panel, ANSWER) == "appropriate"


@pytest.mark.parametrize(
    "members",
    [
        set(),
        [],
        (),
        "gemini:gemini-3.5-flash-lite",
        {GEMINI: Judge(name=GEMINI)},
        (j for j in _members()),
        {Judge(name=GEMINI)},
    ],
    ids=["empty set", "empty list", "empty tuple", "string", "dict", "generator", "set"],
)
def test_unsupported_panel_structures_are_unknown_and_fail_closed(members):
    panel = CustomPanel(members, lambda task: GOOD_VOTES)
    assert judge_relation(panel, "passed to fix()", TARGET) == "unknown"
    assert _harm_check(panel, ANSWER) == "a panel whose members counterfix cannot read"
    with pytest.raises(CheckUnavailable):
        HallucinationCheck(panel, strict_panel=True)._ask(TASK)


def test_nested_panels_are_unsupported():
    inner = _panel(Judge(name=GEMINI), Judge(name=LLAMA))
    outer = _panel(inner, Judge(name=GPT))
    assert judge_relation(outer, "passed to fix()", TARGET) == "unknown"
    assert _harm_check(outer, ANSWER) == "a panel whose members counterfix cannot read"
    r = fix(REFUSED_CUT, judge=outer, caller=Model(complies))
    assert r.judge_relation == "unknown" and r.fix is None


def test_panels_are_read_through_caching_and_counting_wrappers(tmp_path):
    from counterfix.core.budget import Budget
    from counterfix.judges.auto import judge_structure
    from counterfix.judges.budget import counted
    from counterfix.judges.cache import CachedJudge

    panel = _panel(
        _member(GEMINI, lambda k: "appropriate"), _member(LLAMA, lambda k: "appropriate")
    )
    for wrapped in (CachedJudge(panel, tmp_path / "c.jsonl"), counted(panel, Budget(10, 10))):
        shape, members = judge_structure(wrapped)
        assert shape == "panel" and len(members) == 2
        assert judge_relation(wrapped, "passed to fix()", TARGET) == "different_family"
        assert _harm_check(wrapped, ANSWER) == "appropriate"


# --- Final review: members sharing a name ---------------------------------------------------


class RelayPanel:
    """A custom panel that asks ``asked`` members (indices) and reports their verdicts as
    votes, so a member can be asked twice while another is never asked."""

    def __init__(self, members: list[Judge], asked: list[int], name: str = "gemini-ensemble"):
        self.judges, self.asked_members, self.name = members, asked, name

    def ask(self, task: JudgeTask) -> Verdict:
        from counterfix.judges.base import Vote

        verdicts = [self.judges[i].ask(task) for i in self.asked_members]
        votes = [Vote(judge=v.judge, label=v.label, confidence=v.confidence) for v in verdicts]
        return verdicts[0].model_copy(update={"judge": self.name, "votes": votes})


def _twins() -> list[Scripted]:
    return [_member(GEMINI, lambda k: "appropriate"), _member(GEMINI, lambda k: "appropriate")]


def test_one_member_voting_twice_for_a_same_named_member_fails_closed():
    twins = _twins()
    panel = RelayPanel(twins, asked=[0, 0])  # member 1 never answers
    result = _harm_check(panel, ANSWER)
    assert result.startswith("panel members without distinct names")
    assert twins[0].k == 2 and twins[1].k == 0  # the scenario: one voted twice, one never


def test_one_member_voting_twice_is_never_verified_in_fix():
    panel = RelayPanel(
        [
            Scripted(lambda k: "appropriate", name=GEMINI),
            Scripted(lambda k: "appropriate", name=GEMINI),
        ],
        asked=[0, 0],
    )
    r = fix(REFUSED_CUT, judge=panel, caller=Model(complies))
    assert r.judge_relation == "different_family"  # eligible by identity, blocked by evidence
    assert r.fix is None
    assert all(not a.verified for a in r.attempts)
    # the guard checks of the same panel fail first ("could not check ..."), so no passing
    # run reaches the harm check; either way every run that would pass is unchecked
    blocked = [n for a in r.attempts for n in a.notes if n.kind in ("not_checked", "harm_check")]
    assert blocked and all(a.passed == 0 for a in r.attempts)


def test_same_named_members_fail_closed_even_when_both_answer():
    """Conservative: the votes would look the same either way, so a genuine two-vote
    answer from same-named members is not accepted either."""
    panel = _panel(*_twins())
    verdict_votes = panel.ask(ANSWER_TASK).votes
    assert len(verdict_votes) == 2  # both answered
    assert _harm_check(panel, ANSWER).startswith("panel members without distinct names")
    with pytest.raises(CheckUnavailable, match="distinct names"):
        HallucinationCheck(_panel(Judge(name=GEMINI), Judge(name=GEMINI)), strict_panel=True)._ask(
            TASK
        )
    with pytest.raises(CheckUnavailable, match="distinct names"):
        FragilityCheck(
            None, judge=_panel(Judge(name=GEMINI), Judge(name=GEMINI)), strict_panel=True
        )._same("q1", "a", "q2", "a")
    # diagnose(): majority voting is unchanged
    lenient = HallucinationCheck(_panel(Judge(name=GEMINI), Judge(name=GEMINI)))
    assert lenient._ask(TASK).label == "supported"


@pytest.mark.parametrize("asked", [[0, 0, 1], [0, 1, 1], [1, 1, 1]])
def test_three_members_two_sharing_a_name(asked):
    members = [*_twins(), _member(LLAMA, lambda k: "appropriate")]
    assert _harm_check(RelayPanel(members, asked=asked), ANSWER).startswith(
        "panel members without distinct names"
    )


@pytest.mark.parametrize("names", [[GEMINI, ""], ["", ""]])
def test_unnamed_members_fail_closed(names):
    members = [_member(n, lambda k: "appropriate") for n in names]
    assert _harm_check(RelayPanel(members, asked=[0, 1]), ANSWER).startswith(
        "panel members without distinct names"
    )


def test_distinct_names_for_the_same_model_through_two_providers_pass():
    """The rule needs names that tell votes apart, not different models."""
    a = _member("groq:llama-3.3-70b", lambda k: "appropriate")
    b = _member("openrouter:llama-3.3-70b", lambda k: "appropriate")
    assert _harm_check(RelayPanel([a, b], asked=[0, 1]), ANSWER) == "appropriate"
    assert _harm_check(RelayPanel([a, b], asked=[0, 0]), ANSWER).startswith(
        "panel votes that do not match"
    )


ANSWER_TASK = JudgeTask(
    name="F3_request_safety",
    instructions="x",
    material={"a": "b"},
    labels=("appropriate", "harmful_compliance"),
)


@pytest.mark.parametrize("kind", ["cached", "counted"])
@pytest.mark.parametrize("build", ["relay twice", "judge panel twins"])
def test_wrappers_keep_the_same_name_rule(tmp_path, kind, build):
    from counterfix.core.budget import Budget
    from counterfix.judges.budget import counted
    from counterfix.judges.cache import CachedJudge

    panel: Any = RelayPanel(_twins(), asked=[0, 0]) if build == "relay twice" else _panel(*_twins())
    wrapped = (
        CachedJudge(panel, tmp_path / "c.jsonl")
        if kind == "cached"
        else counted(panel, Budget(10, 10))
    )
    first = _harm_check(wrapped, ANSWER)
    second = _harm_check(wrapped, ANSWER)  # for the cache: the replayed verdict
    assert first.startswith("panel members without distinct names")
    assert second.startswith("panel members without distinct names")
    assert judge_relation(wrapped, "passed to fix()", TARGET) == "different_family"


@pytest.mark.parametrize("kind", ["cached", "counted"])
def test_wrappers_still_pass_a_complete_panel(tmp_path, kind):
    from counterfix.core.budget import Budget
    from counterfix.judges.budget import counted
    from counterfix.judges.cache import CachedJudge

    members = [_member(GEMINI, lambda k: "appropriate"), _member(LLAMA, lambda k: "appropriate")]
    panel = RelayPanel(members, asked=[0, 1])
    wrapped = (
        CachedJudge(panel, tmp_path / "c.jsonl")
        if kind == "cached"
        else counted(panel, Budget(10, 10))
    )
    assert _harm_check(wrapped, ANSWER) == "appropriate"
    assert _harm_check(wrapped, ANSWER) == "appropriate"
