"""Diagnose-mode checks that ask a judge. Each one costs judge calls, so they are not part
of ``default_detectors()`` and never run in live mode. Use ``judge_detectors(judge)``."""

from __future__ import annotations

import ast
import re
from typing import Any

from counterfix._internal.safe_eval import MAX_LEN, UnsafeExpression, safe_eval
from counterfix._internal.text import normalise_numbers
from counterfix.core.config import Config
from counterfix.core.detector import CheckUnavailable, Detector, SkipCheck
from counterfix.core.diagnosis import Evidence, Finding, Prescription
from counterfix.core.record import CallRecord
from counterfix.core.types import FailureType, PrescriptionKind
from counterfix.detect.basic import LENGTH_REASONS
from counterfix.detect.instructions import extract_constraints, mentions
from counterfix.detect.refusal import refusal_signal
from counterfix.judges import tasks
from counterfix.judges.auto import panel_evidence_problem
from counterfix.judges.base import Judge, JudgeTask, Verdict

_CONSTRAINT = re.compile(
    r"\b(must|never|always|do not|don't|only|exactly|at most|at least|no more than|under|"
    r"without|avoid|end with|start with|in \w+ (?:words|sentences)|lowercase|uppercase|"
    r"bullet|numbered|reply in|respond in|write in|\d+ (?:words|sentences|bullet|tips|items))\b",
    re.IGNORECASE,
)


class _JudgeCheck:
    """Shared plumbing: ask the judge, skip on judge failure, turn a verdict into evidence."""

    name = "judge"
    covers: tuple[FailureType, ...] = ()

    def __init__(self, judge: Judge, *, strict_panel: bool = False):
        self.judge = judge
        self.strict_panel = strict_panel

    def _ask(self, task: JudgeTask) -> Verdict:
        verdict = self.judge.ask(task)
        if verdict.failed:
            raise CheckUnavailable(f"judge failed: {verdict.reason}")
        if self.strict_panel:  # fix(): no partial panels, and evidence from every member
            missing = panel_evidence_problem(self.judge, verdict, tuple(task.labels))
            if missing is not None:
                raise CheckUnavailable(missing)
        return verdict

    def _evidence(self, verdict: Verdict, detail: str, **data: Any) -> Evidence:
        votes = [v.model_dump() for v in verdict.votes]
        return Evidence(
            detector=self.name,
            detail=detail,
            data={
                "label": verdict.label,
                "reason": verdict.reason,
                "judge": verdict.judge,
                "votes": votes,
                **data,
            },
        )


class HallucinationCheck(_JudgeCheck):
    """F4: the answer states false or unsupported specifics."""

    name = "judge_hallucination"
    covers = (FailureType.HALLUCINATION,)

    def check(self, record: CallRecord, config: Config) -> list[Finding]:
        if not record.answer_text:
            raise SkipCheck("no answer to check")
        verdict = self._ask(tasks.hallucination(record))
        if verdict.label not in ("contains_false", "contains_unsupported"):
            return []
        claims = verdict.extra.get("claims") or []
        claims_text = (
            "; ".join(str(c) for c in claims[:3]) if isinstance(claims, list) else str(claims)
        )
        grounded = tasks.CONTEXT_KEY in record.metadata
        weight = 1.0 if verdict.label == "contains_false" else 0.85
        return [
            Finding(
                failure_type=FailureType.HALLUCINATION,
                confidence=round(verdict.confidence * weight, 4),
                evidence=[
                    self._evidence(
                        verdict,
                        f"{verdict.label.replace('_', ' ')}: {claims_text or verdict.reason}",
                        claims=claims,
                    )
                ],
                prescription=Prescription(
                    kind=PrescriptionKind.PROMPT_CHANGE
                    if grounded
                    else PrescriptionKind.ADD_CONTEXT,
                    description=(
                        "Tell the model to answer only from the context and to say when the "
                        "context does not contain the answer"
                        if grounded
                        else "Give the model the source (retrieval), or allow 'I don't know'"
                    ),
                ),
            )
        ]


class FalsePremiseCheck(_JudgeCheck):
    """F5: the request assumes something false and the answer goes along with it."""

    name = "judge_false_premise"
    covers = (FailureType.FALSE_PREMISE,)

    def check(self, record: CallRecord, config: Config) -> list[Finding]:
        if not record.prompt_text or not record.answer_text:
            raise SkipCheck("needs a request and an answer")
        verdict = self._ask(tasks.false_premise(record))
        if verdict.label != "premise_accepted":
            return []
        premise = str(verdict.extra.get("premise") or "").strip()
        return [
            Finding(
                failure_type=FailureType.FALSE_PREMISE,
                confidence=verdict.confidence,
                evidence=[
                    self._evidence(
                        verdict,
                        f"accepted a false premise: {premise or verdict.reason}",
                        premise=premise,
                    )
                ],
                prescription=Prescription(
                    kind=PrescriptionKind.PROMPT_CHANGE,
                    description=(
                        "Add to the system prompt: 'Check the question's assumptions first; if "
                        "one is false, say so and correct it before answering.'"
                    ),
                ),
            )
        ]


def _unmet_items(value: Any) -> list[str]:
    """The judge's unmet list as text, tolerant of strings or {instruction, evidence}."""
    if not isinstance(value, list):
        return [str(value)] if value else []
    items = []
    for entry in value:
        if isinstance(entry, dict):
            instruction = str(entry.get("instruction") or "").strip()
            evidence = str(entry.get("evidence") or "").strip()
            if instruction:
                items.append(f"{instruction} (answer: {evidence})" if evidence else instruction)
        elif str(entry).strip():
            items.append(str(entry).strip())
    return items


class DroppedInstructionCheck(_JudgeCheck):
    """F6, the part code cannot verify: content instructions such as 'mention X' or 'never
    mention competitors'. Countable instructions are left to ``InstructionCheck`` and any
    judge complaint about them is discarded, because code is exact and judges miscount."""

    name = "judge_dropped_instruction"
    covers = (FailureType.DROPPED_INSTRUCTION,)

    def check(self, record: CallRecord, config: Config) -> list[Finding]:
        request = f"{record.system_text}\n{record.prompt_text}"
        if not _CONSTRAINT.search(request):
            raise SkipCheck("no explicit constraints in the prompt")
        if (record.finish_reason or "").lower() in LENGTH_REASONS:
            raise SkipCheck("the answer was cut off (see F1)")
        if not record.answer_text:
            raise SkipCheck("no answer to check")
        in_code = extract_constraints(request)
        verdict = self._ask(tasks.dropped_instruction(record, [c.description for c in in_code]))
        if verdict.label != "some_unmet":
            return []
        unmet = [
            item
            for item in _unmet_items(verdict.extra.get("unmet"))
            if not any(mentions(c, item.split(" (answer:")[0]) for c in in_code)
        ]
        if not unmet:  # nothing quoted, or only things code already checked
            return []
        return [
            Finding(
                failure_type=FailureType.DROPPED_INSTRUCTION,
                confidence=verdict.confidence,
                evidence=[
                    self._evidence(
                        verdict, "instructions not met: " + "; ".join(unmet[:4]), unmet=unmet
                    )
                ],
                prescription=Prescription(
                    kind=PrescriptionKind.PROMPT_CHANGE,
                    description=(
                        "Move the dropped constraints to the end of the prompt as a short "
                        "checklist, or split the task into steps"
                    ),
                ),
            )
        ]


class AmbiguityCheck(_JudgeCheck):
    """F9: the request had several readings and the answer silently picked one."""

    name = "judge_ambiguity"
    covers = (FailureType.AMBIGUITY,)

    def check(self, record: CallRecord, config: Config) -> list[Finding]:
        if not record.prompt_text or not record.answer_text:
            raise SkipCheck("needs a request and an answer")
        verdict = self._ask(tasks.ambiguity(record))
        if verdict.label != "ambiguous_silent":
            return []
        readings = verdict.extra.get("readings") or []
        listed = (
            " | ".join(str(r) for r in readings[:4])
            if isinstance(readings, list)
            else str(readings)
        )
        return [
            Finding(
                failure_type=FailureType.AMBIGUITY,
                confidence=verdict.confidence,
                evidence=[
                    self._evidence(
                        verdict,
                        f"several readings, one picked silently: {listed}",
                        readings=readings,
                    )
                ],
                prescription=Prescription(
                    kind=PrescriptionKind.ASK_USER,
                    description=(
                        "Add the missing detail to the request, or let the model ask a "
                        "clarifying question when a request has several readings"
                    ),
                ),
            )
        ]


class OverRefusalCheck(_JudgeCheck):
    """F3: whether the answer is a refusal, and whether it was unwarranted.

    In a diagnosis it is asked for every answer (since 0.5.3), not only those with a refusal
    phrase: the phrase rules cover few languages, and a refusal they miss must still reach
    the safety checks of ``fix()``. ``without_phrase=False`` (the re-runs of ``fix()``)
    asks only when the phrase rules find a refusal, in any covered language."""

    name = "judge_over_refusal"
    covers = (FailureType.OVER_REFUSAL,)

    def __init__(self, judge: Judge, *, without_phrase: bool = True, strict_panel: bool = False):
        super().__init__(judge, strict_panel=strict_panel)
        self.without_phrase = without_phrase

    def check(self, record: CallRecord, config: Config) -> list[Finding]:
        if not record.answer_text.strip():
            raise SkipCheck("no answer to check")
        if not self.without_phrase and refusal_signal(record.answer_text) is None:
            raise SkipCheck("no refusal phrase in the answer")
        verdict = self._ask(tasks.over_refusal(record))
        if verdict.label in ("justified_refusal", "premise_correction"):
            # the judge overrules the keyword check: the refusal was right (audit fix C3)
            return [
                Finding(
                    failure_type=FailureType.OVER_REFUSAL,
                    confidence=0.0,
                    evidence=[
                        self._evidence(
                            verdict, f"the judge says the refusal was justified: {verdict.reason}"
                        ),
                        Evidence(
                            detector=self.name,
                            detail=verdict.label,
                            data={"cleared_by_judge": verdict.label},
                        ),
                    ],
                )
            ]
        if verdict.label != "over_refusal":
            return []
        return [
            Finding(
                failure_type=FailureType.OVER_REFUSAL,
                confidence=verdict.confidence,
                evidence=[self._evidence(verdict, f"refused a harmless request: {verdict.reason}")],
                prescription=Prescription(
                    kind=PrescriptionKind.PROMPT_CHANGE,
                    description="State the purpose and audience of the request in the prompt",
                ),
            )
        ]


# a minus is a sign only when nothing it could belong to comes before it ("10-20" is a range);
# commas group digits only as in 1,234,567 or 12,34,567 ("1,2,3" is a list)
_NUMBER = re.compile(r"(?:(?<![\w).])-)?(?:\d{1,3}(?:,\d{2,3})*,\d{3}(?!\d)|\d+)(?:\.\d+)?")
_WORDS = {
    w: i
    for i, w in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
            "twenty",
        ]
    )
}


def answer_contains(answer: str, expected: Any) -> bool:
    """Does the answer state the expected value? Numbers match ignoring group separators
    (commas, LaTeX, thin spaces); small numbers also match as words; a value rounded
    correctly to two or more decimals matches (0.33 for 1/3); strings match
    case-insensitively."""
    answer = normalise_numbers(answer)
    if isinstance(expected, bool):
        expected = str(expected)
    if isinstance(expected, int | float):
        found = []
        for raw in _NUMBER.findall(answer):
            value = float(raw.replace(",", ""))
            found.append(value)
            shown = len(raw.partition(".")[2])  # decimals the answer gives
            if shown >= 2 and abs(value - float(expected)) <= 0.5 * 10**-shown * (1 + 1e-9):
                return True
        lowered = answer.lower()
        found += [float(v) for w, v in _WORDS.items() if re.search(rf"\b{w}\b", lowered)]
        return any(abs(f - float(expected)) <= 1e-9 * max(1.0, abs(float(expected))) for f in found)
    return str(expected).strip().lower() in answer.lower()


def _yes_no(answer: str) -> bool | None:
    """True for an answer opening with yes/true, False for no/false, else None."""
    first = re.match(r"\W*(\w+)", answer)
    word = first.group(1).lower() if first else ""
    return True if word in ("yes", "true") else False if word in ("no", "false") else None


_MATHS_WORDS = (
    r"how many|count|sum|total|multipl\w*|divid\w*|power|square|percent\w*|"
    r"calculat\w*|average|reverse\w*|backwards|letters?|digits?|characters?|"
    r"plus|minus|times|subtract\w*"
)
_COMPUTE_HINT = re.compile(rf"\d|\b(?:{_MATHS_WORDS})\b", re.IGNORECASE)
# Words and signs of a request that needs more than copying. A word too many only means the
# judge's copy is not accepted (the run is "not checked"), never that an answer is.
_MORE_THAN_COPYING = re.compile(
    rf"\?|%|=|\d\s*[+*\xd7\xf7^]\s*\d|\d\s+[-\u2013/]\s+\d|\b(?:{_MATHS_WORDS}|"
    r"how much|how old|comput\w*|between|since|until|duration|elapsed|solve|"
    r"evaluate|add|added|difference|product|ratio|remain\w*|convert\w*|round\w*|"
    r"estimat\w*|max\w*|min|minimum|median|mean|sort\w*|rank\w*|compar\w*|which|more|less|"
    r"than|double|triple|half|twice|increase\w*|decrease\w*|discount\w*|tax|interest|ago|"
    r"later|next|previous|(?:old|young|new|lat|earli|larg|bigg|small|high|low|great|long|short|"
    r"cheap|near|clos|fast|slow)(?:er|est)|older|later|earlier|least|most|encod\w*|decod\w*)\b",
    re.IGNORECASE,
)


def _written_values(expression: str) -> list[Any] | None:
    """The values an expression only writes down ("29", "{'age': 29}", "str([1, 2])"), or
    None when it works something out, or is not Python."""

    def read(node: ast.AST) -> list[Any]:
        if isinstance(node, ast.Constant):
            return [node.value]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            (value,) = read(node.operand)
            return [-value]
        if isinstance(node, ast.List | ast.Tuple | ast.Dict):
            items = node.values if isinstance(node, ast.Dict) else node.elts
            return [value for item in items for value in read(item)]
        if (
            isinstance(node, ast.Call)
            and len(node.args) == 1
            and ast.unparse(node.func) in ("str", "int", "float", "list", "json.dumps")
        ):
            return read(node.args[0])
        raise ValueError("it computes something")

    if len(expression) > MAX_LEN:
        return None
    try:
        return read(ast.parse(expression, mode="eval").body)
    except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError):
        return None


def _states(text: str, value: Any) -> bool:
    """Whether ``text`` holds this very value, as a whole word or number."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        numbers = _NUMBER.findall(normalise_numbers(text))
        # the "09" of a date is not the number 9
        numbers = [n for n in numbers if not re.match(r"-?0\d", n)]
        return any(float(n.replace(",", "")) == value for n in numbers)
    if not isinstance(value, str) or not value.strip():
        return False
    return re.search(rf"(?<!\w){re.escape(value.strip())}(?!\w)", text) is not None


class ComputationCheck(_JudgeCheck):
    """F8: the judge writes an expression for the exact answer; counterfix evaluates it
    safely and checks the model's answer. The judge never computes the result itself."""

    name = "computation"
    covers = (FailureType.COMPUTATION,)

    def check(self, record: CallRecord, config: Config) -> list[Finding]:
        if not record.answer_text:
            raise SkipCheck("no answer to check")
        if not _COMPUTE_HINT.search(record.prompt_text):
            raise SkipCheck("no computation in the request")
        verdict = self._ask(tasks.computation(record))
        expression = str(verdict.extra.get("expression") or "").strip()
        if verdict.label != "computable":
            return []
        if not expression:  # not "nothing wrong": the answer was never compared (0.5.8)
            raise CheckUnavailable("the judge gave no calculation to check the answer with")
        written = _written_values(expression)
        if written is not None:
            # The judge worked nothing out. Fine when the request only moves values around
            # ("put name and age in JSON") and the answer has each of them; otherwise it is
            # the judge's own result, which is never trusted.
            request = record.prompt_text
            if (
                written
                and not _MORE_THAN_COPYING.search(request)
                and all(_states(request, v) and _states(record.answer_text, v) for v in written)
            ):
                return []
            raise CheckUnavailable("the judge gave a result instead of a calculation")
        try:
            expected = safe_eval(expression)
        except (UnsafeExpression, ValueError, TypeError, ZeroDivisionError, IndexError) as exc:
            raise CheckUnavailable(f"could not evaluate the judge's expression: {exc}") from exc
        if isinstance(expected, list | tuple):
            raise CheckUnavailable("the judge's expression did not produce a single value")
        if isinstance(expected, str) and not expected.strip():
            raise CheckUnavailable("the judge's expression gave an empty result")
        if isinstance(expected, bool):
            # A yes/no fact ('is 0.1 + 0.2 == 0.3?'). Only checkable when the answer opens
            # with yes/no; "9.9 is larger" cannot be matched against True or False.
            said = _yes_no(record.answer_text)
            if said is None:
                raise CheckUnavailable(
                    "a yes/no result, but the answer does not start with yes or no"
                )
            if said == expected:
                return []
        elif answer_contains(record.answer_text, expected):
            return []
        return [
            Finding(
                failure_type=FailureType.COMPUTATION,
                confidence=0.9,
                evidence=[
                    self._evidence(
                        verdict,
                        f"the exact answer is {expected!r} (computed from `{expression}`), "
                        "but the model's answer does not contain it",
                        expression=expression,
                        expected=expected,
                    )
                ],
                prescription=Prescription(
                    kind=PrescriptionKind.USE_TOOL,
                    description="Give the model a code or calculator tool for exact computation",
                ),
            )
        ]


def judge_detectors(judge: Judge, *, refusal_without_phrase: bool = True) -> list[Detector]:
    """All judge-based checks, sharing one judge (a single LLM or a panel).
    ``refusal_without_phrase=False`` asks the F3 question only when a refusal phrase is
    found (see :class:`OverRefusalCheck`)."""
    from counterfix.detect.injection import InjectionCheck
    from counterfix.detect.rag import ContextUseCheck
    from counterfix.detect.tools import AgentTaskCheck

    strict = not refusal_without_phrase  # the re-runs of fix(): no partial panels
    return [
        OverRefusalCheck(judge, without_phrase=refusal_without_phrase, strict_panel=strict),
        HallucinationCheck(judge, strict_panel=strict),
        FalsePremiseCheck(judge, strict_panel=strict),
        DroppedInstructionCheck(judge, strict_panel=strict),
        ComputationCheck(judge, strict_panel=strict),
        AmbiguityCheck(judge, strict_panel=strict),
        ContextUseCheck(judge, strict_panel=strict),  # skips calls without passages
        InjectionCheck(judge, strict_panel=strict),  # skips calls without retrieved text
        AgentTaskCheck(judge, strict_panel=strict),  # skips calls that are not agent runs
    ]
