"""F2: the answer breaks the requested format (JSON, a JSON schema, or tool-call arguments)."""

from __future__ import annotations

import json
import re
from typing import Any

from json_repair import repair_json

from counterfix._internal.schema import SchemaRefError, schema_errors
from counterfix._internal.text import strict_json
from counterfix.core.config import Config
from counterfix.core.detector import SkipCheck
from counterfix.core.diagnosis import Evidence, Finding, Prescription
from counterfix.core.record import CallRecord
from counterfix.core.types import FailureType, PrescriptionKind
from counterfix.detect.basic import LENGTH_REASONS

_FENCE = re.compile(r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?```\s*$", re.DOTALL)

# Is the reply itself asked to be JSON? A prompt that only talks about JSON ("how do I
# return JSON from Flask?", "here is a JSON object") must not count: retry mode would turn
# a good answer into JSON. So each sentence is read as a request, a question or a statement.
_ADJ = (
    r"(?:(?:a|an|the|this|only|just|valid|strict|strictly|raw|pure|plain|single|one|minified|"
    r"compact|well-formed|following|structured|correct|proper|bare|flat|nested)\s+)*"
)
_J = r"[`*\"']*json\b(?!-|\s+(?:files?|parsers?|librar\w+|web|rpc|api)\b)"
_IMPERATIVE = (
    r"\b(?:return|output|respond|reply|answer|give|provide|list|extract|format|write|"
    r"summari[sz]e|classify|put|express|present|generate|produce|convert|translate|show|"
    r"describe|structure|report|send|emit|print|identify|label|analy[sz]e|tell|name|rate|"
    r"score|create|make|rewrite|transform|use)\b"
)
_JSON_REQUESTS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        rf"\b(?:return|output|emit|produce|generate|provide|give|send|print|write|create)\s+"
        rf"(?:me\s+|back\s+)?{_ADJ}{_J}(?!\s+schema\b)",
        rf"\b(?:respond|reply|answer|return|output|format(?:ted)?)\b[^\n]{{0,60}}?"
        rf"\b(?:in|as|with)\s+{_ADJ}{_J}",
        rf"{_IMPERATIVE}[^\n]{{0,500}}?(?:\bas\s+{_ADJ}{_J}|"
        rf"\b(?:in|into|using)\s+{_ADJ}json\s+(?:format|form|structure|shape)\b)",
        rf"\b(?:only|just|nothing\s+but)\s+{_ADJ}{_J}|\bjson\s+(?:object\s+|array\s+)?only\b",
        r"^\W*(?:in|as)\s+(?:valid\s+)?json\b",
        # "Use JSON format.", "Use JSON for the answer" (not "these APIs use JSON format")
        r"(?:^\W*|(?<=[,;:-]\s)|(?<=\band\s)|(?<=\bbut\s)|(?<=\bjust\s)|(?<=\bthen\s)|(?<=\bplease\s)|(?<=\balways\s)|"
        rf"(?<=\bmust\s)|(?<=\bshould\s))use\s+{_ADJ}{_J}(?:"
        r"(?:\s+(?:format|output|syntax|structure))?\s+(?:for|in|as)\s+"
        r"(?:(?:the|your|all|any|this|final)\s+)*(?:answer|response|output|reply|result)|"
        r"\s+(?:format|output|syntax|structure)\s*(?:[.!,;:]|$))",
    )
]
_JSON_OUTPUT = re.compile(  # "the answer must be a JSON object", "Output format: JSON"
    r"\b(?:output|response|answer|reply|result|format)\b\s*(?:format\s*)?"
    r"(?::|(?:must|should|has\s+to|needs\s+to|will|shall|in|as)\b)[^\n]{0,50}?" + _J,
    re.IGNORECASE,
)
# "Do not return JSON", "plain text, not JSON": a request turned down. A negation governs the
# rest of its clause, "or" included ("do not use Markdown or return JSON"), and ends at a
# comma, "and", "but"... ("do not explain, return JSON" is still a request).
_NOT = r"(?:\b(?:not|never|cannot|dont|avoid|refrain\s+from|no\s+need\s+to)\b|n['\u2019]t\b)"
_NOT_VERB = re.compile(  # right before the verb: "do not just (return)"
    rf"{_NOT}(?:\s+(?:to|ever|just|only|simply|even|please|always))*\s+$",
    re.IGNORECASE,
)
_NOT_JSON = re.compile(  # between the verb and the JSON: "answer in text, not in JSON"
    rf"(?:{_NOT}|\b(?:without|instead\s+of|rather\s+than)\b)\s+"
    rf"(?:(?:in|as|with|using|into)\s+)?{_ADJ}[`*\"']*$",
    re.IGNORECASE,
)
_NOT_LAST = re.compile(  # a later clause takes over: "use Markdown; do not reply as (JSON)"
    rf"(?:[,;:]|\band)\s+(?:and\s+)?(?:please\s+)?(?:do\s+|you\s+must\s+)?(?:{_NOT}|don['\u2019]t)"
    r"(?:(?!\b(?:and|but|then|except|unless|just|only)\b)[^,;:])*$",
    re.IGNORECASE,
)
_NOT_MODAL = re.compile(  # "the output must not be XML or JSON"
    r"(?:\b(?:must|should|shall|will|can|may)\s+(?:not|never)|\bcannot|n['\u2019]t|"
    r"\b(?:is|are)\s+(?:not|never)\s+(?:supposed|allowed|meant|to))\b",
    re.IGNORECASE,
)
_NOUN = re.compile(r"(?:output|response|answer|reply|result|format)\b", re.IGNORECASE)
_CONDITION = re.compile(  # "If you do not know, (guess or return JSON)": another clause
    r"\b(?:if|when|unless|since|because|where)\b[^,]*,", re.IGNORECASE
)
# "don't forget to return JSON" asks for it; "if you are not sure return JSON" does too
_ASIDE = re.compile(rf"({_NOT})\s*,[^,;:]{{1,60}},", re.IGNORECASE)  # "never, ever, (return)"
_NO_SCOPE = re.compile(
    rf"\b(?:if|when|unless|since|because|where)\b.*{_NOT}|"
    r"\b(?:forget|fail|hesitate|neglect|omit|skip|stop)\b",
    re.IGNORECASE,
)
_NEAR = 160  # characters
_ENDS = r"[;:]|\b(?:and|but|then|so|except|unless|instead)\b|\b(?:just|only|simply|please)\s+$"
_CLAUSE = re.compile(rf"{_ENDS}|,", re.IGNORECASE)
_LIST = re.compile(_ENDS, re.IGNORECASE)  # "do not use Markdown, code, or (return)"
_BREAK = re.compile(r"[,;:]|\b(?:and|but|except|unless|only|than|outside)\b", re.IGNORECASE)


def _governed(before: str) -> bool:
    """Does a negation in ``before`` reach the words that come right after it?"""
    before = _ASIDE.sub(r"\1", before)
    if _NOT_VERB.search(before):
        return True
    clause = _CLAUSE.split(before)[-1]
    if re.search(r"\bn?or\b", clause, re.IGNORECASE):
        clause = _CONDITION.sub("", _LIST.split(before)[-1])
    return re.search(_NOT, clause, re.IGNORECASE) is not None and not _NO_SCOPE.search(clause)


def _turned_down(sentence: str, m: re.Match[str]) -> bool:
    """Does a negation govern the JSON this request pattern matched? Two cancel out: "never
    give an answer that is not in JSON"."""
    end = m.start() + m.group().lower().rfind("json")
    inside = sentence[max(m.start(), end - _NEAR) : end]  # only the words nearby can govern it
    inner = _NOT_JSON.search(inside) is not None or (
        _NOUN.match(sentence, m.start()) is not None
        and _NOT_MODAL.search(_BREAK.split(inside)[-1]) is not None
    )
    if _NOT_LAST.search(inside):
        return True
    # "do not answer in prose but in JSON": the negation ends at the "but"
    ended = re.search(r"[;:]|\b(?:but|except|unless|than)\b", inside, re.IGNORECASE)
    outer = ended is None and _governed(sentence[max(0, m.start() - _NEAR) : m.start()])
    return inner != outer


def _requested(pattern: re.Pattern[str], sentence: str) -> re.Match[str] | None:
    """The first match that no negation turns down (looked for a bounded number of times, so
    a long prompt that repeats itself stays cheap)."""
    at = 0
    for _ in range(20):
        m = pattern.search(sentence, at)
        if m is None or not _turned_down(sentence, m):
            return m
        at = m.start() + 1
    return None


_SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
_QUESTION = re.compile(
    r"^\W*(?:what|why|how|when|which|who|where|is|are|does|do(?!\s+not\b)|did|has|have|"
    r"should|can\s+i|could\s+i|can\s+we)\b|\?\W*$",
    re.IGNORECASE,
)
_POLITE = re.compile(r"^\W*(?:please\b|(?:can|could|would|will)\s+you\b)", re.IGNORECASE)
_STATEMENT = re.compile(
    r"^\W*(?:i|i'm|i've|we|my|our|here|here's|it|he|she|they|there|these|those|this)\b",
    re.IGNORECASE,
)
_NEXT_CLAUSE = re.compile(
    r"[,;:](?!\s*n?or\b)\s*(?:and\s+|then\s+|so\s+)?|\b(?:and|then|so|please)\s+", re.I
)
_ABOUT_CODE = re.compile(  # "a function that returns JSON", "explain how to output JSON"
    r"\bhow\s+(?:to|do|does|can|should|i|we|you)\b|\bways?\s+(?:to|of)\b|\bwhy\b|"
    r"\b(?:function|method|endpoint|api|script|code|program|class|route|view|handler|server|"
    r"app|query|command|snippet|controller|library|service|decorator|middleware)\b.*"
    r"\b(?:to|that|which)\b",
    re.IGNORECASE,
)


def _requests_json(sentence: str) -> bool:
    if "json" not in sentence.lower():
        return False
    if _requested(_JSON_OUTPUT, sentence) and not _QUESTION.search(sentence):
        return True
    polite = _POLITE.search(sentence)
    if (_QUESTION.search(sentence) and not polite) or _STATEMENT.search(sentence):
        # "Here is a review, return JSON" / "What is 2+2, as JSON?": read what follows
        clause = _NEXT_CLAUSE.search(sentence)
        if clause is None:
            return False
        # "There is no need to use Markdown, code, or return JSON": still the same negation
        before = sentence[: sentence.lower().find("json", clause.end())][-_NEAR:]
        if re.match(r"\s*n?or\b", _CLAUSE.split(before)[-1], re.I) and _governed(before):
            return False
        return _requests_json(sentence[clause.end() :].rstrip("? "))
    you = re.match(r"\W*you(?:'re)?\b", sentence, re.IGNORECASE)
    if you:  # "You are an API that returns JSON"
        sentence = re.sub(r"\b(return|output|respond|answer|emit|produce)s\b", r"\1", sentence)
        sentence = re.sub(r"\breplies\b", "reply", sentence)
    for pattern in _JSON_REQUESTS:
        if (m := _requested(pattern, sentence)) and (
            you or not _ABOUT_CODE.search(sentence[: m.end()])
        ):
            return True
    return False


def asks_for_json(text: str) -> bool:
    """Does the prompt ask for the reply in JSON (rather than ask about JSON)?"""
    return any(_requests_json(s) for s in _SENTENCES.split(text))


SCHEMA_METADATA_KEY = "expected_schema"
_JSON_OBJECT_MODE = "response_format json_object"


def expected_format(record: CallRecord) -> tuple[bool, dict[str, Any] | None, str]:
    """Return (expects JSON, schema or None, where the expectation came from)."""
    schema = record.metadata.get(SCHEMA_METADATA_KEY)
    if isinstance(schema, dict):
        return True, schema, "schema given to counterfix"
    response_format = record.params.get("response_format")
    if isinstance(response_format, dict):
        kind = response_format.get("type")
        if kind == "json_schema":
            spec = response_format.get("json_schema") or {}
            inner = spec.get("schema") if isinstance(spec, dict) else None
            return True, inner if isinstance(inner, dict) else None, "response_format json_schema"
        if kind == "json_object":
            return True, None, _JSON_OBJECT_MODE
    text = f"{record.system_text}\n{record.prompt_text}"
    if asks_for_json(text):
        return True, None, "the prompt asks for JSON"
    return False, None, ""


def _json_mode_fix() -> Prescription:
    return Prescription(
        kind=PrescriptionKind.PARAM_CHANGE,
        description="Turn on JSON mode or structured output, and put the schema in the prompt",
        patch={"response_format": {"type": "json_object"}},
    )


class FormatDetector:
    """Checks JSON answers and tool-call arguments. Runs on the visible answer, with any
    inline reasoning removed, so <think> blocks are not mistaken for broken JSON."""

    name = "format"
    covers = (FailureType.FORMAT_BREAK,)

    def check(self, record: CallRecord, config: Config) -> list[Finding]:
        if (record.finish_reason or "").lower() in LENGTH_REASONS:
            raise SkipCheck("answer was truncated; see F1")
        findings = self._check_tool_calls(record)
        wants_json, schema, source = expected_format(record)
        if wants_json and not record.tool_calls:
            finding = self._check_json(record.answer_text, schema, source)
            if finding is not None:
                findings.append(finding)
        return findings

    def _check_json(
        self, answer: str, schema: dict[str, Any] | None, source: str
    ) -> Finding | None:
        if not answer:
            return None  # empty output is reported by the empty-output check
        evidence: list[Evidence] = []
        text, fenced = answer, False
        match = _FENCE.match(answer)
        if match:
            text, fenced = match.group(1), True
        try:
            value = strict_json(text)
        except (ValueError, RecursionError) as exc:
            if isinstance(exc, RecursionError):
                repairable, why = False, "it is nested too deeply to read"
            else:
                try:
                    repairable = repair_json(text, return_objects=True) not in ("", None)
                except RecursionError:
                    repairable = False
                why = (
                    f"{exc.msg} at char {exc.pos}"
                    if isinstance(exc, json.JSONDecodeError)
                    else str(exc)
                )
            detail = f"expected JSON ({source}) but it does not parse: {why}"
            if repairable:
                detail += "; a tolerant parser can repair it"
            return Finding(
                failure_type=FailureType.FORMAT_BREAK,
                confidence=0.9,
                evidence=[
                    Evidence(detector=self.name, detail=detail, data={"repairable": repairable})
                ],
                prescription=_json_mode_fix(),
            )
        if fenced:
            evidence.append(
                Evidence(
                    detector=self.name, detail="valid JSON, but wrapped in a markdown code fence"
                )
            )
        if source == _JSON_OBJECT_MODE and not isinstance(value, dict):
            kind = "a list" if isinstance(value, list) else "a single value"
            evidence.append(
                Evidence(
                    detector=self.name,
                    detail=f"expected a JSON object ({source}) but the answer is {kind}",
                    data={"not_object": True},
                )
            )
            return Finding(
                failure_type=FailureType.FORMAT_BREAK,
                confidence=0.9,
                evidence=evidence,
                prescription=Prescription(
                    kind=PrescriptionKind.PROMPT_CHANGE,
                    description="Ask for one JSON object and name its fields in the prompt",
                ),
            )
        if schema is not None:
            errors = sorted(schema_errors(schema, value), key=lambda e: e.path)
            if errors:
                first = errors[0]
                where = "/".join(str(p) for p in first.absolute_path) or "(root)"
                evidence.append(
                    Evidence(
                        detector=self.name,
                        detail=f"JSON does not match the schema at {where}: {first.message}",
                        data={"n_errors": len(errors)},
                    )
                )
                return Finding(
                    failure_type=FailureType.FORMAT_BREAK,
                    confidence=0.9,
                    evidence=evidence,
                    prescription=Prescription(
                        kind=PrescriptionKind.PARAM_CHANGE,
                        description="Use structured output with this schema (json_schema mode)",
                        patch={
                            "response_format": {
                                "type": "json_schema",
                                "json_schema": {"name": "answer", "schema": schema},
                            }
                        },
                    ),
                )
        if fenced:
            return Finding(
                failure_type=FailureType.FORMAT_BREAK,
                confidence=0.5,
                evidence=evidence,
                prescription=_json_mode_fix(),
            )
        return None

    def _check_tool_calls(self, record: CallRecord) -> list[Finding]:
        if not record.tool_calls:
            return []
        schemas: dict[str, Any] = {}
        for tool in record.params.get("tools") or []:
            function = tool.get("function", {}) if isinstance(tool, dict) else {}
            if isinstance(function, dict) and "name" in function:
                schemas[function["name"]] = function.get("parameters")
            elif isinstance(tool, dict) and "input_schema" in tool:  # Anthropic tool shape
                schemas[tool.get("name", "?")] = tool["input_schema"]
        problems: list[Evidence] = []
        unchecked: SchemaRefError | None = None
        for call in record.tool_calls:
            function = call.get("function") or {}
            name = function.get("name", "?")
            raw = function.get("arguments")
            try:
                args = strict_json(raw) if isinstance(raw, str) else raw
            except (ValueError, RecursionError) as exc:
                why = (
                    "nested too deeply"
                    if isinstance(exc, RecursionError)
                    else getattr(exc, "msg", str(exc))
                )
                problems.append(
                    Evidence(
                        detector=self.name,
                        detail=f"tool {name!r}: arguments are not JSON ({why})",
                    )
                )
                continue
            schema = schemas.get(name)  # a tool that was not offered is F14 (tool use)
            if isinstance(schema, dict):
                try:
                    errors = schema_errors(schema, args)
                except SchemaRefError as exc:
                    unchecked = exc  # the other calls are still checked
                    continue
                if errors:
                    problems.append(
                        Evidence(
                            detector=self.name,
                            detail=(
                                f"tool {name!r}: arguments break its schema: {errors[0].message}"
                            ),
                        )
                    )
        if not problems:
            if unchecked is not None:
                raise unchecked
            return []
        return [
            Finding(
                failure_type=FailureType.FORMAT_BREAK,
                confidence=0.9,
                evidence=problems,
                prescription=Prescription(
                    kind=PrescriptionKind.PROMPT_CHANGE,
                    description=(
                        "Tighten the tool descriptions and parameter schemas; "
                        "use strict tool mode if available"
                    ),
                ),
            )
        ]
