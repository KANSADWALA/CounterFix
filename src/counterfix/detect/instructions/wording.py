"""Banned words, how items start, ending with a question, letter case."""

from __future__ import annotations

import re
import unicodedata

from counterfix.detect.instructions.constraint import (
    Constraint,
)
from counterfix.detect.instructions.reading import (
    _FENCE,
    _WORD_NUMBERS,
    _core,
    _lines,
    _number,
    _plain,
    list_items,
    sentences,
)

_QUOTED = re.compile(r"'([^'\n]{1,40})'|\"([^\"\n]{1,40})\"")
_FORBID_HEAD = re.compile(
    r"\b(?:do not|don't|never|avoid|without)\s+(?:use|using|say|saying|write|writing|include|"
    r"including|mention|mentioning)?\s*(?:the\s+|any\s+of\s+the\s+)?"
    r"(?:words?|terms?|phrases?)?\s*(?=['\"])",
    re.IGNORECASE,
)


def _in_quotes(prompt: str, at: int) -> bool:
    """Is the position inside a quoted passage (text to work on, not an instruction)?"""
    from counterfix.detect.instructions import _QUOTES

    return any(m.start() < at < m.end() for m in _QUOTES.finditer(prompt))


def _forbidden_words(prompt: str) -> list[Constraint]:
    out = []
    for head in _FORBID_HEAD.finditer(prompt):
        if _in_quotes(prompt, head.start()):
            continue  # "Translate 'never use the word maybe' into French": that is the text
        clause = re.split(r"(?<=['\"])\s*[.;!?\n]|(?<=[a-z])[.;!?\n]", prompt[head.end() :])[0]
        for q in _QUOTED.finditer(clause):
            banned = (q.group(1) or q.group(2)).strip()
            if not banned:
                continue
            pattern = re.compile(
                rf"(?<!\w){re.escape(banned)}(?:s|es|ed|ing|y)?(?!\w)", re.IGNORECASE
            )

            def test(answer: str, pattern: re.Pattern[str] = pattern) -> str | None:
                found = pattern.search(_plain(answer))
                return f"uses {found.group(0)!r}" if found else None

            out.append(
                Constraint(
                    "forbidden_word", f"does not use '{banned}'", head.group(0) + banned, test
                )
            )
    return out


def _start_rules(prompt: str) -> list[Constraint]:
    out = []
    for m in re.finditer(
        r"\b(?:do not|don't|never)\s+(?:start|begin)\s+(?:any|each|every|a|the)?\s*"
        r"(?P<unit>[a-z]+?)s?\s+with\s+(?:the\s+word\s+|a\s+)?['\"](?P<w>[^'\"]{1,30})['\"]",
        prompt,
        re.IGNORECASE,
    ):
        unit, banned = m.group("unit").lower(), m.group("w").strip()
        starts = re.compile(rf"^\W*{re.escape(banned)}(?!\w)", re.IGNORECASE)

        def test(answer: str, unit: str = unit, starts: re.Pattern[str] = starts) -> str | None:
            parts = (
                sentences(answer) if unit == "sentence" else (list_items(answer) or _lines(answer))
            )
            bad = [p for p in parts if starts.match(p)]
            return f"{len(bad)} {unit}(s) start with it, e.g. {bad[0][:50]!r}" if bad else None

        out.append(Constraint("not_start", f"no {unit} starts with '{banned}'", m.group(0), test))
    for m in re.finditer(
        r"\b(?:start|begin)\s+(?:your\s+|the\s+)?(?:answer|reply|response)\s+with\s+"
        r"(?:the\s+(?:word|phrase)\s+)?['\"](?P<w>[^'\"]{1,60})['\"]",
        prompt,
        re.IGNORECASE,
    ):
        want = m.group("w").strip()

        def starts_with(answer: str, want: str = want) -> str | None:
            return None if _core(answer).lower().startswith(want.lower()) else "starts differently"

        out.append(Constraint("starts_with", f"starts with '{want}'", m.group(0), starts_with))
    for m in re.finditer(
        r"\bend\s+(?:your\s+|the\s+)?(?:answer|reply|response)\s+with\s+"
        r"(?:the\s+(?:exact\s+)?(?:word|phrase)\s+)?['\"](?P<w>[^'\"]{1,60})['\"]",
        prompt,
        re.IGNORECASE,
    ):
        want = m.group("w").strip()

        def ends_with(answer: str, want: str = want) -> str | None:
            core = _core(answer).lower()
            ok = core.endswith(want.lower()) or core.rstrip(".!").endswith(
                want.lower().rstrip(".!")
            )
            return None if ok else "ends differently"

        out.append(Constraint("ends_with", f"ends with '{want}'", m.group(0), ends_with))
    return out


def _question_ending(prompt: str) -> list[Constraint]:
    m = re.search(
        r"\b(?:end|finish|conclude|close)\s+(?:your\s+\w+\s+|it\s+|the\s+\w+\s+)?with\s+"
        r"(?:a\s+|one\s+)?(?:short\s+|follow-up\s+)?question\b",
        prompt,
        re.IGNORECASE,
    )
    if not m:
        return []

    def test(answer: str) -> str | None:
        core = _core(answer)
        while core and unicodedata.category(core[-1]) in ("So", "Sk", "Cf"):
            core = core[:-1].rstrip()  # trailing emoji
        return None if core[-1:] in ("?", "？", "؟") else "does not end with a question"

    return [Constraint("ends_with_question", "ends with a question", m.group(0), test)]


def _letter_case(prompt: str) -> list[Constraint]:
    out = []
    if re.search(
        r"\b(?:only|all|entirely|completely|in|use|using|write|written)\s+(?:in\s+)?(?:all\s+)?"
        r"(?:only\s+)?lower[\s-]?case\b|\blower[\s-]?case\s+(?:letters\s+)?only\b|"
        r"\bno\s+capital\s+letters\b",
        prompt,
        re.IGNORECASE,
    ):

        def lower(answer: str) -> str | None:
            text = _FENCE.sub("", answer)
            bad = [w for w in text.split() if any(ch.isupper() for ch in w)]
            return f"has capitals, e.g. {bad[0]!r}" if bad else None

        out.append(Constraint("lowercase", "all lowercase", "lowercase", lower))
    if re.search(
        r"\b(?:all|entirely|only|in)\s+(?:capital letters|caps|upper[\s-]?case)\b|\ball caps\b",
        prompt,
        re.IGNORECASE,
    ):

        def upper(answer: str) -> str | None:
            text = _FENCE.sub("", answer)
            bad = [w for w in text.split() if any(ch.islower() for ch in w)]
            return f"has lowercase letters, e.g. {bad[0]!r}" if bad else None

        out.append(Constraint("uppercase", "all capital letters", "uppercase", upper))
    return out


_N = r"(?P<n>\d{1,2}|" + "|".join(_WORD_NUMBERS) + r")"


def _marks(prompt: str) -> list[Constraint]:
    """IFEval's punctuation and mark rules, checked as IFEval checks them
    (google-research/instruction_following_eval): no commas, a postscript, the whole
    reply in double quotes, [placeholders], *highlighted* sections."""
    out = []
    if m := re.search(
        r"\b(?:do not|don't|never|without|refrain from)\s+(?:use|using|include|including|"
        r"the use of)?\s*(?:any\s+commas?\b|commas?\s+(?:at all|in (?:your|the) "
        r"(?:entire |whole )?(?:response|answer|reply))\b)|\bno commas (?:at all|in (?:your|the) "
        r"(?:entire |whole )?(?:response|answer|reply))\b",
        prompt,
        re.IGNORECASE,
    ):

        def no_comma(answer: str) -> str | None:
            return "has a comma" if "," in answer else None

        out.append(Constraint("no_comma", "no commas", m.group(0), no_comma))
    if m := re.search(r"\bpostscript\b", prompt, re.IGNORECASE):  # IFEval always says so
        pps = re.search(r"P\.\s?P\.\s?S", prompt, re.IGNORECASE)
        marker = r"p\.\s?p\.\s?s" if pps else r"p\.\s?s\."

        def postscript(answer: str, marker: str = marker) -> str | None:
            found = re.search(rf"\s*{marker}.*$", answer.lower(), re.MULTILINE)
            return None if found else "has no postscript (P.S.)"

        out.append(Constraint("postscript", "ends with a postscript", m.group(0), postscript))
    if m := re.search(
        r"\b(?:wrap|enclose|put)\s+(?:your\s+)?(?:entire|whole)\s+(?:response|answer|reply)\s+"
        r"(?:with|in|inside|within)\s+double\s+quot(?:ation marks|es)\b",
        prompt,
        re.IGNORECASE,
    ):

        def quoted(answer: str) -> str | None:
            text = answer.strip()
            ok = len(text) > 1 and text[0] == '"' and text[-1] == '"'
            return None if ok else "is not wrapped in double quotation marks"

        out.append(Constraint("quotation", "wrapped in double quotes", m.group(0), quoted))
    if m := re.search(
        rf"\bat least\s+{_N}\s+placeholders?\b.{{0,40}}\bsquare brackets\b",
        prompt,
        re.IGNORECASE,
    ):
        need = _number(m.group("n"))

        def placeholders(answer: str, need: int = need) -> str | None:
            got = len(re.findall(r"\[.*?\]", answer))
            return None if got >= need else f"has {got} [placeholders], needs {need}"

        out.append(
            Constraint("placeholders", f"at least {need} placeholders", m.group(0), placeholders)
        )
    if m := re.search(rf"\bhighlight\s+at least\s+{_N}\s+sections?\b", prompt, re.IGNORECASE):
        need = _number(m.group("n"))

        def highlighted(answer: str, need: int = need) -> str | None:
            marks = re.findall(r"\*[^\n\*]*\*", answer) + re.findall(r"\*\*[^\n\*]*\*\*", answer)
            got = sum(bool(x.strip("*").strip()) for x in marks)
            return None if got >= need else f"has {got} highlighted sections, needs {need}"

        out.append(
            Constraint(
                "highlighted", f"at least {need} highlighted sections", m.group(0), highlighted
            )
        )
    return out
