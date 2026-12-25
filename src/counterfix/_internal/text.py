"""Small text helpers shared by several checks."""

from __future__ import annotations

import re
import string

_SEPARATORS = re.compile(r"(?<=\d)(?:\{,\}|\\,|[   _'])(?=\d)")


def normalise_numbers(text: str) -> str:
    """Remove digit-group separators models use: LaTeX {,} and \\, thin and narrow
    no-break spaces, underscores and apostrophes (1{,}419{,}857 -> 1419857)."""
    return _SEPARATORS.sub("", text)


_ARTICLES = re.compile(r"(?<!\S)(?:a|an|the)(?!\S)")
_PUNCT = set(string.punctuation)
_THOUSANDS = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?![\d,])")


def _changes_value(text: str, i: int) -> bool:
    """Is the punctuation at ``i`` part of a value: inside a number (3.14, 10:30, 1/2), its
    sign or leading point (-5, .5), or the ending of a name such as C#, C++ or A+?"""
    ch, before, after = text[i], text[i - 1] if i else " ", text[i + 1 : i + 2]
    if before.isdigit() and after.isdigit():
        return True
    if ch in "-.":
        number = after.isdigit() or (
            ch == "-" and after in (".", "$") and text[i + 2 : i + 3].isdigit()
        )
        return number and not before.isalnum() and before not in "-._"
    if ch in "#+" and not after.isalnum():
        return before.isalpha() or (before in "#+" and i > 1 and text[i - 2].isalpha())
    return False


def normalise_answer(text: str) -> str:
    """SQuAD normalisation (lowercase, no punctuation, no articles, single spaces), except
    that punctuation which changes a value stays: 1.5 is not 15, -5 is not 5, C# is not C."""
    text = text.lower().replace("\u2212", "-")  # the minus sign some models write
    text = _THOUSANDS.sub(lambda m: m.group().replace(",", ""), text)
    text = "".join(c for i, c in enumerate(text) if c not in _PUNCT or _changes_value(text, i))
    return " ".join(_ARTICLES.sub(" ", text).split())


def same_answer(a: str, b: str) -> bool:
    """Equal after :func:`normalise_answer`. When nothing is left of both ("A" and "the" are
    articles), the plain text decides, so an empty answer never equals "A"."""
    left, right = normalise_answer(a), normalise_answer(b)
    return left == right if left or right else a.strip().lower() == b.strip().lower()


def _references(reference: object) -> list[str]:
    items = [reference] if isinstance(reference, str) else reference
    if not isinstance(items, (list, tuple)):
        return []
    return [n for n in (normalise_answer(str(r)) for r in items) if n]


def has_reference(reference: object) -> bool:
    """True when ``reference`` holds at least one non-empty reference answer."""
    return bool(_references(reference))


def matches_reference(answer: str | None, reference: object) -> bool | None:
    """Does a reference answer appear, as whole words, in the answer (both normalised)?
    None when there is no usable reference or no answer: that is no evidence either way."""
    refs = _references(reference)
    text = normalise_answer(answer or "")
    if not refs or not text:
        return None
    padded = f" {text} "
    return any(f" {r} " in padded for r in refs)


def straight_quotes(text: str) -> str:
    """Curly quotes and apostrophes to straight ones, so patterns stay simple."""
    return text.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')


def _not_json(name: str) -> object:
    raise ValueError(f"{name} is not valid JSON (RFC 8259 has no NaN or Infinity)")


def strict_json(text: str) -> object:
    """``json.loads`` without Python's ``NaN``, ``Infinity`` and ``-Infinity``, which are
    not JSON (RFC 8259) and which other parsers (JavaScript, Go, jq) reject. Raises
    ValueError (``json.JSONDecodeError`` for a syntax error)."""
    import json

    return json.loads(text, parse_constant=_not_json)
