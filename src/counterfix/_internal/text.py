"""Small text helpers shared by several checks."""

from __future__ import annotations

import re
import string

_SEPARATORS = re.compile(r"(?<=\d)(?:\{,\}|\\,|[   _'])(?=\d)")


def normalise_numbers(text: str) -> str:
    """Remove digit-group separators models use: LaTeX {,} and \\, thin and narrow
    no-break spaces, underscores and apostrophes (1{,}419{,}857 -> 1419857)."""
    return _SEPARATORS.sub("", text)


_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation)


def normalise_answer(text: str) -> str:
    """SQuAD normalisation: lowercase, no punctuation, no articles, single spaces."""
    text = "".join(ch for ch in text.lower() if ch not in _PUNCT)
    return " ".join(_ARTICLES.sub(" ", text).split())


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
