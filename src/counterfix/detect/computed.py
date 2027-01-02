"""Comparing an answer with a calculation (F8), or with values it only had to copy.

A wrong "correct" is the costly mistake here: it can turn a wrong answer into a verified fix.
So every function that cannot tell says so (:class:`Unclear`), and the check is then reported
as not done.
"""

from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Iterator
from decimal import Decimal, InvalidOperation
from typing import Any

from counterfix._internal.safe_eval import MAX_LEN
from counterfix._internal.text import normalise_numbers


class Unclear(ValueError):
    """The answer cannot be compared, which is not the same as a right answer."""


# a minus is a sign only when nothing it could belong to comes before it ("10-20" is a range);
# commas group digits only as in 1,234,567 or 12,34,567 ("1,2,3" is a list)
_NUMBER = re.compile(
    r"(?:(?<![\w).])-)?(?:\d{1,3}(?:,\d{2,3})*,\d{3}(?!\d)|\d+)(?:\.\d+)?"
    r"(?:[eE][+-]?\d{1,4}(?!\w))?"
)
_WORDS = {
    word: value
    for value, word in enumerate(
        re.findall(
            r"\w+",
            "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
            "fifteen sixteen seventeen eighteen nineteen twenty",
        )
    )
}


def _numbers(text: str) -> list[str]:
    return [raw.replace(",", "") for raw in _NUMBER.findall(normalise_numbers(text))]


def _values(text: str) -> set[Decimal]:
    """Every number in ``text``, exactly; small ones also as words."""
    words = {Decimal(v) for w, v in _WORDS.items() if re.search(rf"\b{w}\b", text.lower())}
    return {Decimal(raw) for raw in _numbers(text)} | words


def _close(found: Decimal, expected: int | float) -> bool:
    """Whole numbers must be equal. A float may differ by its rounding error, never by more
    than 0.001 unless the float itself is that coarse."""
    if isinstance(expected, int):
        return found == expected
    room = min(1e-9 * max(1.0, abs(expected)), max(1e-3, 4 * math.ulp(expected)))
    return abs(found - Decimal(expected)) <= Decimal(room)


def answer_contains(answer: str, expected: Any) -> bool:
    """Does the answer state the expected value? Numbers match ignoring group separators
    (commas, LaTeX, thin spaces); small numbers also match as words; a value rounded
    correctly to two or more decimals matches (0.33 for 1/3); strings match
    case-insensitively."""
    if isinstance(expected, int | float) and not isinstance(expected, bool):
        for raw in _numbers(answer):
            value, shown = Decimal(raw), len(re.split("[eE]", raw)[0].partition(".")[2])
            if _close(value, expected):
                return True
            if shown >= 2 and "e" not in raw.lower() and isinstance(expected, float):
                half = Decimal(5).scaleb(-shown - 1)
                if abs(value - Decimal(expected)) <= half * (1 + Decimal("1e-9")):
                    return True
        return any(_close(value, expected) for value in _values(answer))
    return str(expected).strip().lower() in normalise_numbers(answer).lower()


def yes_no(answer: str) -> bool | None:
    """True for an answer opening with yes/true, False for no/false, else None."""
    first = re.match(r"\W*(\w+)", answer)
    word = first.group(1).lower() if first else ""
    return True if word in ("yes", "true") else False if word in ("no", "false") else None


# --- JSON answers

_NO_JSON = object()
_FENCED = re.compile(r"\A\s*```\w*\s*\n(.*?)\n?\s*```\s*\Z", re.DOTALL)


def _one_of_each(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len({key for key, _ in pairs}) != len(pairs):
        raise Unclear("the answer gives one JSON key twice")
    return dict(pairs)


def _exact(raw: str) -> Decimal:
    value = Decimal(raw)
    if abs(value.adjusted()) > 5000:  # written out, 1e999999999 would fill the memory
        raise InvalidOperation
    return value


_DECODER = json.JSONDecoder(parse_float=_exact, parse_int=_exact, object_pairs_hook=_one_of_each)


def _split_json(answer: str) -> tuple[Any, str]:
    """The JSON of an answer with its numbers exact, or ``_NO_JSON``, and the text around it.
    An object inside other text counts too."""
    fenced = _FENCED.match(answer)
    text = (fenced[1] if fenced else answer).strip()
    at = 0 if text[:1] in ("{", "[") else text.find("{")
    if at < 0:
        return _NO_JSON, text
    try:
        data, end = _DECODER.raw_decode(text, at)
    except Unclear:
        raise
    except InvalidOperation as exc:
        raise Unclear("the answer has a number too large to compare") from exc
    except (ValueError, RecursionError):
        return _NO_JSON, text
    return data, f"{text[:at]} {text[end:]}"


def _same(one: Any, other: Any) -> bool:
    """Equal in value and in JSON type, all the way down (in Python ``True == 1``)."""
    if type(one) is not type(other):
        return False
    if isinstance(one, dict):
        return one.keys() == other.keys() and all(_same(one[k], other[k]) for k in one)
    if isinstance(one, list):
        return len(one) == len(other) and all(map(_same, one, other))
    return bool(one == other)


def _leaves(data: Any, key: str = "") -> Iterator[tuple[str, Any]]:
    """Every value with the key it stands under (a list's values have the list's key)."""
    if isinstance(data, dict):
        for name, value in data.items():
            yield from _leaves(value, str(name))
    elif isinstance(data, list):
        for value in data:
            yield from _leaves(value, key)
    else:
        yield key, data


def _plain(value: Any) -> str:
    return format(value, "f") if isinstance(value, Decimal) else str(value)


_KEY = re.compile(
    r"\b(?:key|field)\b\s{0,9}(?:named|called|is|[:=])?\s{0,9}(?:\"([^\"]+)\"|'([^']+)'|`([^`]+)`|(\w+))",
    re.IGNORECASE,
)


def the_requested_key(request: str) -> str:
    """The key when the request asks for exactly one by name ("with key total"), else ""."""
    found = _KEY.findall(request)
    if len(found) != 1 or len(re.findall(r"\b(?:keys?|fields?)\b", request, re.IGNORECASE)) != 1:
        return ""
    return str(next(name for name in found[0] if name))


def _in_field(value: Any, expected: Any, request: str) -> bool:
    """Whether the whole value of a JSON field is ``expected``. Raises :class:`Unclear` when
    the value only mentions it ("not 29", "12 or 29")."""
    if isinstance(expected, bool):
        word = value.strip().lower() if isinstance(value, str) else value
        if isinstance(word, str):
            word = {"yes": True, "true": True, "no": False, "false": False}.get(word)
        if not isinstance(word, bool):
            raise Unclear("a yes/no result, but the field is not yes or no")
        return word == expected
    if not isinstance(value, str | Decimal):  # true is not 1, and null is no answer
        return False
    text = _plain(value)
    if isinstance(expected, str):
        if text == expected:
            return True
        if expected.strip().lower() in text.lower():
            raise Unclear("the field holds more than the result, or writes it another way")
        return False
    if isinstance(value, str):
        text = normalise_numbers(value).strip()
        if text[:1] in "$\u20ac\u00a3\u20b9" and text[:1] in request:
            text = text[1:].strip()
        alone = text.lower() in _WORDS or (_NUMBER.fullmatch(text) and not re.match(r"-?0\d", text))
        if not alone:
            if answer_contains(text, expected):
                raise Unclear("the field holds more than the result")
            return False
    return answer_contains(text, expected)


def states_result(answer: str, expected: Any, request: str, field: str = "") -> bool:
    """Whether ``answer`` gives ``expected``. In a JSON answer it must be the whole value of
    its own field: the key the request or the judge (``field``) names. "29" under another key
    is not the total. Raises :class:`Unclear` when that cannot be told."""
    if isinstance(expected, float) and not math.isfinite(expected):
        raise Unclear("the calculation has no finite result")
    data, around = _split_json(answer)
    if data is _NO_JSON:
        if not isinstance(expected, bool):
            return answer_contains(answer, expected)
        said = yes_no(answer)
        if said is None:
            raise Unclear("a yes/no result, but the answer does not start with yes or no")
        return said == expected
    leaves = list(_leaves(data))
    asked = the_requested_key(request)
    if asked and field and asked != field:
        raise Unclear("the request and the judge name different fields for the result")
    key = asked or field
    named = [i for i, (name, _) in enumerate(leaves) if name == key]  # "" is a bare list's value
    if len(named) != 1:
        raise Unclear("it is not clear which field of the answer holds the result")
    at = named[0]
    if not _in_field(leaves[at][1], expected, request):
        return False
    # one calculation says nothing about other values the model worked out
    known = _values(request)
    if isinstance(expected, int | float):
        known.add(Decimal(expected))
    if not _values(around) <= known:
        raise Unclear("the text around the JSON has other numbers")
    for i, (name, other) in enumerate(leaves):
        if i == at:
            continue
        text = _plain(other)
        worked_out = (
            isinstance(other, bool)
            or not _values(text) <= known
            or (isinstance(other, Decimal) and _has_work(name))
            or (isinstance(expected, str) and text.lower() not in request.lower())
        )
        if worked_out:
            raise Unclear("the answer has other values that were not checked")
    return True


# --- requests that need a calculation whatever the judge says

_N = (
    r"(?:(?<![\d,.])\d[\d,.]{0,40}|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"(?:thir|four|fif|six|seven|eigh|nine)teen|(?:twen|thir|for|fif|six|seven|eigh|nine)ty"
    r"(?:-\w+)?|(?:a )?hundred|(?:a )?thousand)\b)"
)
_DO = r"\b(?:calculate|compute|evaluate|solve|work out|what(?: is|'s)|return|give(?: me)?|find)\s+"
_ARITHMETIC = re.compile(
    rf"\d\)?\s*(?:[*\u00d7\u00f7^]|\*\*)\s*\(?-?\d|\d\)?\s*\+\s*\(?\d|\d\)?\s+[-\u2212/]\s+\(?\d"
    rf"|{_DO}\(?\d[\d,.]{{0,40}}\s*[-\u2212/x]\s*\d"  # "12-3" alone may be a range
    rf"|{_N}\s+(?:plus|minus|times|multiplied by|divided by|over|modulo|mod)\s+{_N}"
    rf"|\badd\s+(?:up\b|together\b|{_N}\s+(?:\w+\s+)?(?:and|to|,)\s+{_N}|(?:the|these)\s+(?:\w+\s+)?numbers)"
    rf"|\bdivide\b.{{0,40}}\bby\b|(?:%|\bpercent)\s+(?:of|off)\b"
    rf"|\bdifference between\s+{_N}"
    rf"|\b(?:double|triple|twice|half of)\s+{_N}|{_N}\s+(?:squared|cubed)\b"
    rf"|\b(?:square|cube) (?:root )?of\b|\bto the power\b|\braised to\b"
    rf"|\b(?:revers(?:e|ed)|backwards)\b"
    rf"|\bhow many (?:\w+ )?(?:letters|characters|digits|times|words)\b",
    re.IGNORECASE | re.DOTALL,
)
_ON_NUMBERS = re.compile(  # these need a number somewhere in the request too
    r"\b(?:calculat(?:e|ing)|comput(?:e|ing)|multiply|subtract|"
    r"(?:sum|average|mean|median|product|total)\s+of)\b",
    re.IGNORECASE,
)
_AMOUNT = re.compile(r"\bhow (?:many|much|long|old|far)\b", re.IGNORECASE)


def needs_calculation(request: str) -> bool:
    """Whether the request clearly asks for arithmetic or exact letter work, or is a "how many"
    question with two or more numbers in it (days between two dates)."""
    if _ARITHMETIC.search(request):
        return True
    if _ON_NUMBERS.search(request) and re.search(_N, request, re.IGNORECASE):
        return True
    return bool(_AMOUNT.search(request)) and len(_numbers(request)) >= 2


# --- what the judge wrote


def written_data(expression: str) -> Any:
    """The data an expression only writes down ("29", "{'age': 29}", "str([1, 2])"), with
    exact numbers, or None when it works something out or is not Python."""

    def read(node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            exact = isinstance(node.value, int | float) and not isinstance(node.value, bool)
            return Decimal(repr(node.value)) if exact else node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
            value = read(node.operand)
            if isinstance(value, Decimal):
                return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.List | ast.Tuple):
            return [read(item) for item in node.elts]
        if isinstance(node, ast.Dict) and all(isinstance(k, ast.Constant) for k in node.keys):
            keys = [str(k.value) for k in node.keys if isinstance(k, ast.Constant)]
            return dict(zip(keys, map(read, node.values), strict=True))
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
    except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError, InvalidOperation):
        return None


def gives_its_result(expression: str, expected: Any, request: str) -> bool:
    """Whether the result already stands in the expression ("28 + 0", "max(28)") and not in
    the request: then the judge did the sum itself, and that is never trusted."""
    if isinstance(expected, bool):
        return False
    known = _values(request)
    for node in ast.walk(ast.parse(expression.strip(), mode="eval")):
        if not isinstance(node, ast.Constant) or isinstance(node.value, bool):
            continue
        said = str(node.value).strip().lower()
        if isinstance(expected, str):
            if said == expected.strip().lower() and said not in request.lower():
                return True
        elif any(_close(value, expected) for value in _values(said) - known):
            return True
    return False


# The only words a request may hold, besides the values and the names of the keys, to count as
# plain copying. Any other word ("squared", "in months") means: not sure, so not accepted.
_COPY_WORDS = frozenset(
    re.findall(
        r"\w+",
        "a an and array as called code data details entry extract fences field fields following "
        "for format from give in into is it json key keys list me my named no object of one only "
        "output please print put record reply respond return show the these this to turn valid "
        "with write "
        "age city contact country customer date email employee id item name person phone price "
        "product profile student title user",
    )
)
_ADDED = "no code fences and no text before or after it"  # by the "bare JSON" change of fix()
# a key or text with one of these asks for, or hides, work that copying does not do
_WORK = re.compile(
    r"(?:^|[^a-z])(?:sum|total|count|avg|average|mean|median|max|min|diff|product|ratio|rate|percent|"
    r"square|cube|root|power|double|triple|twice|half|next|prev|new|old|add|subtract|plus|minus|"
    r"times|multipl|divi|convert|round|sort|rank|order|revers|opposite|negat|invers|length|"
    r"number|digit|letter|word|year|month|week|day|hour|minute|second|km|mile|met(?:er|re)|cent|"
    r"gram|kg|pound|euro|dollar|rupee|celsius|fahrenheit|result|answer|remain|left|change)"
)
_DATE_OR_PHONE = re.compile(
    r"\d{4}-\d{2}-\d{2}|\d{1,2}[/.]\d{1,2}[/.]\d{4}|\+\d[\d\s-]{6,}|\d+(?:\.\d+)?"
)


def _has_work(text: str) -> bool:
    return bool(_WORK.search(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text).lower()))


def only_copied(request: str, written: Any, answer: str) -> bool:
    """Whether the request only asks to put given values into JSON, and the answer does it.

    True needs positive evidence for all of it: every value the judge wrote stands in the
    request, every number of the request is used once, what is left of the request is known
    copying words, and the answer is the same data under the same keys."""
    data, around = _split_json(answer)
    if not isinstance(written, dict | list) or not _same(data, written) or _values(around):
        return False
    leaves = list(_leaves(written))
    keys = {key for key, _ in leaves if key}
    if not leaves or any(_has_work(key) for key in keys):
        return False
    rest = normalise_numbers(request).replace(_ADDED, " ")
    for _, value in sorted(leaves, key=lambda leaf: -len(_plain(leaf[1]))):
        if isinstance(value, Decimal):
            spans = [
                m.span()
                for m in _NUMBER.finditer(rest)
                if Decimal(m[0].replace(",", "")) == value and not re.match(r"-?0\d", m[0])
            ]
        elif isinstance(value, str) and value.strip():
            text = value.strip()
            sums = re.search(r"\d", text) and not re.search(r"[^\W\d_]", text)
            if _has_work(text) or (sums and not _DATE_OR_PHONE.fullmatch(text)):
                return False
            found = re.finditer(rf"(?<![\w.]){re.escape(text)}(?!\w)", rest)
            spans = [m.span() for m in found]
        else:
            return False
        if not spans:
            return False
        start, end = spans[-1]
        rest = f"{rest[:start]} {rest[end:]}"
    for key in keys:  # a key's name: in quotes, or after the word "key"
        rest = re.sub(rf"([\"'`]){re.escape(key)}\1", " ", rest)
    before, word, after = re.split(r"(\b(?:keys?|fields?)\b|\Z)", rest, maxsplit=1)
    for key in keys:
        after = re.sub(rf"(?<!\w){re.escape(key)}(?!\w)", " ", after)
    rest = before + word + after
    words = re.findall(r"\w+", rest.lower())
    return set(words) <= _COPY_WORDS and not re.search(r"[^\w\s.,:;\"'`(){}\[\]]", rest)
