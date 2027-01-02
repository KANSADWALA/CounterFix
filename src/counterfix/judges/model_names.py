"""Reading model names: the one place that decides whether two names can be one model.

Used for the answers of a fix search (:mod:`counterfix.judges.same_model`) and for how a
judge relates to the model being fixed (:mod:`counterfix.judges.auto`).
"""

from __future__ import annotations

import re
from typing import NamedTuple

# OpenRouter names that stand for "some model": an answer that gives one of these as its
# model does not say who answered. (Other openrouter/... names are real models.)
_ROUTER = re.compile(
    r"(?:^|[/:])openrouter[/:](?:auto|free|fusion|pareto|bodybuilder)(?![a-z]|[^/]*/)"
)
_ENDPOINT = re.compile(r"@https?://.*$")  # "MODEL@http://host/v1"; "model@20241022" is a version
# who serves the model, not which model it is ("openai/" can be either, so it is kept)
_SERVED_BY = re.compile(
    r"^(?:(?:groq|gemini|ollama|openai|openrouter|anthropic|google|litellm_proxy):(?=[^:]*[a-z])"
    r"|(?:groq|gemini|ollama|ollama_chat|litellm_proxy|models)/|openrouter/(?=[^/]+/)|~)"
)
# the same model, served another way
_VARIANT = re.compile(r"(?::(?:free|nitro|floor|exacto|online|latest)|[-@]latest|@default)$")
_VERSION = re.compile(r"[-@](\d{4}-\d{2}-\d{2}|\d{8}|\d{4}|\d{3})$")


class ModelName(NamedTuple):
    """A model name taken apart: what has to agree for two names to be one model."""

    namespace: tuple[str, ...]
    """What comes before the name: ``("openai",)``; empty when the name gives none."""
    base: str
    version: str
    """The digits of a version or date suffix, or ''."""


def read_name(name: str) -> ModelName:
    """``name`` without what only says how it is served: the endpoint, the provider, a
    ``:free`` or ``-latest`` tag."""
    name = _ENDPOINT.sub("", name.strip().lower())
    for pattern in (_SERVED_BY, _VARIANT):
        while (shorter := pattern.sub("", name)) != name:
            name = shorter
    found = _VERSION.search(name)
    version = found[1].replace("-", "") if found else ""
    *namespace, base = (name[: found.start()] if found else name).split("/")
    return ModelName(tuple(namespace), base, version)


def names_a_router(name: str) -> bool:
    """True for a name that stands for "some model", such as ``openrouter/free``, with any
    prefix, tag or endpoint (``openrouter:openrouter/free:online@https://...``)."""
    return bool(_ROUTER.search(_ENDPOINT.sub("", name.strip().lower())))


def same_model(a: str, b: str, *, exact: bool = False) -> bool:
    """Whether two names can be one model. What only one of them gives does not matter: a
    namespace ("gpt-oss-20b", "openai/gpt-oss-20b") or a version ("gpt-4o-mini",
    "gpt-4o-mini-2024-07-18"). Two different namespaces or versions are two models. With
    ``exact``, a part only one name gives is a difference too: one provider names one model
    the same way in every answer of a search."""
    one, two = read_name(a), read_name(b)
    if one.base != two.base:
        return False
    if exact:
        return one == two
    n = min(len(one.namespace), len(two.namespace))
    same_space = n == 0 or one.namespace[-n:] == two.namespace[-n:]
    return same_space and (not one.version or not two.version or one.version == two.version)


_NUMBER = re.compile(r"v?\d+(?:\.\d+)*|preview|exp")


def may_be_same_model(a: str, b: str) -> bool:
    """Whether a judge and the model being fixed might be one model. Here a wrong "no" is the
    costly answer (a model judging itself unnoticed), so what :func:`same_model` holds apart
    is not enough to tell them apart: versions, owners, a tag only one name gives
    ("qwen2.5", "qwen2.5:7b"), or a ``-latest`` name that can stand for the other one
    ("gemini-flash-latest", "gemini-3.5-flash")."""
    one, two = read_name(a).base, read_name(b).base
    if one == two:
        return True
    if (":" in one) != (":" in two):
        return one.split(":")[0] == two.split(":")[0]
    for moving, name, other in ((a, one, two), (b, two, one)):
        if "latest" in re.split("[-:@]", _ENDPOINT.sub("", moving.strip().lower())):
            parts, others = set(name.split("-")), set(other.split("-"))
            if parts <= others and all(_NUMBER.fullmatch(x) for x in others - parts):
                return True
    return False


__all__ = ["ModelName", "may_be_same_model", "names_a_router", "read_name", "same_model"]
