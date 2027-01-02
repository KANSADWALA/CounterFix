"""Are counterfix's default OpenRouter models still there, free and usable?

Reads OpenRouter's public model list (no key, no model call). Run daily by
.github/workflows/openrouter-models.yml, or by hand: python bench/check_openrouter_models.py

Exit 0: all good, or the list could not be read (an outage says nothing about a model, so
it is only a warning). Exit 1: a default is gone, costs money, lacks something counterfix
needs, or has an end date. It changes nothing: a maintainer picks the new default.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from collections.abc import Callable
from typing import Any

from counterfix.core.presets import JUDGE_MODELS, PRESETS

URL = "https://openrouter.ai/api/v1/models"
NEEDS = ("max_tokens", "temperature", "response_format")  # what a judge call sends
MIN_CONTEXT = 32_000  # a prompt, its passages and the judge's 4096-token answer


class CatalogueUnavailable(RuntimeError):
    """The list could not be read, or does not look like the list."""


def fetch(
    opener: Callable[..., Any] = urllib.request.urlopen, tries: int = 4, wait: float = 10.0
) -> dict[str, dict[str, Any]]:
    """Model id -> its entry. Retries, since most failures here pass by themselves."""
    problem = ""
    for attempt in range(tries):
        if attempt:
            time.sleep(wait * 2 ** (attempt - 1))
        try:
            with opener(URL, timeout=30) as response:
                models = {m["id"]: m for m in json.loads(response.read())["data"]}
            if len(models) >= 20:  # a near-empty list is a fault, not 300 removed models
                return models
            problem = f"only {len(models)} models listed"
        except Exception as exc:
            problem = f"{type(exc).__name__}: {exc}"
    raise CatalogueUnavailable(f"no usable model list after {tries} tries ({problem})")


def _free(price: Any) -> bool:
    try:
        return float(price) == 0
    except (TypeError, ValueError):
        return False  # no price given: not known to be free


def problems(model: str, models: dict[str, dict[str, Any]]) -> list[str]:
    """What is wrong with one default, in plain words; empty when nothing is."""
    entry = models.get(model)
    if entry is None:
        return ["is no longer listed"]
    out = []
    pricing = entry.get("pricing") or {}
    prices = (pricing.get("prompt"), pricing.get("completion"), pricing.get("request", "0"))
    if not all(_free(p) for p in prices):
        out.append(
            f"is not free (prompt {pricing.get('prompt')}, answer {pricing.get('completion')})"
        )
    if lacking := [p for p in NEEDS if p not in (entry.get("supported_parameters") or [])]:
        out.append(f"does not support {', '.join(lacking)}")
    if "text" not in ((entry.get("architecture") or {}).get("output_modalities") or []):
        out.append("does not answer in text")
    if (entry.get("context_length") or 0) < MIN_CONTEXT:
        out.append(f"has a context of only {entry.get('context_length')} tokens")
    if entry.get("expiration_date"):
        out.append(f"will be removed on {entry['expiration_date']}")
    return out


def main(opener: Callable[..., Any] = urllib.request.urlopen, wait: float = 10.0) -> int:
    defaults = sorted({PRESETS["openrouter"][2], JUDGE_MODELS["openrouter"]})
    try:
        models = fetch(opener, wait=wait)
    except CatalogueUnavailable as exc:
        print(f"::warning::OpenRouter not checked today: {exc}")
        return 0
    bad = 0
    for model in defaults:
        found = problems(model, models)
        bad += bool(found)
        for what in found:
            print(f"::error::counterfix's default OpenRouter model {model} {what}")
        if not found:
            print(f"ok: {model}")
    if bad:
        free = sorted(m for m in models if m.endswith(":free") and not problems(m, models))
        print("free models that would do: " + (", ".join(free) or "none"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
