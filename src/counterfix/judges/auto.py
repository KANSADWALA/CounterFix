"""Choosing a judge: bring your own key.

counterfix never ships API keys. Live checks need none (they wrap your client and make no
calls of their own). Judge checks need a model to act as judge, and counterfix picks one
in this order:

1. the ``judge=`` you pass to :func:`counterfix.diagnose` (a judge, a spec or a list);
2. :func:`configure` (``counterfix.configure(judge="groq:qwen/qwen3.8-27b")``);
3. the ``COUNTERFIX_JUDGE`` environment variable (comma-separated specs make a panel);
4. a key found in the environment: GROQ_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY,
   OPENROUTER_API_KEY, or a model in a local Ollama; a different model family from the one
   being checked is preferred;
5. the model being checked judges itself, with a :class:`SelfJudgeWarning`, because
   judges are lenient with their own mistakes.

If nothing is available, :class:`NoJudgeError` explains how to configure a judge.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
import warnings
from collections.abc import Sequence
from typing import Any, Literal, NamedTuple, cast

from counterfix.judges.base import Judge
from counterfix.judges.model_names import may_be_same_model

ENV_VAR = "COUNTERFIX_JUDGE"
KEY_ORDER = ("groq", "gemini", "openai", "openrouter")
FAMILIES = (
    "qwen",
    "gemma",
    "gemini",
    "gpt",
    "llama",
    "mistral",
    "mixtral",
    "claude",
    "deepseek",
    "phi",
    "allam",
    "kimi",
    "granite",
    "command",
)

NO_JUDGE_HELP = """Judge checks need a model to act as the judge, and none was found.
Any one of these works:
  * a Groq key:        set GROQ_API_KEY      (https://console.groq.com/keys)
  * a Gemini key:      set GEMINI_API_KEY    (https://aistudio.google.com/apikey)
  * a local model:     install Ollama (https://ollama.com), then: ollama pull qwen2.5:7b
  * any other model:   counterfix.configure(judge="provider:model")
                       or set COUNTERFIX_JUDGE=provider:model
Run `counterfix setup` to see what counterfix can find on this machine."""

JudgeChoice = Judge | str | Sequence[str]
_configured: JudgeChoice | None = None


class NoJudgeError(RuntimeError):
    """No judge was given, configured or found."""


class SelfJudgeWarning(UserWarning):
    """The model being checked is also its own judge (less reliable)."""


class _Unset:
    """The default of ``configure(judge=...)``: leave the configured judge as it is."""

    def __repr__(self) -> str:
        return "<unchanged>"


_UNSET: Any = _Unset()


def configure(
    *,
    judge: JudgeChoice | None = _UNSET,
    model_families: dict[str, str] | None = None,
) -> None:
    """Set the judge counterfix uses for judge checks, once per process.

    ``judge`` is a spec such as ``"groq:qwen/qwen3.8-27b"`` or ``"ollama:qwen2.5:7b"``, a
    list of specs (a voting panel; three model families recommended), or any object with
    ``name`` and ``ask(task)``. ``None`` goes back to automatic detection; leaving it out
    keeps the judge already configured.

    ``model_families`` declares the family of models counterfix does not recognise, e.g.
    ``{"acme-support-v3": "llama"}`` for a fine-tuned Llama. A declaration can only make
    the judge rules stricter: it lets counterfix see that a judge shares a family with the
    model being fixed. It never makes a judge count as "different_family" (see
    :func:`judge_relation`). ``{}`` clears the declarations; ``None`` leaves them as they are.
    """
    global _configured
    if judge is not _UNSET:
        if (
            judge is not None
            and not isinstance(judge, str | list | tuple)
            and not hasattr(judge, "ask")
        ):
            raise TypeError("judge must be a 'provider:model' spec, a list of specs, or a Judge")
        _configured = judge
    if model_families is not None:
        if not isinstance(model_families, dict) or not all(
            isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip()
            for k, v in model_families.items()
        ):
            raise TypeError("model_families must map model names to family names (strings)")
        _declared.clear()
        _declared.update({normalise_model(k): v.strip().lower() for k, v in model_families.items()})


def family(model: str) -> str:
    """'openai/gpt-oss-120b' -> 'gpt'; unknown models are their own family."""
    lowered = model.lower()
    for name in FAMILIES:
        if re.search(rf"(?<![a-z]){name}", lowered):
            return name
    return lowered


# Judge identity (0.5.3). counterfix cannot prove that a judge is independent of the model
# it judges: it can only fail to find a shared identity. Families are grouped by maker, so
# models from one lab (Gemini and Gemma, Mistral and Mixtral) are never "different_family".
MAKERS: dict[str, str] = {
    "qwen": "alibaba",
    "gemma": "google",
    "gemini": "google",
    "gpt": "openai",
    "llama": "meta",
    "mistral": "mistral",
    "mixtral": "mistral",
    "claude": "anthropic",
    "deepseek": "deepseek",
    "phi": "microsoft",
    "allam": "sdaia",
    "kimi": "moonshot",
    "granite": "ibm",
    "command": "cohere",
}
_PROVIDER_PREFIXES = ("groq", "gemini", "ollama", "openai", "openrouter", "anthropic")
_DATE_SUFFIX = re.compile(r"-(?:\d{4}-\d{2}-\d{2}|\d{8}|\d{4})$")
_declared: dict[str, str] = {}  # normalised model name -> declared family (configure())

JudgeRelation = str
"""One of "self", "same_family", "unknown", "different_family" or "none" (no judge)."""
RELATION_RANK = {"self": 0, "same_family": 1, "unknown": 2, "different_family": 3}


def normalise_model(model: str) -> str:
    """A model name reduced to what identifies the model: lower case, without a known
    provider prefix ("groq:"), an endpoint ("@http://..."), a ":latest" / ":free" tag or a
    date suffix ("-2024-07-18"). Ollama tags such as "qwen2.5:3b" are kept."""
    name = model.strip().lower().split("@", 1)[0]
    head, sep, rest = name.partition(":")
    if sep and head in _PROVIDER_PREFIXES:
        name = rest
    for tag in (":latest", ":free"):
        if name.endswith(tag):
            name = name[: -len(tag)]
    return _DATE_SUFFIX.sub("", name)


def _same_model(a: str, b: str) -> bool:
    if a == b:
        return True
    return a.rsplit("/", 1)[-1] == b.rsplit("/", 1)[-1]  # "meta-llama/x" is "x"


class ModelIdentity(NamedTuple):
    """What a model name says about its maker (see :func:`model_identity`)."""

    makers: frozenset[str]
    """Makers from family names in the name, plus a declared family."""
    trusted: bool
    """Whether it can support a "different_family" relation."""
    conflicting: bool
    """A declared family that the name contradicts (name says one maker, declaration
    another): neither can be relied on."""


def model_identity(model: str) -> ModelIdentity:
    """The makers a model name points to and how far they can be relied on.

    Makers come from known family names anywhere in the name (as whole words) and from a
    family declared with ``configure(model_families=...)``. ``trusted`` only when the name
    itself starts with a known family (its last path segment, e.g. "llama-3.3-70b") and
    nothing was declared: a declaration never establishes "different_family", and a family
    name in the middle of a custom name ("acme-command-tuned") may be branding.
    ``conflicting`` when a declaration names a maker the name does not: then the model's
    identity is unknown (see :func:`model_relation`)."""
    name = normalise_model(model)
    last = name.rsplit("/", 1)[-1]
    from_name = {MAKERS[f] for f in FAMILIES if re.search(rf"(?<![a-z]){f}(?![a-z])", name)}
    declared = _declared.get(name) or _declared.get(last)
    declared_maker = MAKERS.get(declared, declared) if declared else None
    conflicting = bool(declared_maker and from_name and declared_maker not in from_name)
    makers = from_name | ({declared_maker} if declared_maker else set())
    anchored = any(re.match(rf"{f}(?![a-z])", last) for f in FAMILIES)
    return ModelIdentity(
        frozenset(makers), bool(from_name) and anchored and not declared, conflicting
    )


def model_makers(model: str) -> tuple[set[str], bool]:
    """The makers of :func:`model_identity` and whether they are trusted."""
    identity = model_identity(model)
    return set(identity.makers), identity.trusted


PanelShape = Literal["single", "panel", "unsupported"]


def judge_structure(judge: Any) -> tuple[PanelShape, list[Any]]:
    """What a judge is, through counting and caching wrappers (``.judge``):

    * ``("single", [judge])``: one judge;
    * ``("panel", members)``: a panel whose ``judges`` is a non-empty list or tuple of
      single judges (what :class:`~counterfix.judges.llm.JudgePanel` exposes);
    * ``("unsupported", [])``: any other ``judges`` (a set, a dict, a generator, an empty
      collection) or a panel inside a panel. Its members cannot be listed, or their own
      votes are not visible, so it never counts as a judge of a different family and
      never passes a safety check."""
    seen: set[int] = set()
    current = judge
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        members = getattr(current, "judges", None)
        if members is not None:
            if not isinstance(members, list | tuple) or not members:
                return "unsupported", []
            if any(judge_structure(m)[0] != "single" for m in members):
                return "unsupported", []  # nested panels: their members' votes are hidden
            return "panel", list(members)
        inner = getattr(current, "judge", None)
        if inner is None or isinstance(inner, str) or inner is current:
            break
        current = inner
    return "single", [current]


def judge_models(judge: Any) -> list[str]:
    """The model names behind a judge: one per member of a panel, through counting and
    caching wrappers. A member with no usable name, or a panel structure counterfix
    cannot read (see :func:`judge_structure`), gives an empty string (unknown)."""
    shape, members = judge_structure(judge)
    if shape == "unsupported":
        return [""]
    return [str(getattr(m, "name", "") or "") for m in members]


def panel_evidence_problem(
    judge: Any, verdict: Any, labels: tuple[str, ...] | None = None
) -> str | None:
    """Why a verdict lacks evidence from every panel member, or None when nothing is
    missing. For a panel: one vote per member, each naming its member (``Verdict.judge``
    of the member's own verdict), none failed and, with ``labels``, each one of them. A
    vote names its member only by name, so members must have distinct, non-empty names:
    with two members of one name, a vote repeated from one of them cannot be told from a
    vote by the other, so such a panel never counts as complete. A judge that is not a
    panel but returns votes hides its members: that is a problem too. Used where no
    partial panel may decide (safety checks, the re-runs of ``fix()``)."""
    shape, members = judge_structure(judge)
    votes = list(getattr(verdict, "votes", None) or [])
    if shape == "unsupported":
        return "a panel whose members counterfix cannot read"
    if shape == "single":
        return "a judge returned panel votes without exposing its members" if votes else None
    names = [str(getattr(m, "name", "") or "") for m in members]
    if not all(names) or len(set(names)) != len(names):
        return "panel members without distinct names (votes cannot be told apart)"
    if len(votes) != len(members):
        return f"votes from {len(votes)} of {len(members)} panel members"
    if sorted(v.judge for v in votes) != sorted(names):
        return "panel votes that do not match its members"
    if any(v.label == "error" for v in votes):
        return "a panel member failed"
    if labels is not None and any(v.label not in labels for v in votes):
        return "a panel member gave no valid label"
    return None


def model_relation(judge_model: str, target_model: str | None) -> JudgeRelation:
    """How one judge model relates to the model being fixed (see :func:`judge_relation`)."""
    if not judge_model or not target_model:
        return "unknown"
    j, t = normalise_model(judge_model), normalise_model(target_model)
    if _same_model(j, t) or may_be_same_model(judge_model, target_model):
        return "self"
    ji, ti = model_identity(judge_model), model_identity(target_model)
    if ji.conflicting or ti.conflicting:
        return "unknown"  # the name and the declaration disagree: neither is evidence
    if ji.makers & ti.makers:
        return "same_family"
    if not (ji.trusted and ti.trusted):
        return "unknown"  # unknown, declared, or a family name only inside a custom name
    return "different_family"


def _answered_as(judge: Any) -> list[str]:
    """The models a counted judge's answers really came from (empty until it answered)."""
    _, members = judge_structure(judge)
    found = [getattr(getattr(m, "caller", None), "answered_by", None) for m in members]
    return [name for names in found if isinstance(names, list) for name in names]


def judge_relation(judge: Any, source: str, target_model: str | None) -> JudgeRelation:
    """How a judge relates to the model being fixed, decided per panel member and reported
    as the weakest: "self" (the same model), "same_family" (the same maker, by consistent
    evidence), "unknown" (a name counterfix does not recognise, a declared family, a
    declaration the name contradicts, or a panel structure it cannot read),
    "different_family" (both makers known from the names and different), or "none".

    "different_family" means no shared identity was found, not that independence was
    proven; it is the only relation that may decide a safety check."""
    if judge is None:
        return "none"
    if source.startswith("the checked model itself"):
        return "self"
    models = judge_models(judge)
    if not models:
        return "unknown"
    # the name it was chosen by and, once it answered, the model that did: the weaker counts
    relations = [model_relation(m, target_model) for m in [*models, *_answered_as(judge)]]
    return min(relations, key=lambda r: RELATION_RANK[r])


def ollama_models(timeout: float = 0.5) -> list[str]:
    """Chat models in a running local Ollama, or [] if Ollama is not running."""
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    if not host.startswith("http"):
        host = f"http://{host}"
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except Exception:
        return []
    return [
        str(m.get("name"))
        for m in data.get("models", [])
        if isinstance(m, dict) and m.get("name") and not _is_embedding(m)
    ]


# Embedding models answer no chat requests ("does not support chat").
_EMBED_NAMES = ("embed", "minilm", "bge-", "bge:", "e5-", "gte-", "nomic-bert", "mxbai")
_EMBED_FAMILIES = {"bert", "nomic-bert", "xlm-roberta", "roberta", "jina-bert-v2"}


def _is_embedding(model: dict[str, Any]) -> bool:
    name = str(model.get("name", "")).lower()
    raw = model.get("details")
    details: dict[str, Any] = raw if isinstance(raw, dict) else {}
    families = {str(f).lower() for f in (details.get("families") or [details.get("family")]) if f}
    return any(k in name for k in _EMBED_NAMES) or bool(families & _EMBED_FAMILIES)


def detect_judges(avoid_model: str | None = None) -> list[tuple[str, str]]:
    """Judges available on this machine as (spec, where it came from), best first.
    Models from the same family as ``avoid_model`` go last."""
    from counterfix.core.presets import JUDGE_MODELS, PRESETS

    found: list[tuple[str, str]] = []
    for provider in KEY_ORDER:
        key_var = PRESETS[provider][1]
        if key_var and os.environ.get(key_var):
            found.append((f"{provider}:{JUDGE_MODELS[provider]}", f"{key_var} is set"))
    local = ollama_models()
    if avoid_model:  # any pulled model of another maker, not only the first one listed
        local.sort(key=lambda m: -RELATION_RANK[model_relation(f"ollama:{m}", avoid_model)])
    for model in local[:1]:
        found.append((f"ollama:{model}", "Ollama is running locally"))
    if avoid_model:  # a judge of another maker first, the model itself last
        found.sort(key=lambda item: -RELATION_RANK[model_relation(item[0], avoid_model)])
    return found


def build_judge(choice: JudgeChoice) -> Judge:
    """A judge from a spec ('groq:qwen/qwen3.8-27b', 'jev'), a list of specs, or a judge."""
    if not isinstance(choice, str | list | tuple):
        return cast(Judge, choice)
    if isinstance(choice, list | tuple):
        from counterfix.judges.llm import JudgePanel

        judges = [build_judge(spec) for spec in choice]
        return judges[0] if len(judges) == 1 else JudgePanel(judges)
    specs = [s.strip() for s in choice.split(",") if s.strip()]
    if len(specs) > 1:
        return build_judge(specs)
    spec = specs[0] if specs else choice
    if spec in ("jev", "typesafe:jev"):
        from counterfix.judges.jev import JevJudge

        return JevJudge()
    from counterfix.core.caller import RateLimitedCaller
    from counterfix.core.presets import judge_params, make_caller, rpm_for, supports_json_mode
    from counterfix.judges.llm import LLMJudge

    return LLMJudge(
        RateLimitedCaller(make_caller(spec), rpm_for(spec)),
        params=judge_params(spec),
        json_mode=supports_json_mode(spec),
    )


def _warn_self_judge(what: str) -> None:
    warnings.warn(
        f"counterfix: {what}. Judges are lenient with their own mistakes; set GROQ_API_KEY, "
        f"GEMINI_API_KEY or {ENV_VAR} for a judge of another model family.",
        SelfJudgeWarning,
        stacklevel=4,
    )


def resolve_judge(
    judge: JudgeChoice | None = None,
    *,
    target_model: str | None = None,
    fallback_client: Any = None,
    fallback_provider: str | None = None,
    fallback_model: str | None = None,
) -> tuple[Judge, str]:
    """Pick the judge (see the module docstring for the order). Returns (judge, source).
    ``fallback_model`` is the name to call the checked model by, when the provider answers
    under another one (an alias or a deployment name)."""
    if judge is not None:
        return build_judge(judge), "passed to diagnose()"
    if _configured is not None:
        return build_judge(_configured), "counterfix.configure()"
    if os.environ.get(ENV_VAR, "").strip():
        return build_judge(os.environ[ENV_VAR]), f"{ENV_VAR} is set"
    found = detect_judges(avoid_model=target_model)
    if found:
        spec, why = found[0]
        if model_relation(spec, target_model) == "self":
            _warn_self_judge(f"the only judge found ({why}) is {spec}, the model being checked")
        return build_judge(spec), why
    if fallback_client is not None and target_model:
        from counterfix.core.caller import caller_for_client
        from counterfix.judges.llm import LLMJudge

        _warn_self_judge(f"no separate judge found, so {target_model} is judging its own answer")
        caller, openai_shape = caller_for_client(
            fallback_client, fallback_model or target_model, provider=fallback_provider
        )
        judge = LLMJudge(caller, json_mode=openai_shape)
        return judge, "the checked model itself (no other judge found)"
    raise NoJudgeError(NO_JUDGE_HELP)
