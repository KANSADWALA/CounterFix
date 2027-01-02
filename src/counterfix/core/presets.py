"""Ready-made settings for OpenAI-compatible providers, and helpers to build callers and
judges from a short spec such as ``groq:openai/gpt-oss-20b``. Needs the ``openai`` extra."""

from __future__ import annotations

import importlib
import os
import re
from pathlib import Path
from typing import Any

from counterfix._internal.encoding import with_accept_encoding
from counterfix._internal.suggest import did_you_mean
from counterfix.core.caller import OpenAICompatibleCaller

# provider -> (base_url or None for the SDK default, API key variable or None, default model)
PRESETS: dict[str, tuple[str | None, str | None, str]] = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "GEMINI_API_KEY",
        "gemini-3.5-flash-lite",
    ),
    "ollama": ("http://localhost:11434/v1", None, "qwen2.5:3b"),
    "openai": (None, "OPENAI_API_KEY", "gpt-4o-mini"),
    "openrouter": (
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
        "google/gemma-4-31b-it:free",
    ),
}
DEFAULT_TIMEOUT = {"gemini": 120.0}

# provider -> the model used as a judge when the user has not chosen one. Picked from the
# Phase 3 judge evaluation (bench/results/judges.md); a different family from common targets.
JUDGE_MODELS: dict[str, str] = {
    "groq": "qwen/qwen3.8-27b",
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-4o-mini",
    "openrouter": "google/gemma-4-31b-it:free",
}
# requests per minute that keep free tiers happy (the provider's 429 replies are also obeyed)
FREE_TIER_RPM: dict[str, float] = {"groq": 28.0, "gemini": 12.0, "openrouter": 15.0}


def judge_params(spec: str) -> dict[str, Any]:
    """Extra request fields that make a model a better judge. gpt-oss reasons at length by
    default and can spend the whole token budget before writing its JSON verdict."""
    _, model = parse_spec(spec)
    if "gpt-oss" in model:
        return {"reasoning_effort": "low"}
    return {}


def supports_json_mode(spec: str) -> bool:
    """False for models whose endpoint rejects response_format (it then errors or 500s)."""
    provider, model = parse_spec(spec)
    return not (provider == "gemini" and model.startswith("gemma"))


def rpm_for(spec: str) -> float:
    """A safe requests-per-minute for a spec (0 = no pacing, e.g. local Ollama)."""
    provider, model = parse_spec(spec)
    if provider == "gemini" and model.startswith("gemma"):
        return 28.0  # Gemma has its own, higher free limit
    return FREE_TIER_RPM.get(provider, 0.0)


_ROUTING = re.compile(
    r"_BASE_URL$|_API_BASE$|^(?:HTTPS?|ALL|NO)_PROXY$|^(?:SSL_CERT_(?:FILE|DIR)|"
    r"REQUESTS_CA_BUNDLE|CURL_CA_BUNDLE)$",
    re.IGNORECASE,
)
"""Variables that decide where a request (and its key) goes: base URLs, proxies, and the
certificates that vouch for a host. The OpenAI and Anthropic SDKs read ``*_BASE_URL``, and
httpx reads the proxy and certificate variables."""


def load_env_file(path: str | Path) -> None:
    """Load KEY=VALUE lines from a .env file into os.environ. Values already set win;
    blank values and comments are ignored. Dependency-free on purpose.

    A .env file can give keys and settings but not decide where requests go: base URLs
    (``OPENAI_BASE_URL`` ...), proxies, certificate files and ``COUNTERFIX_TRUSTED_HOSTS``
    are skipped with a warning, so a .env in the folder you run from cannot send a key to
    another host. Set those in your own environment."""
    path = Path(path)
    if not path.is_file():
        return
    skipped = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        if key == TRUSTED_HOSTS_ENV or _ROUTING.search(key):
            if value and key not in os.environ:
                skipped.append(key)
            continue  # where requests go is yours to set: a .env file cannot change it
        if key and value and key not in os.environ:
            os.environ[key] = value
    if skipped:
        import warnings

        warnings.warn(
            f"counterfix: ignored {', '.join(sorted(set(skipped)))} in {path}: a .env file "
            "cannot change where requests go; set it in your environment instead",
            UserWarning,
            stacklevel=2,
        )


def make_client(provider: str, *, timeout: float | None = None, max_retries: int = 1) -> Any:
    """An ``openai.OpenAI`` client for a preset provider. Raises if the key is missing."""
    if provider not in PRESETS:
        raise ValueError(
            f"unknown provider {provider!r}{did_you_mean(provider, PRESETS)}; "
            f"choose from {', '.join(PRESETS)}"
        )
    try:
        from openai import DefaultHttpxClient, OpenAI
    except ImportError as exc:
        raise ImportError('this needs the OpenAI SDK: pip install "counterfix[openai]"') from exc
    base_url, key_var, _ = PRESETS[provider]
    api_key = os.environ.get(key_var, "") if key_var else "ollama"
    if key_var and not api_key:
        raise RuntimeError(f"set {key_var} in your environment or .env file")
    options: dict[str, Any] = {
        "api_key": api_key,
        "timeout": timeout or DEFAULT_TIMEOUT.get(provider, 60.0),
        "max_retries": max_retries,
        # httpx drops the key on a cross-origin redirect but re-sends the prompt (307/308)
        # and any custom headers; provider APIs do not redirect API calls, so do not follow
        "http_client": DefaultHttpxClient(follow_redirects=False),
        # gzip/deflate only: an old brotli cannot decode httpx2's brotli (_internal/encoding)
        "default_headers": with_accept_encoding(),
    }
    return OpenAI(base_url=base_url, **options) if base_url else OpenAI(**options)


def parse_spec(spec: str) -> tuple[str, str]:
    """'groq:openai/gpt-oss-20b' -> ('groq', 'openai/gpt-oss-20b'); 'groq' -> default model."""
    provider, _, model = spec.partition(":")
    if provider not in PRESETS:
        raise ValueError(
            f"unknown provider in {spec!r}{did_you_mean(spec.split(':')[0], PRESETS)}; choose "
            f"from {', '.join(PRESETS)}, anthropic:MODEL, or MODEL@http://host/v1"
        )
    return provider, model or PRESETS[provider][2]


def make_caller(spec: str, *, timeout: float | None = None) -> OpenAICompatibleCaller:
    """A ModelCaller from a 'provider:model' spec."""
    provider, model = parse_spec(spec)
    return OpenAICompatibleCaller(make_client(provider, timeout=timeout), model, provider=provider)


TRUSTED_HOSTS_ENV = "COUNTERFIX_TRUSTED_HOSTS"
"""Hosts you trust, comma-separated. ``host`` alone lets a results file re-run calls on that
host, with no key; ``host=KEY_VAR`` also lets that one key go there (repeat the entry for
another key). Keys go over https only, except to a loopback host you listed. Nothing is
trusted by default (localhost included), and the value is never read from a .env file."""

OFFICIAL_HOSTS: dict[str, str] = {
    "OPENAI_API_KEY": "api.openai.com",
    "GROQ_API_KEY": "api.groq.com",
    "GEMINI_API_KEY": "generativelanguage.googleapis.com",
    "OPENROUTER_API_KEY": "openrouter.ai",
}
"""Each provider key goes, with no configuration, only to its own provider's host (https,
default port)."""

SECRET_ENV_VARS = (*OFFICIAL_HOSTS, "ANTHROPIC_API_KEY")
"""Key variables whose values are masked in error text (see :func:`redact`)."""

_UNSAFE_URL = re.compile(r"[\\\s\x00-\x1f\x7f]")


def _url_parts(url: str) -> tuple[str, str, int | None] | None:
    """(scheme, host, port) of an http(s) URL, or None when the URL is anything but plain:
    non-ASCII, whitespace, control characters or backslashes, user info (``user@host``),
    a bad port, or a host that Python's parser and an SDK's (httpx2, httpx) read differently."""
    from urllib.parse import urlparse

    if not url.isascii() or _UNSAFE_URL.search(url):
        return None
    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or not parsed.hostname or "@" in parsed.netloc:
        return None
    host = parsed.hostname.lower()
    # every installed SDK URL parser must read the same host: httpx2 (openai 3.x, anthropic
    # 2.x) and httpx (older SDKs). Checking httpx alone skipped the check where only httpx2
    # is installed, and compared against a parser the SDK does not use where both are.
    for name in ("httpx2", "httpx"):
        try:
            parser = importlib.import_module(name)
        except ImportError:
            continue
        try:
            if parser.URL(url).host.lower() != host:
                return None
        except Exception:
            return None
    return parsed.scheme, host, port


def url_host(url: str) -> str:
    """The host name of a URL, lower-case ('' when there is none or the URL is not plain)."""
    parts = _url_parts(url)
    return parts[1] if parts else ""


def _trust() -> dict[str, set[str]]:
    """``COUNTERFIX_TRUSTED_HOSTS`` as host -> the key variables that may go there."""
    out: dict[str, set[str]] = {}
    for entry in os.environ.get(TRUSTED_HOSTS_ENV, "").split(","):
        host, _, key = entry.strip().partition("=")
        host = host.strip().lower()
        if host:
            keys = out.setdefault(host, set())
            if key.strip():
                keys.add(key.strip())
    return out


def trusted_host(url: str) -> bool:
    """True when you listed the URL's host in ``COUNTERFIX_TRUSTED_HOSTS`` (with or without
    a key). This allows re-runs there; which keys may go there is :func:`may_send_key`."""
    host = url_host(url)
    return bool(host) and host in _trust()


def local_host(url: str) -> bool:
    """True for a server on this machine: ``localhost`` or a loopback IP literal. A name
    that merely starts with "127." (``127.evil.example``) is not local."""
    import ipaddress

    host = url_host(url)
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def may_send_key(url: str, key_var: str | None) -> bool:
    """May the key in ``key_var`` go to ``url``? Only (1) to that key's own provider host
    over https on the default port, or (2) to a host you listed with that very key
    (``host=KEY_VAR``), over https, or over http only when the host is loopback. Never by
    default to localhost, to another provider, or to a host a file named."""
    parts = _url_parts(url)
    if not key_var or parts is None:
        return False
    scheme, host, port = parts
    if key_var in _trust().get(host, set()):
        return scheme == "https" or local_host(url)
    return OFFICIAL_HOSTS.get(key_var) == host and scheme == "https" and port in (None, 443)


def key_for(url: str, key_var: str | None) -> str | None:
    """The key to send to ``url``: the value of ``key_var`` if :func:`may_send_key`."""
    return os.environ.get(key_var) or None if key_var and may_send_key(url, key_var) else None


ECHO_MIN = 12
"""A run of at least this many characters of a key is masked as well: a server may echo
a key cut short or with a few characters changed."""


def redact(text: str) -> str:
    """``text`` with the values of the API key variables masked (for errors a server or an
    SDK may echo back): the whole value, and any run of :data:`ECHO_MIN` or more of its
    characters. A short prefix and suffix (``gsk_abcd...wxyz``, as providers print keys)
    is left as it is. Keys passed in code rather than through these variables are not
    known here and are not masked."""
    for name in SECRET_ENV_VARS:
        value = os.environ.get(name)
        if value and len(value) >= 8:
            text = text.replace(value, f"<{name}>")
            if len(value) > ECHO_MIN:
                text = _mask_runs(text, value, f"<{name}>")
    return text


def _mask_runs(text: str, value: str, tag: str) -> str:
    """Replace every stretch of ``text`` made of ECHO_MIN-character runs of ``value``."""
    hit = [False] * len(text)
    for i in range(len(value) - ECHO_MIN + 1):
        part = value[i : i + ECHO_MIN]
        at = text.find(part)
        while at != -1:
            hit[at : at + ECHO_MIN] = [True] * ECHO_MIN
            at = text.find(part, at + 1)
    if not any(hit):
        return text
    out: list[str] = []
    for i, ch in enumerate(text):
        if not hit[i]:
            out.append(ch)
        elif i == 0 or not hit[i - 1]:
            out.append(tag)
    return "".join(out)


def caller_for(
    spec: str, *, timeout: float | None = None, key_var: str | None = "OPENAI_API_KEY"
) -> Any:
    """A ModelCaller from any spec counterfix takes on the command line:

    - ``provider:model`` for a preset (groq, gemini, ollama, openai, openrouter);
    - ``anthropic:model`` for Claude through the Anthropic SDK (``ANTHROPIC_API_KEY``);
    - ``MODEL@http(s)://base-url`` for any OpenAI-compatible server (vLLM, LM Studio,
      LiteLLM proxy, Azure OpenAI's ``/openai/v1`` endpoint ...); the key comes from
      ``key_var`` (``OPENAI_API_KEY``), and it is sent only where :func:`may_send_key`
      allows: the key's own provider host, or a host in ``COUNTERFIX_TRUSTED_HOSTS``.
      Anywhere else (localhost included) the call goes out with no key.
    """
    load_env_file(Path.cwd() / ".env")
    if "@http" in spec:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                'this needs the OpenAI SDK: pip install "counterfix[openai]"'
            ) from exc

        model, base_url = spec.split("@", 1)
        key = key_for(base_url, key_var)
        if key is None and key_var and os.environ.get(key_var):
            import warnings

            warnings.warn(
                f"counterfix: {key_var} is not sent to {url_host(base_url) or base_url}; keys go"
                f" only to their own provider or to hosts listed in {TRUSTED_HOSTS_ENV}",
                UserWarning,
                stacklevel=2,
            )
        from openai import DefaultHttpxClient

        client = OpenAI(
            base_url=base_url,
            api_key=key or "none",
            # a redirect would re-send the prompt (and, same-origin, the key) elsewhere
            http_client=DefaultHttpxClient(follow_redirects=False),
            default_headers=with_accept_encoding(),  # gzip/deflate only, as for presets
            timeout=timeout or 60.0,
            max_retries=1,
        )
        return OpenAICompatibleCaller(client, model, provider=base_url)
    provider, _, model = spec.partition(":")
    if provider == "anthropic":
        try:
            from anthropic import Anthropic, DefaultHttpxClient as AnthropicHttpxClient
        except ImportError as exc:
            raise ImportError("this needs the Anthropic SDK: pip install anthropic") from exc
        from counterfix.core.caller import AnthropicCaller

        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("set ANTHROPIC_API_KEY in your environment or .env file")
        if not model:
            raise ValueError("give the model: anthropic:<model name>")
        anthropic_client = Anthropic(
            timeout=timeout or 60.0,
            max_retries=1,
            http_client=AnthropicHttpxClient(follow_redirects=False),  # as for presets
            default_headers=with_accept_encoding(),  # gzip/deflate only, as for presets
        )
        return AnthropicCaller(anthropic_client, model)
    return make_caller(spec, timeout=timeout)


def pace_for(spec: str) -> float:
    """Requests per minute for a spec; 0 (no pacing) for specs without a preset."""
    try:
        return rpm_for(spec)
    except ValueError:
        return 0.0
