# Providers and what was tested live

counterfix talks to any OpenAI-compatible endpoint and to Anthropic's Messages API. The
presets (`groq:`, `gemini:`, `ollama:`, `openai:`, `openrouter:`) and the specs
`anthropic:MODEL` and `MODEL@http(s)://host/v1` build the client for you; `guard()` also
takes a client you made yourself.

**Tested live** below means a real request to the provider with this release's code as it
stood on the date given (the 2026-11-15 runs predate the Gemini daily-quota fix of
2026-11-30; the 2026-12-01 runs include it, but none reached a daily quota, so the
daily-limit stop has not been exercised live). **Offline** means the real SDK against a fake server on 127.0.0.1 (or a library's
own mock mode), with no network. Offline tests show that counterfix handles a provider's
replies and errors as they are documented or were observed; they do not show that the
provider behaves that way today.

| Provider / integration | As a target model (guard, diagnose, fix) | As a judge | Tested live with 0.5 code |
|---|---|---|---|
| Groq | yes | yes (default `qwen/qwen3.8-27b`) | **yes**: smoke test 2026-11-15 (gpt-oss-120b target, 8/8 checks, 19 requests); harm-check judge run 2026-11-15 (30 requests); through the LiteLLM callback 2026-12-01 (2 requests) |
| Gemini | yes | yes (default `gemini-3.5-flash-lite`) | **yes**: as a target 2026-12-01 (`gemini-3.5-flash-lite`, 7/7 scenarios: guard, F1, `fix()` verified, a sync copy of an async client, a 404, streaming; 16 logical calls, 17 HTTP requests); as a judge, harm-check run 2026-11-15 (30 requests) |
| Ollama (local) | yes | yes | **yes**: as a target 2026-12-01 (Ollama 0.40.19, `qwen2.5:3b`, 7/7 scenarios: guard sync, async and streamed, F1, `fix()` verified, a never-pulled model's 404; 16 logical calls, 17 HTTP requests to localhost). Not live as a judge. Ollama was used live with 0.1-0.4 code for the benchmarks in [Measured results](results.md) |
| OpenAI | yes | yes | **no**: offline only |
| OpenRouter | yes | yes | **no**: offline only |
| Anthropic (`anthropic:` spec, `guard(Anthropic())`) | yes | yes | **no**: offline only, with the real `anthropic` SDK (0.84 and 2.8) |
| Any `MODEL@http(s)://host/v1` | yes | yes | **no**: offline only |
| LiteLLM callback | observes LiteLLM calls | n/a | **yes**: 2026-12-01, LiteLLM 1.109.1 to Groq `openai/gpt-oss-120b`, one sync and one async call, one diagnosis each (2 requests). Streaming, failed calls and double registration: offline only, with the real LiteLLM (`mock_response`, no network) |
| LangChain callback, OpenTelemetry, MCP server, LlamaIndex | observe or export | n/a | **no**: offline with the real libraries |

**Model names (2027-01-02, 0.5.7 code):** `fix()` compares the model names in the answers
([one model per search](fixes.md#one-model)). In 14 live calls each, Gemini
(`gemini-3.5-flash-lite`) and a local Ollama (`qwen2.5:3b`) answered under exactly the name
asked for, as the model being fixed and as a judge, and `fix()` verified a cut-off answer on
each. How OpenRouter names models has not been tested live.

## Rate limits and daily quotas

Calls that counterfix makes (re-runs in `fix()`, judge calls) go through
`RateLimitedCaller`:

* A **per-minute** 429 is waited out and retried, up to 6 times: the wait is the
  provider's `Retry-After` header, Gemini's `retryDelay` ("41s") in the error body, or
  Groq's "try again in 1.5s", plus one second; otherwise 15 s, 30 s, ...
* A **daily** quota stops at once with `DailyLimitError`, and every later call through the
  same `RateLimitedCaller` raises it again **without sending anything** (on every thread).
  For Gemini, the structured quota id in the error body decides
  (`GenerateRequestsPerDayPerProjectPerModel-FreeTier` stops, `...PerMinute...` waits); for
  other providers, the error text (`per day`, `daily`, Groq's `(TPD)` / `(RPD)`).
  A provider whose daily-limit reply says none of these is treated as per-minute: retried up
  to 6 times, then the error is raised.
* A 500, 502, 503 or 504, or a connection error, is retried twice (5 s, then 10 s).
  Timeouts are not retried by counterfix (the SDK's own `max_retries` still applies; the
  preset clients use 1).
* In `fix()`, a call that cannot be made is never a pass. If the quota runs out part way,
  the search stops: `result.unreachable` holds the error and `result.stopped` says
  "the model could no longer be called, so the search is incomplete"; nothing is verified
  by it.

The Gemini daily-quota handling is tested against Gemini's documented error shape on a
fake server (Windows and Linux); a real Gemini daily-quota reply has not been seen live
with this release.

Your own client, passed to `guard()`, is used as you configured it: counterfix adds no
retries to the calls you make yourself.

## Ollama

* The `ollama:` preset always calls `http://localhost:11434/v1`, with the key `ollama`
  (Ollama ignores it) and no pacing. It does **not** read `OLLAMA_HOST`, although
  `counterfix setup` and judge auto-detection look for models there. For Ollama on another
  host, use the spec `MODEL@http://HOST:11434/v1` (a host that is not yours gets no key; see
  `COUNTERFIX_TRUSTED_HOSTS` in [In production](production.md)).
* A model that was never pulled gives a 404 ("model ... not found, try pulling it first")
  that passes through unchanged and is not retried; counterfix never pulls a model.
* The first call after Ollama loads a model can be slow; the preset timeout is 60 s
  (`presets.make_client("ollama", timeout=...)` to change it).

## LiteLLM

```python
import litellm, counterfix

litellm.callbacks = [counterfix.litellm_callback()]  # once, at start-up
```

The callback observes successful calls only (sync, async, streamed: one diagnosis per call);
a failed call raises your exception unchanged. It never retries and makes no calls of its
own unless you set a background `sample_rate` (judge calls). Keys and request headers
(`api_key`, `extra_headers`) are not put on the record.

**Register it once.** LiteLLM keeps every handler it has used in its own lists: assigning
`litellm.callbacks` again does not remove an earlier handler, so a second
`litellm_callback()` means every call is diagnosed twice (and background judge calls
double). Registering the same handler object twice is harmless.

The recorded provider is `litellm`, not the provider LiteLLM routed to, so `fix()` on such a
record needs a `caller=`.
