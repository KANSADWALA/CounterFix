# Troubleshooting

## `TypeError: process() takes no keyword arguments`

An old `brotli` (before 1.2) with openai 3.x or anthropic 2.x: the SDK asked for brotli and
cannot decode it. Clients counterfix builds ask for gzip instead; if you still see it, the
server ignored that, or the client is your own. Upgrade brotli (`pip install "brotli>=1.2"`)
or uninstall it.

## `DailyLimitError: ...: the daily limit is used up`

The provider said the day's quota is gone. counterfix stops at once and refuses every
later call through the same caller without sending it. Wait for the reset, or use another
model or provider (`fix(..., caller=...)`, or a judge spec). If a fix search was running,
`result.stopped` says "the search is incomplete": nothing in it is verified by that stop.

## A 429 that keeps being retried

A per-minute limit is retried up to 6 times, waiting what the provider asks
(`Retry-After`, Gemini's `retryDelay`, Groq's "try again in"). If your provider's daily-limit
reply does not say "per day" or "daily" and has no structured quota id, it is treated as
per-minute: see [Providers](providers.md#rate-limits-and-daily-quotas).

## `fix()` stopped: "the model could not be called"

Every re-run failed before an answer came back. `result.unreachable` holds the first error
(keys masked). Common causes: a wrong model id (404), a missing key, the provider down, or
Ollama not running.

## `diagnose --judge --fail-on-failure` exits 2

Exit 1 means failures were found. Exit 2 means the command could not do its job: a bad file, a
judge it could not set up, or a judge that failed while checking, so some calls were not fully
checked (`diagnosis.check_failed` says why, and the report lists them). A clean exit 0 means
every check that applied really ran.

## Ollama: connection refused, or 404 "try pulling it first"

* Connection refused: start Ollama (`ollama serve`, or the desktop app). The `ollama:` preset
  calls `http://localhost:11434/v1` only, whatever `OLLAMA_HOST` says; for another host use
  `MODEL@http://HOST:11434/v1`.
* 404: the model is not pulled. counterfix never pulls; run `ollama pull qwen2.5:3b` (or the
  model you named) yourself.
* A timeout on the first call: the model is loading. Pass a longer timeout
  (`presets.make_caller("ollama:qwen2.5:3b", timeout=120)`).

## A call to my proxy went out without the key (warning names the variable)

Since 0.5 a key goes only to its own provider's host unless you trust another:
`COUNTERFIX_TRUSTED_HOSTS=your-proxy=OPENAI_API_KEY` in your environment (never read from
`.env`). See [In production](production.md).

## The LiteLLM callback reports every call twice

A second `litellm_callback()` handler was registered. LiteLLM keeps every handler it has
used, even after `litellm.callbacks` is reassigned. Create the handler once, at start-up,
and reuse it.

## Every fix is `insufficient_evidence`

A run whose check could not run is never a pass: look at the attempts' `seen` notes in
`explain()`. Usual causes: the judge failed (no key, a daily limit, an endpoint that rejects
JSON mode), the judge budget (`max_judge_calls`) ran out, or the plain retry and the change
both had too few runs. On a call whose answer was a refusal (from 0.5.2), a re-run that no
longer refuses also needs a confident `appropriate` from a judge of a different, known
model family: with `judge=False`, no judge key, the model judging itself, or a judge whose
family is the same, unknown or declared, such re-runs fail
(see [the harm check](fixes.md#refused-calls-the-harm-check)).

## An over-refusal (F3) is found but no fix is tried

Over-refusal changes are opt-in (`fix(..., allow_safety_changes=True)`) and need a judge
of a different, known model family: not `judge=False`, not the model judging itself, and
not a judge of its family or of an unknown or declared family. `counterfix setup` and
`result.judge_relation` show the relation.

## `UnicodeEncodeError` when output is redirected, or `\u0924`-style escapes

Up to 0.5.1, `counterfix diagnose` and the other commands could stop with
`UnicodeEncodeError: 'charmap' codec can't encode characters` when their output was
redirected or piped on Windows and a prompt or answer contained Hindi, emoji or another
script the ANSI code page lacks. From 0.5.2 such characters are written as escapes
(`\u0924`, `\U0001f642`). For the real characters, see
[Non-ASCII text in redirected output](cli.md#non-ascii-text-in-redirected-output).
