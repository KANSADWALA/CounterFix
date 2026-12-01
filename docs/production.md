# In production

The common settings are keyword shortcuts on `guard` (and `watch`), so most setups need
no `Config` object:

```python
client = counterfix.guard(
    OpenAI(),
    log="calls.jsonl",  # every call and its diagnosis
    sample_rate=0.05,  # background judge checks (see below)
    judge="groq:qwen/qwen3.8-27b",  # optional; otherwise picked from your keys
    mode="retry",  # re-run a flagged call once with a known fix
)
```

For the other settings (hourly cap, hooks, rules) pass a `counterfix.Config`; shortcuts
given next to it override the matching fields.

## Log every call

```python
client = counterfix.guard(OpenAI(), log="calls.jsonl")
# same as: guard(OpenAI(), config=counterfix.Config(on_diagnosis=counterfix.log_to("calls.jsonl")))
```

Each line is `{"record": ..., "diagnosis": ...}`: the call and what the live checks found.

## Reports

```bash
counterfix diagnose calls.jsonl                      # terminal summary (free)
counterfix diagnose calls.jsonl --judge --html report.html --json results.jsonl
counterfix diagnose calls.jsonl --fail-on-failure    # exit code 1 if any call failed
```

The HTML report is one self-contained file to send to a teammate: totals per failure
type, then each call with its prompt, answer, why it was flagged and what to try.

## Judge checks on live traffic, with a cost cap

```python
config = counterfix.Config(
    sample_rate=0.05,  # every flagged call + 5% of the rest
    max_judged_per_hour=60,  # calls over the cap are skipped, never delayed
    judge="groq:qwen/qwen3.8-27b",
    on_judged=counterfix.log_to("judged.jsonl"),
)
```

Judge checks run on one background thread: your call returns as fast as before. A full
queue drops new calls rather than waiting; `counterfix.background.stats` counts what was
judged and skipped. Call `counterfix.background.flush()` before a short script exits.

## Automatic retry

`Config(mode="retry")` re-runs a failed call once with a known parameter fix (for example
`max_tokens` raised 4x and to at least 1,024: a limit is a ceiling, so a short answer costs
no more), keeps whichever response is better, and records the attempt in
`diagnosis.retries`. It never raises if the retry fails. Add your own per-model fixes with
`RuleStore` and `FixRule`.

Retry mode is not the statistical verification that `fix()` performs. By default it makes
one retry (`max_extra_calls` allows more), and a response counts as better when the live
checks find the failure gone or reduced in that single run, which can be luck. To test a
change against an unchanged retry, use `counterfix.fix()` or `counterfix fix calls.jsonl`.

## OpenTelemetry

```python
config = counterfix.Config(on_diagnosis=counterfix.otel.export())
```

Each diagnosis becomes a short `counterfix.diagnosis` span under your request span, with
`gen_ai.*` attributes and `counterfix.failures`, `counterfix.top`,
`counterfix.top.confidence` and `counterfix.top.fix`. Needs `pip install "counterfix[otel]"`.

## Compressed responses (brotli)

The clients counterfix builds (presets, `MODEL@http...` and `anthropic:` specs, and the
synchronous copy of an async client you pass in) ask for `Accept-Encoding: gzip, deflate`.
openai 3.x and anthropic 2.x decode brotli through httpx2, which needs `brotli` 1.2.0 or later
but asks for brotli whenever any `brotli` is installed: with brotli 1.1.0 every brotli reply
fails with `TypeError: process() takes no keyword arguments`. Asking for gzip/deflate avoids
that without a new dependency.

Two cases are not covered. A server that ignores `Accept-Encoding` and still sends brotli
fails the same way, and so do clients you build yourself (counterfix uses them unchanged).
If you see that error, upgrade brotli to 1.2 or later, or uninstall it:

```bash
python -c "import brotli; print(brotli.__version__)"   # < 1.2.0 is affected
```

## API keys and trusted hosts

counterfix sends a key only to its own provider's host, over https on the default port
(`OPENAI_API_KEY` to api.openai.com, `GROQ_API_KEY` to api.groq.com, `GEMINI_API_KEY` to
generativelanguage.googleapis.com, `OPENROUTER_API_KEY` to openrouter.ai; the `anthropic:`
spec gives `ANTHROPIC_API_KEY` to the Anthropic SDK, which uses its own default host). To let
another host have one of the four, name both:

```bash
export COUNTERFIX_TRUSTED_HOSTS="llm.mycompany.internal=OPENAI_API_KEY"
```

Repeat the entry for a second key; a host listed without `=KEY` may be re-run against but
gets no key. Keys go over https only, except to a loopback host you listed; localhost is not
trusted unless listed. The variable is read only from your environment, never from a `.env`
file. Unlisted hosts get the call without a key, with a warning that names the variable,
never its value. Clients counterfix builds do not follow redirects, and key values echoed in
errors are masked (`<OPENAI_API_KEY>`). Clients you build yourself and pass to `guard()`
keep their own settings.

## Rate limits and daily quotas

Re-runs and judge calls wait out per-minute 429s (as the provider asks) and stop at once on
a daily quota with `DailyLimitError`, sending nothing more through that caller. Gemini's
structured quota errors are recognised. Details and limits:
[Providers](providers.md#rate-limits-and-daily-quotas).

## Privacy

No telemetry. Logs stay where you write them. Judge checks send the prompt and answer to
the judge you chose; use a local Ollama judge to keep them on your machine.
