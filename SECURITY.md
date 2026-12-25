# Security policy

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private reporting instead:
**Security -> Report a vulnerability** on this repository. You will get an answer within
7 days.

## What counts

For example: a way for model output or a log file to run code (the F8 check evaluates
judge-written expressions with a whitelist-only evaluator, never `eval`), a way for
model-written code to run when code execution is off, or to escape the sandbox when it is
on (off by default; `--allow-code` or `COUNTERFIX_ALLOW_CODE=1` turns it on, and
`--sandbox docker` runs it with no network and resource caps), a way for API keys to end
up in logs or reports, text in a judged answer or retrieved passage that takes over the
judge, or HTML reports that execute content from a call.

Also, since 0.5: a way for an API key to reach a host it should not (see below), for a
`.env` file or a results file to grant trust, for a client counterfix builds to follow a
redirect, or for a key value to appear unmasked in an error, a verdict or a report.

Since 0.5.5: a way for the call being checked, its schemas or a results file to make
counterfix open a URL or a local file. Up to 0.5.4, a `$ref` in a JSON schema
(`response_format`, `tools`, the `json_valid` metric, a Promptfoo `is-json` assertion) could
do that; if you check calls whose schemas come from other people, use 0.5.5 or later.

## How keys are handled (0.5)

* A key goes only to its own provider's host over https on the default port, unless you
  list another host for it in `COUNTERFIX_TRUSTED_HOSTS` (`host=KEY_VAR`). The variable is
  read only from the process environment, never from `.env`.
* URLs that are not plain (user info, whitespace or control characters, backslashes,
  non-ASCII hosts, or a host that Python's parser and any installed SDK URL parser, httpx2
  or httpx, read differently) are refused before any key decision.
* Clients counterfix builds do not follow redirects. Clients you pass to `guard()` keep
  their own settings.
* Key values of `OPENAI_API_KEY`, `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`
  and `ANTHROPIC_API_KEY` are masked in error text that counterfix keeps, prints or logs: fix
  and `speed_fix()` attempts, judge verdicts, detector errors and skipped checks,
  `evaluate()` results, `guard()` retry errors, `DailyLimitError`, command-line messages and
  counterfix's own log warnings. The whole value is masked, and so is any run of 12 or more
  of its characters; a short preview (`gsk_abcd...wxyz`) is not. A key passed in code
  rather than through these variables, and any other secret, is not known to counterfix and
  is not masked.
* Exceptions raised by the SDK itself reach you unchanged. `DailyLimitError` keeps the
  SDK's exception as `__cause__`, unchanged, so a printed traceback (or a logger called with
  `exc_info`) shows the provider's message as the provider sent it.
* The LiteLLM callback does not record `api_key` or request headers.

## Not a security boundary

* The harm check (`request_safety`) is a judge's opinion used to keep fixes on refused
  calls conservative: over-refusal fixes, and from 0.5.2 every change tried on a call whose
  answer was a refusal. From 0.5.3 only a judge of a different, known model family (every
  member of a panel) can pass such a change; that is a comparison of model names, not
  proof that the judge is independent of the model. It was measured on 15 appropriate and
  15 boundary answers with no clear-harm cases; it is **not validated for detecting serious harm** and
  must not be used as a content-safety filter. See
  [Measured results](https://kansadwala.github.io/CounterFix/results/#over-refusal-harm-check-new-in-05).
* The prompt-injection check (F13) and its fixes reduce risk; they do not make untrusted
  input safe to follow.

## Supported versions

Security fixes go into the latest release on PyPI (currently the 0.5 series).
