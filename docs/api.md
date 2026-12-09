# Python API

The public surface is frozen by a test (`tests/test_public_api.py`). `import counterfix`
gives these names:

| Name | What it is |
| --- | --- |
| [`guard`](#guard) | wrap an LLM client so every call is checked |
| [`watch`](#watch) | the same for any function that calls a model |
| [`diagnose`](#diagnose) | live checks plus judge checks on one call |
| [`fix`](#fix) | search for a change that beats a plain retry |
| [`configure`](#configure) | set the judge once per process |
| [`log_to`](#log_to) | a hook that appends every guarded call to a JSONL file |
| [`CallRecord`](#callrecord), `Message` | one call: what was asked and what came back |
| [`Diagnosis`](#diagnosis) | the findings for one call |
| [`FixResult`](#fixresult) | what a fix search tried and found |
| [`Config`](#config) | settings for `guard()` and `diagnose()` |
| `FailureType` | the failure types F1 to F14 (e.g. `FailureType.TRUNCATION`, value `"F1"`), plus `INFRA`, `FILTER`, `EMPTY` and `UNCLASSIFIED` |
| `__version__` | the installed version |

More names load on first use, for example `counterfix.evaluate`, `counterfix.load_log`,
`counterfix.FixAttempt`, `counterfix.Finding`, `counterfix.SelfJudgeWarning`,
`counterfix.NoJudgeError`, `counterfix.litellm_callback` and
`counterfix.langchain_callback`.

## guard

```text
counterfix.guard(client, *, config=None, detectors=None, provider=None, mode=None,
                 log=None, judge=None, sample_rate=None)
```

Wraps an OpenAI-compatible client (`chat.completions.create`) or an Anthropic client
(`messages.create`), sync or async, and returns it typed as the client you passed. Each
response gets `response.diagnosis`.

| Parameter | Meaning |
| --- | --- |
| `config` | a [`Config`](#config); the shortcuts below win over it |
| `detectors` | replaces the built-in live detectors |
| `provider` | label for each record (e.g. `"groq"`); read from the client's base URL when known, so `fix()` can re-run the call later |
| `mode` | `"flag"` (default: only attach a diagnosis) or `"retry"` (re-run a flagged call once with a known change; not statistical verification) |
| `log` | a path: append every call to a JSONL file |
| `judge`, `sample_rate` | background judge checks on a share of calls (with a cost cap, `Config.max_judged_per_hour`) |

## watch

```python
@counterfix.watch(model=None, config=None, detectors=None, log=None, judge=None, sample_rate=None)
def ask(prompt): ...
```

Decorates a function that calls a model so each call gets the live checks. There is no
retry mode: a plain function cannot be re-run with a changed request.

## diagnose

```text
counterfix.diagnose(target, *, judge=None, detectors=None, config=None) -> Diagnosis
```

`target` is a response from a guarded client, its `Diagnosis`, or a `CallRecord`.
`judge` is a spec such as `"groq:qwen/qwen3.8-27b"`, a list of specs (a voting panel) or a
judge object; `None` chooses automatically ([order](diagnose.md#bring-your-own-judge));
`judge=False` runs only the live checks (no calls, no key). `detectors` replaces the
default set.

## fix

```text
counterfix.fix(target, *, judge=None, caller=None, runs=6, max_runs=30, check_retry=True,
               profile="auto", alpha=0.05, check=None, allow_safety_changes=False,
               max_judge_calls=None, allow_self_judge=False) -> FixResult
```

| Parameter | Meaning |
| --- | --- |
| `target` | a guarded response, its `Diagnosis`, or a `CallRecord`. A judged `Diagnosis` is reused; anything else is diagnosed again |
| `judge` | as in `diagnose()`; `judge=False` for live checks only |
| `caller` | what re-runs the call; default: the guarded client, or the provider preset named on the record |
| `runs` | re-runs of the plain retry and of each change (6) |
| `max_runs` | cap on all model calls of the search (30) |
| `max_judge_calls` | cap on all judge calls, the diagnosis included (default `4 * max_runs`) |
| `alpha` | the chance, across the search, of calling a useless change verified (0.05) |
| `check_retry` | `False` skips the plain retry and assumes it never passes; only for failures that repeat every time |
| `profile` | `"auto"` orders changes by a stored model profile; `None` keeps the default order |
| `check` | your own test of an answer ([Fix with your own test](your-check.md)); not a safety judge |
| `allow_safety_changes` | `True` lets the search try `state_purpose` for an over-refusal; needs a judge of a different, known model family ([Safety of fixes](safety-overview.md)) |
| `allow_self_judge` | `True` accepts a fix for a failure only a judge can see (F4, F5, F8, F9, content instructions) when the judge is the model being fixed (`False`); never relaxes a safety check |

`fix()` raises `counterfix.fixes.engine.CheckError` when your check raises on the original
call. It is synchronous; in async code run it in a thread
(`await asyncio.to_thread(counterfix.fix, response)`).

## configure

```python
counterfix.configure(judge="groq:qwen/qwen3.8-27b")
counterfix.configure(model_families={"acme-support-v3": "llama"})
```

Sets the judge for judge checks, once per process: a spec, a list of specs (a panel;
three model families recommended), or any object with `name` and `ask(task)`. `None` goes
back to automatic detection; leaving `judge` out keeps the configured judge.
`model_families` declares the family of model names counterfix cannot read (`{}` clears
them, leaving it out keeps them). A declaration can only make the judge rules stricter
([which judges can decide](safety-overview.md#which-judges-can-decide-the-harm-check)).

## log_to

```python
counterfix.guard(client, config=counterfix.Config(on_diagnosis=counterfix.log_to("calls.jsonl")))
```

A `Config.on_diagnosis` hook that appends every guarded call to a JSONL file
(`guard(client, log="calls.jsonl")` is the shortcut). The file keeps full prompts and
answers; secret-looking headers and parameters are masked. `counterfix.load_log(path)`
reads it back as `CallRecord`s.

## Diagnosis

| Field or member | Meaning |
| --- | --- |
| `findings` | the failures found, as `Finding`s: `failure_type`, `confidence` (a fixed value per check, not calibrated), `evidence` (`detector`, `detail`, `data`), `prescription` (`kind`, `description`, `patch`, `verified`), `inferred` |
| `suppressed` | findings set aside: one mistake gets one cause (for example F8 over F4), or a judge cleared them (a justified refusal) |
| `checked`, `skipped`, `errors` | which checks ran, which were skipped and why, internal errors (never raised to your app) |
| `judge` | the judge behind judge-based findings |
| `retries`, `retried_from` | what retry mode did, and the first call's findings |
| `ok` | `True` when nothing was found |
| `top` | the most confident finding |
| `model_failures` | findings of the model failure types (excludes infrastructure, filter, empty output) |
| `summary()` | one line |
| `explain()` | a few lines: each finding, why, and what to try |

## FixResult

| Field or member | Meaning |
| --- | --- |
| `status` | `verified` when a fix was found; otherwise the first of `regression_detected`, `insufficient_evidence`, `partially_improved_not_verified`, `not_fixed` among the changes tried (a regression is never hidden); `None` when no change was tried ([Reading a fix result](statuses.md)) |
| `fix` | the verified `FixAttempt`, or `None` |
| `attempts` | every change tried (`FixAttempt`) |
| `retry` | the plain retry (`FixAttempt`), or `None` with `check_retry=False` |
| `stopped` | why the search ended, in words |
| `level` | the p-value a change had to reach (`alpha` over the number of changes) |
| `calls`, `judge_calls` | model and judge calls actually made |
| `escalation` | what to try outside the prompt when nothing passed |
| `unreachable` | the error when the model could not be called |
| `check` | the name of your check, when one decided the runs |
| `statuses` | how many changes ended with each status, e.g. `{"regression_detected": 1, "not_fixed": 2}` |
| `judge`, `judge_source` | the judge that checked the re-runs, and where it came from (passed in, `configure()`, an API key, the model itself); `None` without a judge |
| `judge_relation` | that judge against the model being fixed: `self`, `same_family`, `unknown`, `different_family` (no shared identity found in the names, not proven independence); `None` without a judge |
| `checked_by` | what decided the re-runs: `judge`, `your_check` or `live_rules` (no judge: judged failure types were not checked) |
| `diagnosis` | the `Diagnosis` the search started from |
| `explain()` | the human-readable report |

`FixAttempt` (one change, or the plain retry):

| Field | Meaning |
| --- | --- |
| `name`, `description`, `failure_type`, `kind` | which change, for which failure |
| `changed` | the parameters that changed, e.g. `{"max_tokens": 256}` |
| `params` | the full request parameters to use |
| `messages` | the full new messages when the prompt changed, else `None` |
| `runs`, `observed` | runs made; runs that returned a readable answer |
| `passed` | runs that passed |
| `p_value` | one-sided Fisher exact p-value against the plain retry |
| `verified` | for a change: it beat the retry. For the plain retry: it passes so often that no change could be shown better |
| `status` | the change's status; `None` for the plain retry |
| `unverified` | why a change that passed is still not verified |
| `partial`, `regressed` | runs where the target failure was gone but another stayed; runs with a failure the call did not have |
| `seen` | what failed runs still showed, as text |
| `errors` | calls that failed (key values masked) |
| `metadata` | what re-runs carry; `metadata["evidence"]` records what scored `gold_passage` |

## Config

| Field | Default | Meaning |
| --- | --- | --- |
| `mode` | `"flag"` | `"retry"` may re-run a flagged call with a known change |
| `enabled` | `True` | `False` turns counterfix off without removing the wrapper |
| `fail_open` | `True` | internal errors are logged and recorded, never raised |
| `max_extra_calls` | `0` | extra calls per live call in retry mode (0 means one retry) |
| `rules` | `None` | the fixes used in retry mode (`RuleStore`); `None` uses the built-in rules |
| `on_diagnosis` | `None` | callback after every live diagnosis, e.g. `log_to(...)` |
| `sample_rate` | `0.0` | share of calls also judged in the background (flagged calls always are, when above 0) |
| `max_judged_per_hour` | `60` | cost cap for background judge checks |
| `judge` | `None` | judge for background checks; `None` chooses as `diagnose()` does |
| `on_judged` | `None` | callback with each background diagnosis |

## CallRecord

`CallRecord(provider=None, model=None, messages=[], params={}, response_text=None, ...)`:
one call. Fields: `id`, `provider`, `model`, `messages`, `params`, `response_text`,
`reasoning_text`, `finish_reason`, `tool_calls`, `usage`, `latency_ms`, `timing`, `error`,
`metadata`. Properties: `system_text`, `prompt_text` (the last user message),
`answer_text` (the visible answer, inline reasoning removed), `max_tokens`.

## Errors and warnings

| Name | When |
| --- | --- |
| `counterfix.NoJudgeError` | no judge was given, configured or found, and the checked model cannot judge itself (no client to fall back on) |
| `counterfix.SelfJudgeWarning` | no other judge was found, so the checked model judges itself |
| `counterfix.fixes.engine.CheckError` | your `check=` raised on the original call |
| `counterfix.core.caller.DailyLimitError` | a provider's daily quota is used up; the search stops at once |
