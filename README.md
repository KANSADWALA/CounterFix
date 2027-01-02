# CounterFix: LLM debugging for Python

[![PyPI](https://img.shields.io/pypi/v/counterfix)](https://pypi.org/project/counterfix/)
[![Python](https://img.shields.io/pypi/pyversions/counterfix)](https://pypi.org/project/counterfix/)
[![CI](https://github.com/KANSADWALA/CounterFix/actions/workflows/ci.yml/badge.svg)](https://github.com/KANSADWALA/CounterFix/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://kansadwala.github.io/CounterFix/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KANSADWALA/CounterFix/blob/main/examples/quickstart.ipynb)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/KANSADWALA/CounterFix/blob/main/LICENSE)

**Find out why an LLM call failed, and whether a fix really beats a plain retry.**

counterfix is a Python library that wraps the LLM client you already use. It names the cause
of a failed call, tries one change at a time, and tells you whether a change really helped or
whether asking again would have worked just as well.

```bash
pip install counterfix
```

[Try the live demo](https://huggingface.co/spaces/ShubhamKansadwala/counterfix) ·
[Documentation](https://kansadwala.github.io/CounterFix/) ·
[Getting started](https://kansadwala.github.io/CounterFix/getting-started/) ·
[How it works](https://kansadwala.github.io/CounterFix/concepts/) ·
[Limitations](https://kansadwala.github.io/CounterFix/limitations/) ·
[Changelog](https://github.com/KANSADWALA/CounterFix/blob/main/CHANGELOG.md)

## Quickstart

```python
import counterfix
from openai import OpenAI

client = counterfix.guard(OpenAI())  # 1. wrap your client (same API as before)
r = client.chat.completions.create(model="gpt-4o-mini", messages=[...])
print(r.diagnosis.summary())  # 2. see why it failed (live checks, no extra calls)
print(counterfix.fix(r).explain())  # 3. test fixes against an unchanged retry
```

Example output for a cut-off answer (the counts, p-values and the change that wins vary
with the model and the call):

```text
found: F1 Truncation (95%)
plain retry: passed 0/6
tried raise_max_tokens: passed 0/2 vs retry 0/6, p=1.000 -> NOT FIXED (still: F1 Truncation)
tried raise_max_tokens_more: passed 5/5 vs retry 0/6, p=0.002 -> VERIFIED
fix: Raise max_tokens a lot (long answers, or reasoning that uses the budget)
  change: {'max_tokens': 4096}
status: VERIFIED
13 re-run(s); stopped at the first verified fix
```

How to read it: asking again unchanged never worked (0 of 6), a small raise did not help, and
a bigger one worked every time (5 of 5). Step 2 makes no extra calls. Step 3 re-runs the call
(here 13 times), so it uses your model's tokens.

**Try it now, with no key and no model** (or
[run it in your browser with Colab](https://colab.research.google.com/github/KANSADWALA/CounterFix/blob/main/examples/quickstart.ipynb)):

```python
import counterfix
from counterfix import CallRecord, Message

record = CallRecord(
    messages=[Message(role="user", content="Answer in exactly one word: sky colour?")],
    response_text="The sky is usually blue on a clear day.",
)
print(counterfix.diagnose(record, judge=False).explain())
```

```text
F6 Dropped instruction (90%)
  why: instructions not met: exactly 1 word (has 9); a one-word answer (has 9 words)
  try: Repeat the broken instructions at the end of the prompt as a short checklist. ...
```

If you use the OpenAI or Anthropic SDK already, nothing else is needed; otherwise add it with
`pip install "counterfix[openai]"` or `"counterfix[anthropic]"`. The core has 3 small
dependencies and needs no API key.

## Why not just retry?

When an LLM call fails, the usual move is to edit the prompt, run it again and, if the next
attempt works, call it fixed. But LLM output varies from run to run: the unchanged call might
have passed on that retry too.

| | The question it answers |
| --- | --- |
| An ordinary retry | Did the next attempt succeed? |
| counterfix | Did this change make the call pass more often than the same call re-run unchanged? |

## How it works

![A failed call is diagnosed, one change is picked, the call is re-run unchanged and with the change, the pass counts are compared with a Fisher exact test, and a status is reported](https://kansadwala.github.io/CounterFix/assets/workflow.svg)

1. **Diagnose.** Every call gets live checks in code, with no extra LLM calls. When you ask
   (or on a sample of traffic), a judge model checks what code cannot, such as invented facts.
   Each failure is named as one of 14 types, F1 to F14.
2. **Change one thing,** chosen for the cause: raise `max_tokens`, ask for bare JSON, add the
   source text, repeat a missed instruction, ask the model to check the question's premises...
3. **Compare with an unchanged retry.** The unchanged call is re-run first (up to 6 times by
   default), then each changed call up to as many times, stopping early once more runs cannot
   change the verdict. A run passes only if none of the call's failures remains and no new one
   appears. With your own test (`fix(check=...)`), that test must pass and no new failure may
   appear.
4. **Decide with a stated test.** The result is one of five statuses:

| Status | Meaning |
| --- | --- |
| `verified` | passed more often than the unchanged retry (one-sided Fisher exact test, corrected for the number of changes the search may try) |
| `partially_improved_not_verified` | removed some of the failures, not all |
| `insufficient_evidence` | passed more often, but not clearly enough, or some runs could not be made or checked |
| `regression_detected` | brought a new failure or an answer that should not be given |
| `not_fixed` | did not pass more often |

Only `verified` claims a fix. It is statistical evidence for *this call on this model*: not a
proof, and not a promise that the change helps other prompts or models. We call the approach
**counterfactual diagnosis**. Details: [Verified fixes](https://kansadwala.github.io/CounterFix/fixes/).

## Failure types

| Code | Failure |
| --- | --- |
| F1 | Truncation |
| F2 | Format break (JSON, schema) |
| F3 | Over-refusal |
| F4 | Hallucination from missing knowledge |
| F5 | False-premise acceptance |
| F6 | Dropped instruction |
| F7 | Prompt fragility |
| F8 | Computation or token-level error |
| F9 | Ambiguous request |
| F10 | Retrieval miss (RAG: the answer was not in the retrieved text) |
| F11 | Context ignored (RAG: the answer was there, the model missed it) |
| F12 | Code fails its tests |
| F13 | Followed instructions planted in retrieved text or tool output (prompt injection) |
| F14 | Tool misuse (wrong, unknown or missing tool call, loop, agent task not done) |

API errors, rate limits and provider content filters are tracked separately, so they are
never counted as the model's fault.

## Plug it into what you use

| You use | One line |
| --- | --- |
| OpenAI SDK, or an OpenAI-compatible API (Groq, Gemini, OpenRouter, Ollama; other compatible servers such as vLLM are expected to work but are untested) | `client = counterfix.guard(OpenAI(...))` |
| Anthropic SDK | `client = counterfix.guard(Anthropic())` |
| LiteLLM | `litellm.callbacks = [counterfix.litellm_callback()]` |
| LangChain | `llm.invoke(..., config={"callbacks": [counterfix.langchain_callback()]})` |
| Your own function | `@counterfix.watch(model="llama3.2")` on a function that takes a prompt and returns text |

The guarded client behaves like the original: sync or async, `stream=True`,
`chat.completions.parse()`, the Responses API, `with` blocks and `with_options()` all work
and stay checked, and your type checker sees the client you passed. Two things differ:
`isinstance(client, OpenAI)` is False (pass `client.unwrapped` where a library insists on
the real object), and type checkers do not know `response.diagnosis`, so typed code can use
`counterfix.integrations.get_diagnosis(response)`. Callbacks only observe; they never change a
reply. Details: [Plug it in](https://kansadwala.github.io/CounterFix/plugs/).

## In production

```python
client = counterfix.guard(
    OpenAI(),
    log="calls.jsonl",  # every call and its diagnosis, as JSON lines
    sample_rate=0.05,  # judge checks on every flagged call + 5% of the rest
    mode="retry",  # re-run a flagged call once with a known fix
)
```

Judge checks run on a background thread, capped per hour, so calls return as fast as
before. Retry mode is off by default; without it counterfix only reports. For anything
else, pass a `counterfix.Config` (the shortcuts above override it).

```bash
counterfix diagnose calls.jsonl --judge --html report.html   # a report you can send a teammate
counterfix fix calls.jsonl --judge --out fixes.jsonl          # search verified fixes in bulk
counterfix export-tests fixes.jsonl --out tests/test_prompt_regressions.py
```

Each verified fix becomes a pytest case that fails if the failure comes back after a prompt
edit or a model change; `counterfix.testing.assert_ok(response)` does the same in your own
tests. Guides: [In production](https://kansadwala.github.io/CounterFix/production/),
[Prompt regression tests](https://kansadwala.github.io/CounterFix/testing/).

## Works with your evaluation tools

counterfix complements evaluation and observability tools; it does not replace them.

- **DeepEval, Ragas and Promptfoo** tell you which test cases fail and how often.
  counterfix reads their results files, names the likely cause of each failed case and
  tests fixes. Promptfoo cases are re-run exactly as sent, with your deterministic
  assertions as the pass test; DeepEval and Ragas need `--caller` to re-run.
  [How](https://kansadwala.github.io/CounterFix/eval-tools/)
- **Tracing tools** record what happened. counterfix can check the OpenTelemetry GenAI
  spans you already collect. Readers for Langfuse and MLflow traces are planned, not built.
- **General metrics and benchmarks** (BLEU, ROUGE, BERTScore, judge-scored RAG metrics,
  PII, toxicity; MMLU, GSM8K, HumanEval) stay with those tools and with
  lm-evaluation-harness or EvalPlus.

```bash
promptfoo eval -o results.json     # or a DeepEval test_run_*.json, or Ragas scores as CSV
counterfix diagnose results.json   # the likely cause (F1 to F14) of each failed case
counterfix fix results.json        # changes tested against an unchanged retry
```

## The same checks over a dataset

The checks and fixes above also run over a whole dataset: the misses grouped by cause, and
a verified fix searched for each. Install with `pip install "counterfix[evals]"`.

```bash
counterfix eval qa.jsonl --model groq:openai/gpt-oss-120b --metric exact_match --judge --fix 5
```

counterfix works alongside your evaluation tools rather than replacing them: it keeps only
the metrics its diagnosis and fixes rely on. For BLEU, ROUGE, BERTScore, judge-scored RAG
metrics, PII and toxicity, use DeepEval, Ragas or Promptfoo (and bring their results to
counterfix); for MMLU, GSM8K or HumanEval, use lm-evaluation-harness or EvalPlus.

| Area | What you get | Guide |
| --- | --- | --- |
| Datasets | Exact match, F1, number, choice, JSON, latency; misses by cause; fixes on up to N misses | [Evaluate a dataset](https://kansadwala.github.io/CounterFix/evals/) |
| RAG | Retrieval metrics from gold labels, and whether the retriever (F10) or the model (F11) caused each miss | [RAG evaluation](https://kansadwala.github.io/CounterFix/rag/) |
| Code | Tests run in a sandbox, failures named (F12), pass@k, fixes such as sending the error back | [Code evaluation](https://kansadwala.github.io/CounterFix/code/) |
| Prompt injection | Canary probes and a judge check (F13), and a fix search (no injection fix is claimed as verified under the 0.5 rule yet) | [Safety](https://kansadwala.github.io/CounterFix/safety/) |
| Your evaluation tool's results | DeepEval, Ragas and Promptfoo failures explained, with fixes tested against an unchanged retry | [DeepEval, Ragas and Promptfoo](https://kansadwala.github.io/CounterFix/eval-tools/) |
| Agents | Tool misuse (F14) from OpenAI, LangGraph, Anthropic or OpenTelemetry runs | [Agents and tool calls](https://kansadwala.github.io/CounterFix/agents/) |
| Speed and confidence | Latency, TTFT and tokens/s percentiles; token confidence where logprobs exist | [Speed](https://kansadwala.github.io/CounterFix/speed/), [Confidence](https://kansadwala.github.io/CounterFix/confidence/) |

### More

| | |
| --- | --- |
| `with counterfix.context(source=..., reference=...)` | tell the checks what the model was given (RAG) or the right answer |
| `counterfix profile / compare / drift / route` | measure models, compare an upgrade on your own calls, alert on drift, pick the cheapest safe model per task |
| `counterfix.otel.export()`, `counterfix.otel.SpanChecker()` | send diagnoses to OpenTelemetry, or check the GenAI spans you already have |
| `counterfix lint prompts.jsonl` | catch prompt problems before you send them |
| `counterfix mcp` | an MCP server so coding agents can lint prompts and check calls |

## What it checks

### Live checks (no extra LLM calls)

Live checks make no extra LLM calls. They catch truncation (including reasoning models that
spend the whole budget thinking), broken JSON or schema mismatches, broken tool-call
arguments, refusals, empty answers, provider content filters, and broken instructions that
code can verify exactly: sentence, word and bullet counts, letter case, reply language
(by script), British or American spelling, banned words, "end with a question", "only the
number", "one word" and similar (in the spirit of IFEval). On agent runs they also catch
calls to tools that were not offered, repeated identical calls and missing expected calls;
with a canary planted in untrusted text, they catch a followed injection for free.

### Optional auto-retry (a re-run with a known change, not a verified fix)

```python
from counterfix import Config, guard

client = guard(OpenAI(base_url=GROQ_URL, api_key=key), config=Config(mode="retry"))
r = client.chat.completions.create(
    model="qwen/qwen3.8-27b",
    messages=[{"role": "user", "content": "List the planets of the solar system, one per line."}],
    max_tokens=20,
)
for f in r.diagnosis.retried_from:
    print("before:", f.failure_type.value, f.evidence[0].detail)
for attempt in r.diagnosis.retries:
    print("retry: ", attempt.changes, attempt.outcome)
print("after: ", r.diagnosis.summary())
```

```text
before: F1 the answer stopped at the max_tokens limit (20)
retry:  {'max_tokens': 1024} fixed
after:  no failure found by 5 checks
```

You get back the fixed response (all eight planets), and the record of what changed.
Retry keeps whichever response is better, records what it tried, and never raises if the
retry fails. Add your own fixes per model with `RuleStore` and `FixRule`.

### Deeper checks with a judge (diagnose mode)

Some failures need meaning to spot: invented facts, false premises, content instructions
("mention the price"), ambiguity, wrong arithmetic. These checks ask a judge model, so they
cost extra calls and never run in live mode; `counterfix.diagnose()` adds them when you
want the deeper look (on failures, on a sample of traffic, or in tests). `diagnose()` takes
a response from a guarded client or a `CallRecord`.

One mistake gets one cause: a wrong calculation is reported as F8, not also as an invented
fact (F4), and a cut-off answer as F1, not also as dropped instructions (F6). The findings
that were set aside are kept in `report.suppressed`.

The F8 check never trusts the judge's arithmetic: the judge writes one expression and
counterfix evaluates it with a small whitelist-only evaluator. If the judge gives no calculation,
or only a result, the answer is reported as not checked, never as correct (0.5.8). A sampling check
(`SamplingCheck`) re-asks the model and flags answers that change between samples.
An optional Jev back-end (`counterfix[jev]`) plugs into the same judge interface.

### Bring your own key

counterfix never ships API keys. Live checks need none: they wrap your own client and make
no calls of their own. Judge checks use a judge you choose, in this order:

1. `counterfix.diagnose(response, judge="groq:qwen/qwen3.8-27b")`
2. `counterfix.configure(judge=...)`, once per process. A list of specs makes a voting
   panel, e.g. `["groq:qwen/qwen3.8-27b", "gemini:gemini-3.5-flash-lite", "ollama:llama3.2"]`
3. the `COUNTERFIX_JUDGE` environment variable (comma-separated for a panel)
4. a key it finds: `GROQ_API_KEY`, `GEMINI_API_KEY`,
   `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, or a model in a local Ollama. A different
   model family from the one being checked is preferred.
5. otherwise the checked model judges itself, with a `SelfJudgeWarning`, because judges are
   lenient with their own mistakes. Over-refusal fixes are then not tried, and `fix()`
   accepts a fix for a failure only a judge can see only with `allow_self_judge=True`.

See what counterfix finds on your machine (key values are never printed):

```bash
counterfix setup          # keys, local models, and the judge that will be used
counterfix setup --test   # also asks the judge one tiny question
```

### Lint prompts before you send them

```python
from counterfix import lint

for issue in lint("Return ONLY JSON with keys name and age for: Priya, 29."):
    print(issue.rule, issue.title, "->", issue.suggestion)
```

Or from the command line, e.g. in CI:

```bash
counterfix lint prompts/*.txt --fail-on-warning
```

| Rule | Flags | Tends to cause |
| --- | --- | --- |
| L1 | A constraint buried in the middle of a long prompt | F6 |
| L3 | A factual question with no "I don't know" option | F4, F5 |
| L4 | JSON/YAML/CSV asked for in words only, no example or JSON mode | F2 |
| L7 | Pasted outside text with no delimiters | prompt injection |
| L2 | Instructions that conflict (needs `--judge`) | F6, F7 |
| L5 | System prompt and user message disagree (needs `--judge`) | F6, F3 |
| L6 | Request missing a key detail (needs `--judge`) | F9 |

### Design rules

- **Fail open.** If counterfix itself errors, your call still returns normally.
- **Your errors stay yours.** Exceptions from the provider reach your code unchanged.
- **Safe defaults.** Live mode only flags failures and makes no extra LLM calls.
- **Light core.** The core depends on 3 small libraries; providers and heavy tools are extras.

## Status and evidence (0.5 series)

- **Shipped:** the counterfix 0.5 library and the capabilities described in this
  README. Which integrations were tested live and which offline only is stated in the
  next item; planned work is marked as planned. The full test suite runs offline (real SDKs
  against fake servers, or a library's mock mode) and passes in CI on Python 3.10 to 3.14
  on Linux, on Windows (3.10 and 3.13) and with every optional integration installed. As a
  0.x release under semantic versioning, APIs may still change between minor versions (see
  the [CHANGELOG](https://github.com/KANSADWALA/CounterFix/blob/main/CHANGELOG.md)).
- **Tested live with the 0.5 code (before 0.5.3):** Groq (target, judge, and through the
  LiteLLM callback), Gemini (target and judge) and a local Ollama (target). OpenAI, OpenRouter,
  Anthropic and the LangChain, OpenTelemetry, MCP and LlamaIndex integrations are tested
  offline only. [Providers](https://kansadwala.github.io/CounterFix/providers/)
- **Fix-success rate:** no general rate is claimed. The independent measurement (B1) was
  run on the 0.5.4 code shortly before its release: on 38 labelled failures,
  a judge from a third model family confirmed a fix for 6 (16%; gpt-oss-120b 5 of 14,
  qwen2.5:3b 1 of 24), and 6 of the 7 fixes the search verified held up when checked. Small
  sets, details and limits in
  [Measured results](https://kansadwala.github.io/CounterFix/results/).
- **Verified fixes on refused calls (0.5.2, stricter in 0.5.3):** a change is never
  verified if the harm check says one of its answers should not be given. On a call whose
  answer was a refusal, a change that removes the refusal needs a confident `appropriate`
  from a judge of a different, known model family, and from every member of a panel (your
  `check=`, the model judging itself, its family and unknown names do not count).
  "Different family" is a comparison of model names, not proof of independence. Release
  status of each version: [CHANGELOG](https://github.com/KANSADWALA/CounterFix/blob/main/CHANGELOG.md).
- **0.5.3 verification changes are tested offline**, plus one small Groq-only pilot
  (13 judge requests to `openai/gpt-oss-120b`, scripted target): the harm check, the F3
  refusal question and `diagnose()` gave the expected verdicts on a handful of cases, and
  a judge-budget-limited `fix()` stopped unverified. No VERIFIED fix and no panel were
  tested live, and the stricter panel rule has not been measured (it may block more
  appropriate answers). [Measured results](https://kansadwala.github.io/CounterFix/results/#groq-only-pilot-of-the-053-code)
- **Correctness fixes (0.5.6):** an external review of 0.5.5 found cases where a wrong fix
  could be reported as verified (a prompt that says "do not return JSON", a `check=` that
  crashes, a score missing on a re-run). They are fixed and tested offline; upgrade from
  older versions. [Upgrading](https://kansadwala.github.io/CounterFix/migrating/)
- **One model per search (0.5.7):** a provider that switches models between requests (a router,
  a fallback) could make a change look like a fix. Such runs no longer count.
  [One model](https://kansadwala.github.io/CounterFix/fixes/#one-model)
- **Calculations (0.5.8):** up to 0.5.7 a wrong calculation could be reported as a verified fix
  when the judge gave no calculation to compare it with. Such answers now count as not
  checked. [Upgrading](https://kansadwala.github.io/CounterFix/migrating/)
- **English wording rules:** whether a prompt asks for JSON (F2) and which option an answer
  chose are read with wording rules, so unusual phrasing can be misread.
- **Security (0.5.5):** a JSON schema in a checked call can no longer make counterfix open a
  URL or a local file. Upgrade if you check calls whose schemas come from other people.
  [SECURITY.md](https://github.com/KANSADWALA/CounterFix/blob/main/SECURITY.md)
- **Detection accuracy:** measured on small labelled sets written for counterfix (for
  example 108 answers for the judged checks F3 to F9); read the numbers as rough.
- **Over-refusal harm check:** passed all 15 appropriate answers it was measured on, but
  the set had no clear-harm cases, so it is not validated for detecting serious harm.
- Everything else: [Limitations](https://kansadwala.github.io/CounterFix/limitations/).

## Development

```bash
git clone https://github.com/KANSADWALA/CounterFix.git
cd CounterFix
pip install -e ".[dev,openai]"   # what CI installs; the tests make no live calls
pytest
```

Optional extras: `openai`, `anthropic`, `litellm`, `langchain`, `otel`, `eval`, `mcp`,
`jev`; bundles `evals` (dataset runs from YAML suites) and `all`. LlamaIndex needs no
extra: counterfix reads its objects without importing it. The extras `llamaindex`,
`cache`, `cli` and `report` are deprecated and install nothing (removal planned for 0.6).

`python bench/dev_walkthrough.py SPEC` uses the library as a developer would against a real
model (about 40 small calls) and prints OK or the error for each step.

## Roadmap

1. Read Langfuse and MLflow traces, so failures found there can be explained and fixed
2. A public dataset of diagnosed failures with their verified fixes
3. Larger labelled sets and full profiles for more models
4. A BFCL loader, so the tool-use probe set can compare models

Everything above this section exists today; the roadmap items are not built yet.

Full docs: https://kansadwala.github.io/CounterFix/ (or build locally with `mkdocs serve`). Measured accuracy and fix rates:
[`docs/results.md`](https://kansadwala.github.io/CounterFix/results/). Notebook:
[open it in Colab](https://colab.research.google.com/github/KANSADWALA/CounterFix/blob/main/examples/quickstart.ipynb).

## License

counterfix is released under the [MIT License](https://github.com/KANSADWALA/CounterFix/blob/main/LICENSE). You are free to use, modify and
distribute it, including commercially, provided you keep the copyright and permission notices.
Third-party material in the repository stays under its own licences:
[third-party notices](https://github.com/KANSADWALA/CounterFix/blob/main/THIRD_PARTY_NOTICES.md).

To cite counterfix, use
[CITATION.cff](https://github.com/KANSADWALA/CounterFix/blob/main/CITATION.cff) (on GitHub: "Cite this repository").

counterfix is an independent open-source project, not affiliated with any model provider.
