# counterfix

**Find out why an LLM call failed, and whether a fix really beats a plain retry.**

An ordinary retry tells you that the next attempt succeeded. Because LLM output varies
between runs, that attempt might have succeeded with no change at all. counterfix asks a
different question: did a change make the call pass more often than the same call re-run
unchanged?

It names the likely cause of a failed call (one of fourteen failure types, F1 to F14),
then tests fixes. It changes one thing at a time, re-runs the unchanged call and each
changed call, and reports a change as verified only when a one-sided Fisher exact test
shows that it passed more often than the unchanged retry. When no change clears that bar,
it says so, gives each change it tried a status, and lists what to try next.

counterfix complements your evaluation and tracing tools rather than replacing them:
DeepEval, Ragas and Promptfoo tell you which cases fail and how often; counterfix reads
their results files and works out why each one failed. [How](eval-tools.md)

```bash
pip install counterfix
```

Add `"counterfix[openai]"` or `"counterfix[anthropic]"` only if that SDK is not in your
project yet. counterfix is independent and not affiliated with any model provider.

## Three steps

**1. Wrap your client.** Every call gets deterministic live checks with no extra LLM
calls; your code does not change.

```python
from openai import OpenAI
import counterfix

client = counterfix.guard(OpenAI())
response = client.chat.completions.create(model="gpt-4o-mini", messages=[...])
print(response.diagnosis.summary())
```

**2. Ask for the deeper look** when something seems off. A judge model from a key or
local model you provide (Groq, Gemini, OpenAI, OpenRouter or a local Ollama model are
found automatically) checks for invented facts, false premises and more.

```python
report = counterfix.diagnose(response)
print(report.explain())
```

**3. Test fixes against an unchanged retry.**

```python
result = counterfix.fix(response)
print(result.explain())  # each change tried, its passes against the retry, and its status
```

## What "verified" means

- The unchanged call is re-run first (up to 6 times by default), then each changed call up to
  as many times, stopping early once more runs cannot change the verdict. A run passes
  only if none of the call's failures remains and no new one appears, or, if you pass
  your own test (`fix(check=...)`), when it passes.
- A change is verified only if a one-sided Fisher exact test finds that it passed more
  often than the unchanged retry, at a level corrected for the number of changes the
  search may try.
- Otherwise each change gets a status: `partially_improved_not_verified`,
  `insufficient_evidence`, `regression_detected` or `not_fixed`.
- "Verified" is statistical evidence for this call on this model, not a proof and not a
  guarantee for other prompts or models. [Details](fixes.md#what-verified-means)

## What it is built for

- **Engineers shipping LLM features**: one line to add, nothing to run or host.
- **Low cost**: live checks make no extra calls; judge checks and fix searches run only
  when you ask, on a sample of traffic, or under an hourly cap; one budget caps the calls
  of every fix search.
- **Claims you can check**: every change tried shows its pass count against the retry,
  the p-value and its status.
- **Your data stays yours**: no telemetry; the judge can be a local Ollama model.

It plugs into OpenAI-compatible clients (OpenAI, Groq, Gemini, OpenRouter, Ollama; other
compatible servers such as vLLM are expected to work but are untested), the Anthropic
SDK, LiteLLM, LangChain, OpenTelemetry GenAI spans, or any function via a decorator. See
[Plug it in](plugs.md).

## What has been tested

Live with the 0.5 code: Groq (target, judge, and through the LiteLLM callback), Gemini
(target and judge) and a local Ollama (target). The other providers and integrations are
tested offline only (real SDKs against fake servers, or a library's mock mode). No
independent measurement of fix success has been run for 0.5.0 (the planned B1 run has not
been done), so no fix-success rate is claimed. See [Providers](providers.md),
[Measured results](results.md) and [Limitations](limitations.md).

## Beyond single calls

The same checks run over a dataset (`pip install "counterfix[evals]"`):
[evaluate a dataset](evals.md) or your own app, [RAG](rag.md) (retriever or model at
fault), [code](code.md) (sandboxed tests, pass@k), [prompt injection](safety.md) and
[agents](agents.md) (tool choice, loops, task success), with two [probe sets](benchmarks.md)
for injection and tool use. Every miss gets a likely cause, and a fix search when you ask
for one.
