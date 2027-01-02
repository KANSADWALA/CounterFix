---
title: "LLM debugging library for Python"
description: "CounterFix is an open-source Python library for LLM debugging. It finds why a call failed and tests whether a fix really beats a plain retry."
---

# CounterFix: LLM debugging for Python

**Find out why an LLM call failed, and whether a fix really beats a plain retry.**

[Install and first run](getting-started.md){ .md-button .md-button--primary }
[Try the live demo](https://huggingface.co/spaces/ShubhamKansadwala/counterfix){ .md-button }
[How it works](concepts.md){ .md-button }
[Try it in Colab](https://colab.research.google.com/github/KANSADWALA/CounterFix/blob/main/examples/quickstart.ipynb){ .md-button }

!!! note "Which version these pages describe"
    These pages follow the `main` branch and describe counterfix 0.5.7, released
    2027-01-02 ([counterfix on PyPI](https://pypi.org/project/counterfix/)). Behaviour
    marked **from 0.5.2** or a later version is not in earlier ones.
    `counterfix --version` shows the version you have.

## What it is

counterfix is a Python library for developers who call large language models. It wraps
your existing client, names the likely cause when a call fails (one of fourteen failure
types, F1 to F14), and tests whether a targeted change to the call actually helps.

## The problem it solves

LLM calls fail in ways ordinary error handling does not see: an answer cut off at the
token limit, JSON that does not parse, a refusal of a harmless request, an invented fact,
an instruction quietly dropped. The usual reaction is to retry or to tweak the prompt.
But model output varies from run to run, so a retry can succeed with no change at all,
and a tweak that "worked once" may have been luck.

## How it differs from a retry

| | Ordinary retry | counterfix |
| --- | --- | --- |
| Question asked | Did the next attempt succeed? | Did a change make this call pass more often than the same call re-run unchanged? |
| Baseline | none | the **plain retry**: the same call, unchanged, re-run (up to 6 times by default) |
| What changes | nothing, or a guess | one targeted change at a time, chosen from the diagnosed cause |
| Evidence | one success | pass counts for both, compared with a one-sided Fisher exact test, corrected for the number of changes tried |
| Result | "it worked" | a status: **VERIFIED**, or a status that says why not |

![How counterfix tests a fix: a failed call is diagnosed, one change is picked, the call is re-run unchanged and with the change, the pass counts are compared, and a status is reported.](assets/workflow.svg){ .cf-diagram }

"Verified" is statistical evidence for **this call on this model**, not a proof and not a
guarantee for other prompts or models. [How it works](concepts.md) explains each step.

## Get started

```bash
pip install counterfix
```

Python 3.10 or newer. The core has 3 small dependencies and needs no API key. Add
`"counterfix[openai]"` or `"counterfix[anthropic]"` only if that SDK is not in your project
yet. counterfix is independent and not affiliated with any model provider.

**A first check, offline, with no key:**

```python
import counterfix
from counterfix import CallRecord, Message

question = "Answer in exactly one word: sky colour?"
record = CallRecord(
    messages=[Message(role="user", content=question)],
    response_text="The sky is usually blue on a clear day.",
)
print(counterfix.diagnose(record, judge=False).explain())
```

```text
F6 Dropped instruction (90%)
  why: instructions not met: exactly 1 word (has 9); a one-word answer (has 9 words)
  try: Repeat the broken instructions at the end of the prompt as a short checklist. Models count words and sentences poorly: for hard limits, check the reply in code and ask again when it fails
```

**With your own client** (needs your provider key; the model is re-run, so this costs
calls):

```python
from openai import OpenAI
import counterfix

# 1. Wrap your client: same API as before.
client = counterfix.guard(OpenAI())
messages = [{"role": "user", "content": "List the planets, one per line."}]
response = client.chat.completions.create(model="gpt-4o-mini", messages=messages, max_tokens=20)

# 2. Live checks ran on the call, with no extra calls.
print(response.diagnosis.summary())

# 3. Test changes against a plain retry (this re-runs the call).
result = counterfix.fix(response)
print(result.explain())
```

[Install and first run](getting-started.md) walks through each step and shows real output.

## Where to go next

<div class="grid cards" markdown>

-   **[How it works](concepts.md)**

    ---

    Diagnosis, the plain retry, candidate changes, verification, judges and your own
    check, and what each one is for.

-   **[Reading a fix result](statuses.md)**

    ---

    What VERIFIED, NOT FIXED, REGRESSION DETECTED, INSUFFICIENT EVIDENCE and the other
    outcomes mean, and what to do next.

-   **[Use cases](use-cases.md)**

    ---

    Chatbots, RAG, summarisation, structured extraction, agents and OpenAI-compatible
    providers.

-   **[Safety of fixes](safety-overview.md)**

    ---

    Refusals, harmful answers, which judges can decide, and what counterfix does not
    guarantee.

-   **[Python API](api.md)**

    ---

    `guard()`, `diagnose()`, `fix()`, `Diagnosis`, `FixResult`, `Config` and the judge
    settings.

-   **[Command line](cli.md)**

    ---

    `counterfix diagnose`, `fix`, `eval`, `lint`, `setup` and the rest, with exit codes
    for CI.

</div>

## What it does not do

- It does not prove that a fix works in general. A VERIFIED change beat the plain retry
  on the tested call and model; test it on your other prompts too
  ([Prompt regression tests](testing.md)).
- No general fix-success rate is claimed. The independent measurement, run on the 0.5.4
  code shortly before its release, is small: a judge from a third model family confirmed a fix for 6
  of 38 labelled failures ([details](results.md#independent-measurement-of-fix-success-b1-development-code-2026-12-25)).
- Judged checks are only as good as the judge, and were measured on small labelled sets
  ([Measured results](results.md)).
- The harm check that guards changes to refused calls is not validated for detecting
  serious harm: it was measured with no clear-harm cases.
- The remaining limits of the verdict are listed in [Limitations](limitations.md).

## What has been tested

Live with the 0.5 code before 0.5.3: Groq (target, judge, and through the LiteLLM
callback), Gemini (target and judge) and a local Ollama (target). For 0.5.3 itself, one
small Groq-only judge pilot with a scripted target
([details](results.md#groq-only-pilot-of-the-053-code)). The 0.5.6 fixes were tested
offline only; the 0.5.7 model-name rule also in 14 live calls each to Gemini and Ollama. The other providers and integrations are
tested offline only (real SDKs against fake servers, or a library's mock mode). The
independent measurement of fix success, run on the 0.5.4 code shortly before its release,
covers 38 labelled failures and two models, so no general rate is claimed; it is in
[Measured results](results.md#independent-measurement-of-fix-success-b1-development-code-2026-12-25). See [Providers](providers.md),
[Measured results](results.md) and [Limitations](limitations.md).

It plugs into OpenAI-compatible clients (OpenAI, Groq, Gemini, OpenRouter, Ollama; other
compatible servers such as vLLM are expected to work but are untested), the Anthropic
SDK, LiteLLM, LangChain, OpenTelemetry GenAI spans, or any function via a decorator. See
[Plug it in](plugs.md).

## Beyond single calls

The same checks run over a dataset (`pip install "counterfix[evals]"`):
[evaluate a dataset](evals.md) or your own app, [RAG](rag.md) (retriever or model at
fault), [code](code.md) (sandboxed tests, pass@k), [prompt injection](safety.md) and
[agents](agents.md) (tool choice, loops, task success), with two [probe sets](benchmarks.md)
(prompt injection and tool use) and [speed and cost](speed.md) reports. counterfix reads
DeepEval, Ragas and Promptfoo results files too, and works out why each failed case
failed ([How](eval-tools.md)).
