---
title: "Install CounterFix and debug a first LLM call"
description: "Install CounterFix with pip and run a first LLM failure diagnosis in Python, with no API key. Then wrap your client and test a fix."
---

# Install and first run

This page takes you from `pip install` to a first diagnosis, a first fix search and the
command line. Each example says whether it needs an API key and whether it runs offline.

To try it without installing anything, [open the notebook in Colab](https://colab.research.google.com/github/KANSADWALA/CounterFix/blob/main/examples/quickstart.ipynb): it shows a diagnosis, a verified fix
and a lucky retry with no key, then the same on a real model if you add one.

| Example | Needs a key | Runs offline | Makes model calls |
| --- | --- | --- | --- |
| [First diagnosis](#first-diagnosis-no-key) | no | yes | no |
| [Wrap your client](#wrap-your-client) | your provider's | no | your own call only |
| [A deeper look with a judge](#a-deeper-look-with-a-judge) | a judge (key or local Ollama) | with Ollama | judge calls |
| [First fix search](#first-fix-search) | your provider's | no | re-runs of your call, judge calls |
| [Command line](#command-line) | no (for `diagnose` without `--judge`) | yes | no |

## Install

```bash
pip install counterfix
```

- **Python:** 3.10 or newer (tested on 3.10 to 3.14).
- **Core dependencies:** pydantic, jsonschema and json-repair. No API key is needed
  to install or to run the live checks.
- **Optional extras**, only if your project does not have the SDK yet:

| Extra | Adds |
| --- | --- |
| `counterfix[openai]` | the OpenAI SDK (also used for Groq, Gemini, OpenRouter, Ollama and other OpenAI-compatible servers) |
| `counterfix[anthropic]` | the Anthropic SDK |
| `counterfix[litellm]`, `counterfix[langchain]` | the LiteLLM and LangChain callbacks |
| `counterfix[otel]` | the OpenTelemetry SDK |
| `counterfix[mcp]` | the MCP server |
| `counterfix[evals]` | YAML suites for `counterfix eval` |
| `counterfix[all]` | all of the above |

The extras `llamaindex`, `cache`, `cli` and `report` install nothing since 0.5 and will be
removed in 0.6.

See what counterfix finds on your machine (which keys, which judge; key values are never
printed):

```bash
counterfix setup
```

## First diagnosis (no key)

A `CallRecord` is one call: what was asked and what came back. `guard()` builds these for
you; here one is written by hand so the example runs offline.

```python
import counterfix
from counterfix import CallRecord, Message

question = "Answer in exactly one word: sky colour?"
record = CallRecord(
    messages=[Message(role="user", content=question)],
    response_text="The sky is usually blue on a clear day.",
)
report = counterfix.diagnose(record, judge=False)  # live checks only: no calls
print(report.explain())
```

Output:

```text
F6 Dropped instruction (90%)
  why: instructions not met: exactly 1 word (has 9); a one-word answer (has 9 words)
  try: Repeat the broken instructions at the end of the prompt as a short checklist. Models count words and sentences poorly: for hard limits, check the reply in code and ask again when it fails
```

The percentage is a fixed confidence set for each check, not a calibrated probability.
`report.findings` holds the same information as objects; `report.ok` is `True` when
nothing was found. More offline examples: `examples/quickstart.py` in the repository.

## Wrap your client

```python
from openai import OpenAI
import counterfix

client = counterfix.guard(OpenAI())  # same API as before
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "List the planets, one per line."}],
    max_tokens=20,
)
print(response.diagnosis.summary())
```

Every call now gets the live checks (truncation, broken JSON or schema, refusals, empty
answers, content filters, exactly checkable instructions, tool-call problems). They make
no extra LLM calls. Your code does not change, provider errors reach you unchanged, and an
internal counterfix error never breaks your call. A clean call prints a line such as
`no failure found by 5 checks`; the number depends on the call.

Other clients: [Plug it in](plugs.md) (Anthropic, the Responses API, streams, LiteLLM,
LangChain, any function).

## A deeper look with a judge

Some failures need meaning to spot: invented facts, false premises, content instructions,
ambiguity, wrong arithmetic. `diagnose()` adds checks that ask a judge model:

```python
report = counterfix.diagnose(response)  # live checks plus judge checks
print(report.explain())  # names the judge it used
```

The judge comes from what you provide, in this order: `diagnose(..., judge="groq:...")`,
`counterfix.configure(judge=...)`, the `COUNTERFIX_JUDGE` variable, a key it finds
(`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`) or a local
Ollama model. Otherwise the checked model judges itself, with a `SelfJudgeWarning`.
Details: [Diagnose a call](diagnose.md#bring-your-own-judge).

## First fix search

```python
result = counterfix.fix(response)
print(result.explain())
```

`fix()` re-runs your call: first unchanged (the plain retry), then with one change at a
time. It makes at most 30 model calls (`max_runs`) and at most 120 judge calls
(`max_judge_calls`, by default 4 × `max_runs`) per search, and stops early once the
outcome cannot change.

The output below comes from an **offline run with a scripted model** that finishes its
answer once it is given more tokens. With a real model the counts, the p-value and the
change that wins vary.

```text
found: F1 Truncation (95%)
plain retry: passed 0/6
tried raise_max_tokens: passed 5/5 vs retry 0/6, p=0.002 -> VERIFIED
fix: Raise max_tokens
  change: {'max_tokens': 256}
status: VERIFIED
11 re-run(s); stopped at the first verified fix
```

Read it as: the unchanged call passed 0 of 6 times; with `max_tokens` raised it passed 5
of 5; the one-sided Fisher exact test gives p = 0.002, below the level the search needed,
so the change is VERIFIED **for this call on this model**. Use it with
`result.fix.changed` (parameters) and `result.fix.messages` (a changed prompt, when the
prompt changed). Every other outcome: [Reading a fix result](statuses.md).

To decide what "passing" means yourself, pass your own test:
`counterfix.fix(response, check=my_check)`. See [Fix with your own test](your-check.md).
Your check is not a safety judge: on a call whose answer was a refusal, a change that
removes the refusal also needs a judge of a different, known model family (from 0.5.2;
the family rule from 0.5.3;
[Safety of fixes](safety-overview.md)).

## Command line

Log your calls, then check the log:

```python
client = counterfix.guard(OpenAI(), log="calls.jsonl")  # appends every call
```

```bash
counterfix diagnose calls.jsonl
```

Output for a log with two failed calls (run offline):

```text
2 call(s) checked, 2 with a failure.
  F1 Truncation                            1
  F6 Dropped instruction                   1

- Write a detailed essay on monsoons. [gpt-4o-mini]
    F1 Truncation (95%)
      why: the answer stopped at the max_tokens limit (64)
      try: Raise max_tokens, or ask for a shorter answer

- Answer in exactly one word: sky colour? [gpt-4o-mini]
    F6 Dropped instruction (90%)
      why: instructions not met: exactly 1 word (has 9); a one-word answer (has 9 words)
      try: Repeat the broken instructions at the end of the prompt as a short checklist. Models count words and sentences poorly: for hard limits, check the reply in code and ask again when it fails
```

`counterfix diagnose calls.jsonl --fail-on-failure` exits with code 1 when any call
failed, for CI. `counterfix fix calls.jsonl --caller groq:...` searches fixes for the
failed calls (it re-runs them, so it needs the provider's key). All commands:
[Command line](cli.md).

## Next

- [How it works](concepts.md): what is compared, and why the plain retry matters.
- [Use cases](use-cases.md): chatbots, RAG, summarisation, extraction, agents, providers.
- [In production](production.md): logs, reports, sampled judge checks with a cost cap.
- [Limitations](limitations.md): what has and has not been measured.
