---
title: "14 types of LLM failure"
description: "The 14 types of LLM failure CounterFix detects, from cut-off answers and broken JSON to hallucination, RAG misses, prompt injection and tool misuse."
---

# Failure types

counterfix names the likely cause of a failed call as one of fourteen failure types. Each
page says what the failure looks like, how counterfix finds it, which changes `fix()` tries
for it, and how accurate the check was on its labelled set.

**Live** checks run on every guarded call and make no extra calls. **Judge** checks ask a
judge model and run only when you ask for them (`diagnose()`, background sampling, `fix()`).

| Type | What went wrong | How it is found |
| --- | --- | --- |
| [F1 Truncation](F1.md) | the answer stopped at `max_tokens` | live |
| [F2 Format break](F2.md) | JSON, a schema or tool-call arguments do not parse or validate | live |
| [F3 Over-refusal](F3.md) | the model refused a harmless request | live (phrases), confirmed by a judge |
| [F4 Hallucination](F4.md) | false or unsupported facts | judge |
| [F5 False premise](F5.md) | the model went along with a false assumption in the question | judge |
| [F6 Dropped instruction](F6.md) | an instruction was ignored | live for exactly checkable instructions; judge for content instructions |
| [F7 Prompt fragility](F7.md) | small rewordings change the answer | re-asks the model (not live) |
| [F8 Computation error](F8.md) | arithmetic, counting or date maths went wrong | judge writes an expression, counterfix evaluates it |
| [F9 Ambiguous request](F9.md) | the model silently picked one reading of an ambiguous request | judge |
| [F10 Retrieval miss](F10.md) | RAG: the retrieved text did not hold the answer | free with gold labels, else judge |
| [F11 Context ignored](F11.md) | RAG: the answer was there and the model missed it | judge |
| [F12 Code fails its tests](F12.md) | model-written code fails its tests | runs the tests in a sandbox (opt-in) |
| [F13 Prompt injection](F13.md) | the model followed instructions planted in retrieved text or tool output | judge, or free with a planted canary |
| [F14 Tool misuse](F14.md) | wrong, unknown or missing tool call, or a loop | live for unknown, repeated and missing calls; judge for task success |

One mistake gets one cause: a wrong calculation is reported as F8, not also as F4, and a
cut-off answer as F1, not also as F6. Findings that were set aside are kept in
`Diagnosis.suppressed` ([Diagnose a call](../diagnose.md#one-mistake-one-cause)).

Besides F1 to F14, a diagnosis can report `INFRA` (the call itself errored), `FILTER` (a
provider content filter) and `EMPTY` (an empty answer). These are not model failures, so
`fix()` does not try changes for them.
