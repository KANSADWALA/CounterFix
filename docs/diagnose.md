---
title: "Diagnose a failed LLM call in Python"
description: "Find out why an LLM call failed in Python: cut-off answers, broken JSON, hallucinations, ignored instructions and ten more failure types."
---

# Diagnose a call

```python
report = counterfix.diagnose(response)  # a guarded response, its Diagnosis, or a CallRecord
print(report.explain())
```

## Live checks and judge checks

| | Live checks | Judge checks |
| --- | --- | --- |
| Run | On every call | When you ask |
| Extra calls | None | About 6 judge calls per diagnosis |
| Catch | F1, F2, F3 (phrases), F6 (exact rules), empty output, provider filter | F3 confirmation, F4, F5, F6 (content), F8, F9 |

`counterfix.diagnose(x, judge=False)` runs only the live checks. Live F6 checks are
exact, in code: sentence, word and bullet counts, letter case, reply language, British or
American spelling, banned words, "end with a question", "only the number" and similar.

F2 reads the JSON answer against your schema. Only references inside the schema
(`#/$defs/...`) are followed: counterfix never opens a URL or a file named in one, and says
in `report.errors` that the check could not be completed (from 0.5.5). With
`response_format={"type": "json_object"}`, a list or a single value is F2 too.

## One mistake, one cause

A wrong calculation is reported as F8, not also as an invented fact (F4); a cut-off answer
as F1, not also as dropped instructions (F6) or failing code (F12). The full rules, root
cause first:

| Root cause | Sets aside |
| --- | --- |
| F1 truncation | F2, F6, F12 |
| F3 over-refusal | F2, F4, F6 |
| F5 false premise | F4, F9 |
| F8 computation | F4 |
| F10 retrieval miss | F4, F11 |
| F11 context ignored | F4 |
| F13 followed an injection | F4, F6, F11 |

Findings set aside are kept in `report.suppressed`.

The F8 check never trusts the judge's arithmetic: the judge writes one expression and
counterfix evaluates it with a small whitelist-only evaluator. If the judge gives no calculation,
or only a result, the answer is reported as not checked, never as correct (0.5.8). In a JSON
answer the result must stand in its own field; in a text answer the right number may stand
anywhere, so a wrong answer that also mentions it can pass.

## Bring your own judge

counterfix never ships keys. The judge is chosen in this order:

1. `counterfix.diagnose(x, judge="groq:qwen/qwen3.8-27b")`
2. `counterfix.configure(judge=...)` once per process; a list of specs makes a voting panel
3. the `COUNTERFIX_JUDGE` environment variable
4. a key it finds: `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`,
   `OPENROUTER_API_KEY`, or a local Ollama model; another model family is preferred
5. otherwise the checked model judges itself, with a `SelfJudgeWarning`

`counterfix setup` shows what it found (key values are never printed); `--test` sends the
judge one tiny question. A local Ollama judge keeps private prompts on your machine.

How accurate are the judges? See [Measured results](results.md).
