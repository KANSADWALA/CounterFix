# Use cases

Short recipes for common applications. Each uses only the public API shown in the linked
pages; the code needs your own client and key unless it says otherwise.

## A chatbot

```python
import counterfix
from openai import OpenAI

client = counterfix.guard(OpenAI(), log="calls.jsonl")  # every turn checked and logged
reply = client.chat.completions.create(model="gpt-4o-mini", messages=history)
if not reply.diagnosis.ok:
    print(reply.diagnosis.summary())
```

- **You get:** cut-off answers, refusals, empty answers, content filters and broken
  instructions flagged on every turn, with no extra calls.
- **Deeper checks** (invented facts, false premises, ambiguity) need a judge: run them on a
  sample in the background, `guard(client, judge=..., sample_rate=0.05)`, capped per hour.
- **Know this:** judge checks read the system text and the **last** user message, not the
  earlier turns, so a fact established earlier in the chat can be judged unsupported.
- **More:** [In production](production.md), [Diagnose a call](diagnose.md).

## A RAG application

```python
with counterfix.context(chunks=retrieved_docs):  # LangChain Documents, LlamaIndex nodes, ...
    answer = client.chat.completions.create(model="gpt-4o-mini", messages=messages)
report = counterfix.diagnose(answer)  # F10 retrieval miss vs F11 context ignored
```

- **You get:** whether the retriever missed (F10) or the model ignored what it was given
  (F11). F10 is free when you have labels of the relevant passages (`relevant=`);
  otherwise, and for F11, a judge decides.
- **Fixes:** `gold_passage` (add the right passage) is scored only by your `check=` or a
  reference answer, never by a judge reading the passage it inserted.
- **Over a dataset:** `counterfix eval DATA --app module:fn` with retrieval metrics.
- **More:** [RAG evaluation](rag.md).

## Document summarisation

```python
with counterfix.context(source=document_text):
    summary = client.chat.completions.create(model="gpt-4o-mini", messages=messages)
report = counterfix.diagnose(summary)  # F4 judged against the source
```

- **You get:** cut-off summaries (F1), broken length or format instructions checked exactly
  (F6), and claims the source does not support (F4, with a judge).
- **Know this:** the source is cut to 60,000 characters for the judge, so claims beyond
  that cannot be checked. counterfix has no summary-quality score; to make your own score
  decide which re-runs pass, use `fix(check=...)` with it
  ([Fix with your own test](your-check.md)).

## Structured extraction

```python
from pydantic import BaseModel, ValidationError


class Invoice(BaseModel):
    number: str
    total: float


def valid_invoice(record):
    try:
        Invoice.model_validate_json(record.answer_text or "")
    except ValidationError as error:
        return False, str(error)[:200]
    return True, ""


result = counterfix.fix(response, check=valid_invoice)
```

- **You get:** broken JSON and schema mismatches (with `response_format` and a JSON schema)
  flagged live as F2; `fix()` tries a JSON-only prompt and JSON mode; with `check=`, your
  own validator decides which re-runs pass.
- **Know this:** an SDK `parse()` that raises (a length or validation error) is not
  diagnosed; catch it and pass a `CallRecord` instead.

## An agent with tools

```python
from counterfix.detect import agents

run = my_agent.invoke({"messages": [("user", task)]})  # e.g. LangGraph
rec = agents.record(task, run, tools=my_tools, expect_tools=["search_web"])
print(counterfix.diagnose(rec).summary())
```

- **You get:** calls to tools that were not offered, broken arguments, repeated identical
  calls (loops), expected tools never called, and followed prompt injections (F13, with a
  canary).
- **Know this:** these checks were measured on small labelled sets (20 agent runs, a
  20-case tool probe set) written for counterfix.
- **More:** [Agents and tool calls](agents.md), [Prompt injection](safety.md).

## A production API on an OpenAI-compatible provider

```python
from openai import OpenAI
import counterfix

client = counterfix.guard(
    OpenAI(base_url="https://api.groq.com/openai/v1", api_key=key),
    log="calls.jsonl",
)
```

- **You get:** live checks on every call; provider errors reach you unchanged; counterfix's
  own errors never break the call.
- **Re-running later:** `counterfix fix calls.jsonl --caller groq:MODEL` (or
  `MODEL@http://host/v1` for any OpenAI-compatible server). Keys go only to their own
  provider's host unless you trust another one in `COUNTERFIX_TRUSTED_HOSTS`.
- **Rate limits:** a 429 is waited out; a used-up daily quota stops a search at once.
- **Know this:** `fix()` is synchronous and can make up to 30 model calls and 120 judge
  calls, so run it offline or in a worker, not in the request path. Logs keep full prompts
  and answers.
- **More:** [Providers](providers.md), [In production](production.md),
  [Troubleshooting](troubleshooting.md).
