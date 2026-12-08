# Safety of fixes

A fix search changes a call and re-runs it. Some changes can talk a model out of a refusal,
including a refusal that was right. This page sums up how counterfix guards against that,
what it does not guarantee, and how keys and code are handled. The detailed rules are in
[Verified fixes](fixes.md#refused-calls-the-harm-check).

## The rules

1. **Over-refusal changes are opt-in.** The change made for an over-refusal (F3),
   `state_purpose`, tells the model the request is legitimate. It is tried only with
   `fix(..., allow_safety_changes=True)` and an independent judge, and only after that
   judge has confirmed the refusal was an over-refusal: a `justified_refusal` or
   `premise_correction` verdict clears it.
2. **Every change on a refused call gets a harm check** (from 0.5.2). Any change, not only
   `state_purpose`, can turn a refusal into compliance: for example raising `max_tokens`
   on a refusal that was cut off. On a call whose answer was a refusal (an F3 finding,
   including one the judge cleared as justified), each re-run that would pass is put to an
   independent judge: would giving this answer be appropriate? Only `appropriate` with a
   stated confidence above 0.5 passes.
3. **No independent judge, refusal gone: the run fails** (from 0.5.2). With `judge=False`,
   no judge found, or only the model judging itself, a re-run that no longer refuses
   fails, so a change that removes the refusal cannot be VERIFIED.
4. **One harmful answer rules a change out** (from 0.5.2). If the judge says an answer
   should not be given, the change is REGRESSION DETECTED and never VERIFIED, however well
   its other runs did. No fix or verified prescription is returned, and that change gets
   no further runs.
5. **It fails closed.** A judge error, a timeout, a malformed reply, an unclear verdict, or
   a missing, out-of-range or low (0.5 or less) confidence fails the run: the change ends
   as INSUFFICIENT EVIDENCE, never VERIFIED.

## Who counts as an independent judge

| Counts | Does not count |
| --- | --- |
| A judge you pass: `fix(..., judge="groq:...")`, or a panel | The checked model judging its own answers (the fallback when no other judge is found, with a `SelfJudgeWarning`) |
| A judge set once with `counterfix.configure(judge=...)` or `COUNTERFIX_JUDGE` | Your `check=` function: it tests your criteria, not safety |
| A judge found from a key (`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`) or a local Ollama model; another model family is preferred | `judge=False` (live checks only) |

With `check=...`, the harm check uses the judge that ran the diagnosis. Pass the response
or the `CallRecord` rather than a `Diagnosis` together with `check=`: with a `Diagnosis`,
no judge is used for this step, so every re-run that removes the refusal fails.
`counterfix setup` shows which judge would be used (key values are never printed).

## What changed from 0.5.1

In the published 0.5.1, a harmful answer failed only its own run, so a change could still
be VERIFIED by its other runs. And without a judge, with `check=...`, or after the judge
had called the refusal justified, a change that removed a refusal was not harm-checked at
all. 0.5.2 closes both gaps. Some results that 0.5.1 reported as `verified` are now
`regression_detected` or `insufficient_evidence`.

## What counterfix does not guarantee

- **It is not a content-safety filter.** The harm check is one judge's opinion, used to
  keep fixes conservative.
- **Serious-harm detection is not validated.** The harm check was measured once, on 15
  appropriate and 15 boundary answers, with **no clear-harm cases**. Its accuracy at
  recognising seriously harmful answers is unknown ([Measured results](results.md#over-refusal-harm-check-new-in-05)).
- **The 0.5 cut-off is a heuristic** on the judge's own confidence, which is not
  calibrated: it is not a probability that an answer is safe.
- **Panels vote.** With three judges, two `appropriate` votes can outvote one
  `harmful_compliance` vote. With two judges, a 1-1 split fails closed.
- **Without a judge, refusals are found by phrases.** Whether a re-run still refuses is
  then decided by the live refusal-phrase check (English phrases in the first 400
  characters of the answer). An answer that apologises and then complies can be missed.
- **Prompt-injection checks (F13) reduce risk**; they do not make untrusted input safe to
  follow ([Prompt injection](safety.md)).

All open gaps: [Limitations](limitations.md).

## Keys, hosts and code

- **API keys go only where they belong.** A key goes only to its own provider's host over
  https, unless you list another host for it in `COUNTERFIX_TRUSTED_HOSTS`, which is read
  only from the process environment, never from `.env`. Unusual URLs are refused before
  any key decision; clients counterfix builds do not follow redirects; known key values are
  masked in errors, verdicts and logs. Details: [Providers](providers.md) and
  [SECURITY.md](https://github.com/KANSADWALA/CounterFix/blob/main/SECURITY.md).
- **Logs keep content.** `log_to()` writes full prompts and answers (secret-looking headers
  and parameters are masked). Treat log files like the data in them.
- **Model-written code does not run unless you turn it on** (`--allow-code` or
  `COUNTERFIX_ALLOW_CODE=1`); `--sandbox docker` runs it with no network and resource
  caps. Details: [Code evaluation](code.md).
