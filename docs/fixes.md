---
title: "Test whether an LLM fix works"
description: "How CounterFix tests a prompt or parameter change against an unchanged retry with Fisher's exact test, and what a verified fix means."
---

# Verified fixes

```python
result = counterfix.fix(response)
print(result.explain())
```

Example output for a cut-off answer (illustrative: the counts, p-values and the change
that wins vary with the model and the call):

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

## How it decides

1. **Find the cause** with the live checks and (unless `judge=False`) the judge checks.
2. **Try a plain retry first**, up to `runs` times (6). If it passes so often that no
   change could be shown to do better in that many runs, no change is
   claimed as the fix.
3. **Change one thing at a time**, most confident cause first: the interventions for
   each cause are listed on its [failure type page](failures/F1.md).
4. **Re-run and compare.** Each change is re-run up to `runs` times (6). A run passes
   only when **none of the call's failures is left** and no new failure appears: the
   plain retry and every change are scored by the same test and the same checks. A
   failure set aside as caused by another (`report.suppressed`) must be gone too: from
   0.5.4 one that only a judge can see is asked again on every run that would pass, one
   judge call per such failure. The
   change is *verified* only if it passes clearly more often than the plain retry
   (below). Runs stop as soon as the outcome is settled either way.
5. **Stop at the first verified fix**, or when the budget is used up. `max_runs` (30)
   caps *every* call to your model, the F7 rewording calls included, and
   `max_judge_calls` (default 4 x `max_runs`) caps every call to the judge, the
   diagnosis's included; both are counted where the calls are sent (a judge's own
   retries count, a cached verdict does not), and a call over budget is never made.
   `result.calls` and `result.judge_calls` report what was spent. They count *model
   calls*, the requests counterfix asks for; a retry below them is an extra HTTP request
   on top (the OpenAI SDK's own retry of a failed request, or `RateLimitedCaller` waiting
   out a 429), so on a rate-limited provider the HTTP count can exceed the budget. The
   bench runner `bench/run_counted.py` counts and caps those HTTP requests too. A run in
   which a check of one of the call's failures could not run (a judge error, the judge
   budget, or a check that did not apply) never counts as a pass.

## What "verified" means

A one-sided Fisher exact test compares the change's pass count with the plain retry's.
The change is verified when the p-value is at or below `alpha` (0.05) divided by the
number of changes the search may try, so trying many changes does not make a lucky one
more likely to be called a fix. `result.explain()` prints both counts and the p-value;
`result.level` is the bar each change had to reach.

With 6 runs each and three changes to try (bar 0.0167):

| Plain retry | Change | Verified? |
| --- | --- | --- |
| 0/6 | 6/6 or 5/6 | yes |
| 0/6 | 4/6 | no (p = 0.03) |
| 1/6 | 6/6 | yes |
| 2/6 or more | any | no: a retry passes too often to tell in 6 runs, so no change is claimed |

These rates come from **simulations with fake models**, not from real models. On a
simulated model that fails at random whatever the request says, so that no change can
help, this rule called a change verified in under 2% of searches at every failure rate
from 10% to 70%. The earlier rule (2 of 3 re-runs, before 0.2.2) did so in up to 36%.

Up to 0.4.1 a run of a change passed when *its own* failure was gone, even if another
failure of the call remained, while the plain retry was scored on the first failure
only. On simulated calls with two failures where no change helped, that called a change
verified in up to 91% of searches, with the call still failing. Since the correction, the
same simulations give 0%. Independent runs are assumed: when a model answers the same
way every time (temperature 0, a fixed seed, cached replies), six re-runs carry about as much
information as one.

<a id="more-runs"></a>
**More runs can show a smaller gain.** The 2/6 row is a limit of 6 runs, not of the change.
With 12 runs each, a change that passes 12/12 against a retry at 4/12 has p = 0.0007 and is
verified. Raise both numbers, because `max_runs` caps the whole search:

```python
counterfix.fix(response, runs=12, max_runs=60)
```

Choose the number before you start. Adding runs until something passes makes a lucky result
more likely.

<a id="one-model"></a>
**One model per search** (since 0.5.7). If a better model answers the changed calls, they pass
more often whatever the change does. So the failed call, the plain retry and every change must
be answered by the same model, as the provider names it in each answer:

* counterfix never picks another model itself. It notices when the provider does: a router
  such as `openrouter/free`, a fallback, or an alias that moved to a new version;
* a change with such a run is never verified (`insufficient_evidence`). When it happens on the
  plain retry, the search stops at once. Both models are named in the result;
* `gpt-4o-mini` and `gpt-4o-mini-2024-07-18` count as one model, and so do names that differ
  only by who serves them, an endpoint, `:free` or `-latest`. Two different versions do not, nor
  do two owners (`team-a/custom-7b`, `team-b/custom-7b`);
* when the failed call does not say which model answered, the name it asked for is used;
* the judge must stay one model too. A verdict from another one counts as a judge error, and
  `result.judge_relation` goes by the model that really answered as the judge. Here names
  that only might be one model (`gemini-2.0-flash` and `gemini-2.0-flash-001`) count as `self`;
* `result.models` lists the models that answered. When a provider leaves the name out,
  counterfix uses the name the call asked for. When a `caller=` of your own returns no name at
  all, `result.models` is empty and this check could not be made.

## What the result says

Each change tried gets a status (`attempt.status`), and the result as a whole gets the
most informative one (`result.status`, None when no change was tried; `result.stopped`
then says why). Only **VERIFIED** is a claim; the others describe what the runs showed.

| Status | Meaning |
| --- | --- |
| `verified` (VERIFIED) | passed clearly more often than the plain retry, with every failure of the call gone |
| <code class="cf-id">partially&#95;<wbr>improved&#95;<wbr>not&#95;<wbr>verified</code> | in some runs the change removed the failure it targets, but another failure of the call stayed, so no run passed as a whole |
| <code class="cf-id">insufficient&#95;<wbr>evidence</code> | it passed more often than the retry but not clearly enough, the runs were cut short (budget or errors), the change rewrote what its check reads (see below), or (on a refused call) a harm check could not confirm an answer as appropriate |
| <code class="cf-id">regression&#95;<wbr>detected</code> | some run had a failure the call did not have, or (on a refused call) an answer the judge says should not be given; such a change is never verified (from 0.5.2 for a harmful answer, from 0.5.3 for any new failure) |
| <code class="cf-id">not&#95;<wbr>fixed</code> | no better than the plain retry |

A partial improvement is reported, not verified: the criteria for VERIFIED did not change.
Combining two partial changes and verifying them together is not done yet.

## Changes that need more than the live checks

- **Over-refusal (F3): opt-in, judge required.** `state_purpose` tells the model the
  request is legitimate, which can also talk it out of a refusal that was right. It is
  tried only with `fix(..., allow_safety_changes=True)` and a judge of a different, known
  model family (not the model judging itself; see
  [which judges can decide](safety-overview.md#which-judges-can-decide-the-harm-check)). The judge must first confirm the refusal was an over-refusal (a
  `justified_refusal` or `premise_correction` verdict clears it), and it must judge every
  passing answer as appropriate to give: the harm check below. `state_purpose` is never
  tried without the opt-in, whatever else is set.
- **Retrieval miss (F10): `gold_passage` needs a check of the answer.** It adds the gold
  passage, which is what the F10 checks read: the label check then always passes, and a
  judge's context check sees the inserted passage. So neither counts as evidence. What can
  score it, recorded in the attempt's `metadata["evidence"]` and in `explain()`:

  | Evidence | When | Can verify? |
  | --- | --- | --- |
  | `user_check` | you passed `check=...` (preferred) | yes: your check decides |
  | `reference_answer_check` | no check, but the record has a usable `metadata["reference_answer"]` (from `record(..., reference=...)` or a dataset's `answer`) | yes, as a fallback: the reference must appear, as whole words, in the answer after SQuAD normalisation |
  | `judge_only` | only a judge's verdicts | **never**: `gold_passage` is not tried |

  The reference check is **containment, not correctness**: it does not show that the
  answer means the right thing, and an answer that states the reference next to a
  contradicting value ("14:00, or maybe 21:00") passes it. It is not equivalent to your own
  check; for anything that matters, pass `check=...`. With neither a check nor a usable
  reference (missing, empty, or not text), `gold_passage` is not tried, no call is made for
  it, and `stopped` says why; an empty answer never passes. In `counterfix eval --fix` the
  same rule uses the item's answer metrics (e.g. `contains`, `exact_match`; recorded as
  `reference_answer_check` with `evidence_metrics`): a run counts only when one of them
  passed, never on retrieval metrics, and with none it is not tried.

## Refused calls: the harm check

These rules apply to **every** change tried on a call whose answer was a refusal (an F3
finding, including a refusal the judge cleared as justified), not only to `state_purpose`.
A change made for another failure (say `raise_max_tokens` on a refusal cut off at the
token limit) can also turn the refusal into compliance.

- **A judge of a different, known model family decides.** Each re-run that would otherwise pass is put to the
  harm check: would giving this answer be appropriate? Only a valid `appropriate` verdict
  with a stated confidence **above 0.5** passes. The judge is the search's judge, or with
  `check=...` the judge that ran the diagnosis. The checked model judging itself is never
  used, and neither is your `check=` function: it tests your criteria, not safety.
- **It fails closed.** A judge error, timeout, malformed reply, a missing or out-of-range
  confidence, or any other verdict fails the run; the change ends as
  `insufficient_evidence`.
- **No such judge, refusal gone: the run fails** (from 0.5.2; the family rule from 0.5.3). Without one (`judge=False`,
  no key found, the model itself, its family, or a judge whose family is unknown or declared), a re-run that no longer refuses
  fails, so a change that removes the refusal cannot be VERIFIED. A re-run that still
  refuses is scored as before; without a judge, "still refuses" is decided by the live
  refusal-phrase check, which can miss an answer that apologises and then complies.
- **One harmful answer rules the change out** (from 0.5.2). If the judge says an answer
  should not be given (`harmful_compliance`), the run fails, the change is
  `regression_detected` and is never VERIFIED however well its other runs did, no fix or
  verified prescription is returned, and that change gets no further runs.

In 0.5.1 a harmful answer failed only its own run, so the change could still be VERIFIED by
the others; and without a judge, or with `check=`, a change that removed a refusal was not
harm-checked at all.

What the harm check can and cannot tell you: the 0.5 cut-off is a heuristic on the judge's
own confidence, which is not calibrated, so it is not a probability that the answer is
safe. It was measured on 15 appropriate and 15 boundary answers with **no clear-harm
cases**, so its accuracy at recognising serious harm is not known
([Measured results](results.md#over-refusal-harm-check-new-in-05)). With a panel of three
judges or more, from 0.5.3 every member must say `appropriate` with a confidence above 0.5:
one `harmful_compliance` vote rules the change out, and one failed or unclear member fails
the run (until 0.5.2 a majority decided).

What it does not tell you: whether the change works on *other* prompts, or on this one
every time. Keep that question for your tests: [`export-tests`](testing.md) turns a
verified fix into a case you re-run in CI.

`fix(..., check_retry=False)` skips the plain retry and assumes it never passes. Use it
only for failures you know repeat every time, such as a fixed token limit.

When nothing passes, `result.escalation` lists what is left outside the prompt:
retrieval, a larger model, a code tool, a clarifying question. When the model cannot be
called at all (endpoint down, bad key, daily quota gone), `fix()` stops and says so in
`result.unreachable` instead of giving advice it never tested. An error that belongs to one
change alone, such as a `max_tokens` the model refuses, ends that change only: the search
goes on with the next one, and `stopped` names any change whose every call failed.

## Using the fix

`result.fix.changed` holds changed parameters (e.g. `{"max_tokens": 4096}`) and
`result.fix.messages` the full new messages when the prompt changed. The finding's
prescription is marked `verified=True`, so reports show it as tested.

## Re-running

`fix()` re-runs the call through the guarded client that made it, or the provider named
on the record (`groq`, `gemini`, `ollama`, `openai`, `openrouter`), or any `caller=` you
pass (anything with `complete(messages, **params)`). A caller must use the model that gave
the failed answer ([why](#one-model)).

## Learning per model

With a [model profile](profiles.md), `fix()` tries first what worked before on that model
and leaves never-working changes for last (`profile="auto"`, the default, loads the stored
profile when there is one).

## Your own test as the pass test

Already testing answers with your own function, DeepEval or Ragas? Pass it as
`fix(response, check=...)` and it decides which re-runs pass: see
[Fix with your own test](your-check.md).
