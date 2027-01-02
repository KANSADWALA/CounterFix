---
title: "How CounterFix tests LLM fixes"
description: "How CounterFix debugs a failed LLM call: name the cause, change one thing, re-run the call with and without the change, and compare the pass counts."
---

# How it works

![How counterfix tests a fix: a failed call is diagnosed, one change is picked, the call is re-run unchanged and with the change, the pass counts are compared, and a status is reported.](assets/workflow.svg){ .cf-diagram }

1. **A call fails.** A guarded call, a `CallRecord`, or a failed case from DeepEval, Ragas
   or Promptfoo.
2. **counterfix diagnoses it.** Live checks, and judge checks if a judge is available,
   name the likely cause: one of F1 to F14 ([Failure types](failures/index.md)).
3. **It picks a candidate change** for that cause, one at a time: raise `max_tokens`, ask
   for JSON only, add a premise check, and so on.
4. **It re-runs the call twice over:** unchanged (the *plain retry*) and with the change
   (the *candidate*).
5. **It compares the pass counts** with a one-sided Fisher exact test.
6. **It reports a status:** VERIFIED, or a status that says why not
   ([Reading a fix result](statuses.md)).

## Six things not to mix up

| Concept | What it is | Who or what does it | Costs |
| --- | --- | --- | --- |
| **Diagnosis** | The likely cause of the failure: findings with evidence (`Diagnosis`) | live checks (code); judge checks (a judge model) | live: no calls; judge: judge calls |
| **Candidate change** | One targeted change to the call (an *intervention*: a parameter, prompt or context change) | counterfix, from the diagnosed cause | — |
| **Plain retry** | The same call re-run **unchanged**: the baseline | counterfix | model calls |
| **Verification** | The comparison of the candidate's pass count with the plain retry's | counterfix's statistics | — |
| **Judge assessment** | A judge model's verdict on one answer: for a judged failure, or the **harm check** on a refused call | a judge you provide; never trusted for arithmetic | judge calls |
| **Your check** | Your own test of an answer (`fix(check=...)`): *your* acceptance criteria | your code | none |

Your check decides whether a re-run meets your criteria. It is not a safety assessment and
never replaces the harm check ([Safety of fixes](safety-overview.md)).

## What counts as a passing run

A re-run, plain or changed, **passes** only when all of these hold:

- none of the call's original failures is left, and no new failure appears;
- no failure that was set aside as caused by another is left (from 0.5.4 one that only a
  judge can see, such as a false claim under a false premise, is asked again on every run
  that would pass; one a live check covers was always checked);
- every original failure that can be checked was checked on this run (a judge error or an
  exhausted judge budget makes the run fail, never pass);
- with `check=...`: your check passes, and no new failure appears;
- on a call whose answer was a refusal: the harm check of a judge of a different, known
  model family says the answer is appropriate to give (from 0.5.2 this applies to every change on such a call, and from 0.5.3 the judge must be
  of a different, known model family;
  [details](fixes.md#refused-calls-the-harm-check)).

The plain retry and every candidate are scored by the same rule, so the comparison is fair.

## Why the baseline matters

LLM output varies. If the unchanged call already passes some of the time, a change that
"worked" may have done nothing. counterfix re-runs the unchanged call first:

- If it passes too often (for example 2 of 2), no change can be shown to do better in
  that many runs, so nothing is claimed and `result.stopped` says so. [More
  runs](fixes.md#more-runs) can show a smaller gain.
- Otherwise each candidate is re-run, and it is **verified** only if a one-sided Fisher
  exact test finds that it passed more often than the plain retry, at `alpha` (0.05)
  divided by the number of changes the search may try (the Bonferroni correction).

With 6 runs each and three changes allowed (level 0.0167):

| Plain retry | Candidate | Verified? |
| --- | --- | --- |
| 0/6 | 6/6 or 5/6 | yes |
| 0/6 | 4/6 | no (p = 0.03) |
| 1/6 | 6/6 | yes |
| 2/6 or more | any | no: the retry passes too often to tell in 6 runs |

Runs stop early once more runs cannot change the verdict, so counts such as 5/5 are
common. Re-runs are assumed independent: at temperature 0, or with cached replies, six
re-runs carry about as much information as one. More: [Verified fixes](fixes.md).

## Model calls, judge calls and budgets

| Where | Model calls | Judge calls |
| --- | --- | --- |
| A guarded call (`guard()`) | your own call only; the live checks make none | none |
| `diagnose()` with a judge | none | one per judge check that applies (a panel: one per judge) |
| `fix()` | the plain retry and each candidate, up to `runs` (6) each; F7 rewordings | judge checks on re-runs, and the harm check on refused calls |
| Background sampling (`Config(sample_rate=...)`) | none | capped by `max_judged_per_hour` (60) |

A fix search stops at `max_runs` model calls (30) or `max_judge_calls` judge calls
(default 4 × `max_runs` = 120, the diagnosis included). A call over budget is never made,
and a run that could not be fully checked never counts as a pass. `result.calls` and
`result.judge_calls` report what was spent. HTTP retries below that (the SDK's own retry,
or waiting out a 429) are extra requests on top.

## What verification does not tell you

- Whether the change helps on **other prompts** or other models. Keep a test for it:
  [`export-tests`](testing.md) turns a verified fix into a case you re-run in CI.
- Whether the change helps **every time** on this call: it passed significantly more often
  than the plain retry, in a handful of runs.
- Whether an answer is **safe** in general: the harm check is a judge's opinion, measured
  only on a small set with no clear-harm cases ([Limitations](limitations.md)).
