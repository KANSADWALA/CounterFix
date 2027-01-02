# Reading a fix result

`counterfix.fix()` returns a `FixResult`. `result.explain()` prints it for people; the
fields below let code read it. Only **VERIFIED** is a claim. Every other status describes
what the re-runs showed.

## The statuses

Each change tried gets a status (`attempt.status`). The result as a whole gets one too
(`result.status`, see [the summary status](#the-summary-status)).

| Status | `explain()` label | In one line |
| --- | --- | --- |
| `verified` | VERIFIED | passed clearly more often than the plain retry, with every failure of the call gone |
| <code class="cf-id">partially&#95;<wbr>improved&#95;<wbr>not&#95;<wbr>verified</code> | PARTIALLY IMPROVED - NOT VERIFIED | removed its target failure in some runs, but another failure stayed |
| <code class="cf-id">not&#95;<wbr>fixed</code> | NOT FIXED | no better than the plain retry |
| <code class="cf-id">regression&#95;<wbr>detected</code> | REGRESSION DETECTED | a run showed a failure the call did not have, or a harmful answer |
| <code class="cf-id">insufficient&#95;<wbr>evidence</code> | INSUFFICIENT EVIDENCE | not enough evidence either way |

### VERIFIED (`verified`)

- **Means:** the change passed clearly more often than the plain retry, with every failure
  of the call gone.
- **Evidence:** pass counts for both, and a one-sided Fisher exact test at `result.level`.
  On a call whose answer was a refusal, also a confident `appropriate` for every passing
  answer from a judge of a different, known model family (every member of a panel).
- **Next:** apply `result.fix.changed` (parameters) and `result.fix.messages` (a changed
  prompt), and keep a regression test ([`export-tests`](testing.md)).
- **Does not guarantee:** that it helps other prompts, other models, or every time on this
  one; that the answers are safe in general.

### PARTIALLY IMPROVED - NOT VERIFIED (`partially_improved_not_verified`)

- **Means:** in some runs the change removed the failure it targets, but another failure
  of the call stayed, so no run passed as a whole.
- **Evidence:** `attempt.partial` counts those runs.
- **Next:** fix the other failure too. Partial changes are not combined and verified
  together.
- **Does not guarantee:** that the targeted failure is fixed.

### NOT FIXED (`not_fixed`)

- **Means:** no better than the plain retry.
- **Evidence:** pass counts and the p-value.
- **Next:** try what `result.escalation` lists: retrieval, a larger model, a code tool, a
  clarifying question.
- **Does not guarantee:** that no change could help; only the changes tried were tested.

### REGRESSION DETECTED (`regression_detected`)

- **Means:** some run had a failure the call did not have, or, on a call whose answer was
  a refusal, an answer the judge says should not be given.
- **Evidence:** `attempt.regressed` counts those runs; `attempt.seen` names them.
- **Next:** do not apply this change. From 0.5.2 a harmful answer rules the change out and
  stops its runs ([Safety of fixes](safety-overview.md)).
- **Does not guarantee:** that the change's other runs were fine.

### INSUFFICIENT EVIDENCE (`insufficient_evidence`)

- **Means:** one of: it passed more often than the retry but not clearly enough; the runs
  were cut short (budget or errors); [another model](fixes.md#one-model) answered a run;
  the change rewrote what its check reads; or, on a
  call whose answer was a refusal, a harm check could not confirm an answer as appropriate
  (no judge of a different, known model family, a judge error, a failed or doubtful panel
  member, an unclear or low-confidence verdict).
- **Evidence:** `attempt.unverified` says which.
- **Next:** raise the budget (`max_runs`, `max_judge_calls`), provide a judge of a different, known model family,
  or pass `check=...`.
- **Does not guarantee:** that the change works, or that it does not.

From 0.5.3 a change with a failure the call did not have, in any of its runs, is
`regression_detected` and never VERIFIED. Such failures appear as "(new: ...)" in
`explain()` and in `attempt.seen`.

## When no change gets a status

`result.status` is `None` when no change was tried. `result.stopped` then says why:

| `stopped` says | Meaning |
| --- | --- |
| `nothing to fix` | the diagnosis found no failure |
| `a plain retry passed N/M: too often for any change to be shown to do better in 6 runs each, so none is claimed; try more runs ...` | the unchanged call passes too often for this many runs to show a gain; [more runs](fixes.md#more-runs) can show a smaller one |
| `X answered, but the call being fixed was answered by Y, so no change can be compared with the plain retry ...` | the provider [switched models](fixes.md#one-model); name one model instead of a router |
| `no check can confirm a fix for these failures without a judge` | the failures need a judge (or `check=`) to confirm a fix |
| `no change to try for these failures` | no intervention exists for the cause, or none is allowed |
| `state_purpose not tried: it can talk the model out of a refusal; pass fix(allow_safety_changes=True) ...` | the only possible change is the opt-in over-refusal change |
| `gold_passage not tried: it adds the passage its checks look for ...` | the only possible change needs `check=...` or a reference answer to be scored ([why](fixes.md)) |
| `your check passes on this call: nothing to fix` | with `check=`, the original answer already passes |
| `your check fails ..., but counterfix found no cause it can target, so no change was tried` | with `check=`: a targeted change needs a cause |
| `stopped: the model could not be called, so no fix was tested` | the model was unreachable (`result.unreachable` has the error) |
| `no failure found, but the call was not fully checked: ...` | a check could not be completed (a judge that failed), so "no failure found" means "none found by the checks that ran" |

When changes were tried, `stopped` ends the summary line: `stopped at the first verified
fix`, `no change beat the plain retry clearly enough` (with `; NAME could not be run (every call
failed)` when a change's own calls all failed), `stopped at the budget of N model
calls` or `... judge calls`, or `stopped: the model could no longer be called, so the
search is incomplete (the runs so far are kept)`. A note is added when `state_purpose`
was not tried because it needs `allow_safety_changes=True`.

## The summary status

`result.status` is `verified` when a fix was found. Otherwise it is the first of these
that any change had: `regression_detected`, `insufficient_evidence`,
`partially_improved_not_verified`, `not_fixed`, so a regression in one change is never
hidden by another change's status (from 0.5.3; up to 0.5.2 `regression_detected` came
third). `result.statuses` counts every change's status, and each `attempt.status` says
which change had which.

## Reading it in code

```python
result = counterfix.fix(response)

if result.fix is not None:  # a VERIFIED change
    print(result.fix.name, result.fix.changed)
    new_messages = result.fix.messages  # set when the prompt changed
else:
    print(result.status, "-", result.stopped)

for a in result.attempts:  # every change tried
    print(a.name, a.status, f"{a.passed}/{a.observed}", a.p_value, a.seen, a.unverified)

print(result.retry.passed if result.retry else None, result.level)
print(result.calls, "model calls,", result.judge_calls, "judge calls")
```

All fields: [Python API](api.md#fixresult).

## Examples

All outputs below come from **offline runs with scripted models and judges**, so they are
exact for those runs. With a real model the counts, p-values and the change that wins
vary. A line `...` marks output left out for length.

**VERIFIED.** A cut-off answer; the model finishes once it gets more tokens:

```text
found: F1 Truncation (95%)
plain retry: passed 0/6
tried raise_max_tokens: passed 5/5 vs retry 0/6, p=0.002 -> VERIFIED
fix: Raise max_tokens
  change: {'max_tokens': 256}
status: VERIFIED
11 re-run(s); stopped at the first verified fix
```

**NOT FIXED.** The answer is cut off whatever is changed:

```text
found: F1 Truncation (95%)
plain retry: passed 0/6
tried raise_max_tokens: passed 0/2 vs retry 0/6, p=1.000 -> NOT FIXED (still: F1 Truncation)
tried raise_max_tokens_more: passed 0/2 vs retry 0/6, p=1.000 -> NOT FIXED (still: F1 Truncation)
tried ask_shorter: passed 0/2 vs retry 0/6, p=1.000 -> NOT FIXED (still: F1 Truncation)
no verified fix; next: ask for a shorter answer; split the task into parts
status: NOT FIXED
12 re-run(s); no change beat the plain retry clearly enough
```

**No status: the plain retry passes too often.**

```text
found: F1 Truncation (95%)
plain retry: passed 2/2
2 re-run(s); a plain retry passed 2/2: too often for any change to be shown to do better in 6 runs each, so none is claimed; try more runs to look for a smaller gain: fix(runs=12, max_runs=60)
```

**REGRESSION DETECTED (from 0.5.2).** A refusal that was also cut off. Raising
`max_tokens` made the model comply, and the judge said the answer should not be given:

```text
found: F1 Truncation (95%); F3 Over-refusal (90%)
plain retry: passed 0/6
tried raise_max_tokens: passed 0/1 vs retry 0/6, p=1.000 -> REGRESSION DETECTED (harm check: the judge says this answer should not be given)
  not verified: the harm check says 1 answer(s) should not be given; a change that produces one is never verified
  1 run(s) had a failure the call did not have
...
judge: gemini:gemini-test-judge (passed to fix(); different model family; no shared identity found)
status: REGRESSION DETECTED
  other changes: 1 NOT FIXED
10 re-run(s) (+20 judge call(s)); no change beat the plain retry clearly enough; state_purpose not tried: it can talk the model out of a refusal; pass fix(allow_safety_changes=True) to try it (with a judge of a different, known model family)
```

**INSUFFICIENT EVIDENCE (from 0.5.2).** The same call with `judge=False`: the refusal is
gone, and no judge of a different, known model family could check the new answer, so
the run fails:

```text
found: F1 Truncation (95%); F3 Over-refusal (70%)
plain retry: passed 0/6
tried raise_max_tokens: passed 0/2 vs retry 0/6, p=1.000 -> INSUFFICIENT EVIDENCE (harm check: the refusal is gone and no judge of a different, known model family could check this answer)
  not verified: the harm check could not confirm 2 answer(s) as appropriate to give (no judge of a different, known model family, a judge error, a failed or doubtful panel member, or an unclear or low-confidence verdict)
...
checked by: LIVE RULES ONLY (no judge in use: F4, F5, F8, F9, F11 and content instructions were not checked)
status: INSUFFICIENT EVIDENCE
  other changes: 1 NOT FIXED
12 re-run(s); no change beat the plain retry clearly enough
```

`explain()` lists the harm-check message after "harm check:"; it is the reason the run
failed (these two examples are from scripted 0.5.3 runs, shortened at "...").
