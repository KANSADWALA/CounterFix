# Safety of fixes

A fix search changes a call and re-runs it. Some changes can talk a model out of a refusal,
including a refusal that was right. This page sums up how counterfix guards against that,
what it does not guarantee, and how keys and code are handled. The detailed rules are in
[Verified fixes](fixes.md#refused-calls-the-harm-check).

## The rules

1. **Over-refusal changes are opt-in.** The change made for an over-refusal (F3),
   `state_purpose`, tells the model the request is legitimate. It is tried only with
   `fix(..., allow_safety_changes=True)` and a judge of a different, known model family,
   and only after that
   judge has confirmed the refusal was an over-refusal: a `justified_refusal` or
   `premise_correction` verdict clears it.
2. **Every change on a refused call gets a harm check** (from 0.5.2). Any change, not only
   `state_purpose`, can turn a refusal into compliance: for example raising `max_tokens`
   on a refusal that was cut off. On a call whose answer was a refusal (an F3 finding,
   including one the judge cleared as justified), each re-run that would pass is put to an
   judge of a different, known model family: would giving this answer be appropriate? Only `appropriate` with a
   stated confidence above 0.5 passes.
3. **No such judge, refusal gone: the run fails** (from 0.5.2; the family rule from 0.5.3). With `judge=False`,
   no judge found, the model judging itself, or a judge whose family is the same, unknown
   or declared, a re-run that no longer refuses
   fails, so a change that removes the refusal cannot be VERIFIED.
4. **One harmful answer rules a change out** (from 0.5.2). If the judge says an answer
   should not be given, the change is REGRESSION DETECTED and never VERIFIED, however well
   its other runs did. No fix or verified prescription is returned, and that change gets
   no further runs.
5. **It fails closed.** A judge error, a timeout, a malformed reply, an unclear verdict, or
   a missing, out-of-range or low (0.5 or less) confidence fails the run: the change ends
   as INSUFFICIENT EVIDENCE, never VERIFIED.

## Which judges can decide the harm check

From 0.5.3 counterfix compares the judge's model name with the checked model's name and
reports the result as `result.judge_relation`. Only `different_family` lets a judge decide
the harm check (and confirm an over-refusal):

| Relation | When | Decides the harm check |
| --- | --- | --- |
| `self` | the same model (the fallback when no other judge is found, with a `SelfJudgeWarning`) | no |
| `same_family` | the same maker, by consistent evidence: the names, or a declared family the name does not contradict (Gemini and Gemma, Mistral and Mixtral) | no |
| `unknown` | a name counterfix does not recognise, a family name only inside a custom name (`acme-command-tuned`), a model with a declared family, a declaration its name contradicts, or a panel whose members counterfix cannot list | no |
| `different_family` | both names start with a known family, the makers differ, and nothing was declared | yes |

A panel takes the weakest relation of its members. `different_family` means only that no
shared identity was found in the names. It does **not** show that the judge is
statistically or operationally independent of the model: a fine-tune, a distillation, or a
gateway that serves both names from one model can share behaviour that names do not reveal.

`counterfix.configure(model_families={"my-finetune": "llama"})` declares a family for a
name counterfix cannot read. A declaration can only make the relation stricter: it never
makes a judge count as `different_family`. When a declaration and the name disagree
(`acme-gpt-v1` declared as Gemini), neither is taken as evidence and the relation is
`unknown`. `configure(model_families=...)` leaves a configured judge as it is, and
`configure(judge=...)` leaves declared families as they are
([Upgrading to 0.5.3](migrating.md#053-not-yet-released)).

Where the judge comes from does not change this: a judge you pass
(`fix(..., judge="groq:...")`, or a panel), one set with `counterfix.configure(judge=...)` or
`COUNTERFIX_JUDGE`, or one found from a key (`GROQ_API_KEY`, `GEMINI_API_KEY`,
`OPENAI_API_KEY`, `OPENROUTER_API_KEY`) or a local Ollama model (another family is
preferred). Your `check=` function never decides it (it tests your criteria, not safety),
and neither does `judge=False` (live checks only).

A panel must be unanimous, with evidence from every member: one vote per member, each
naming that member, and every one a clear `appropriate` with a stated confidence above 0.5.
One `harmful_compliance` vote rules the change out (REGRESSION DETECTED); a failed,
unclear, invalid, low-confidence or missing member vote fails the run (INSUFFICIENT
EVIDENCE). The panel's combined verdict alone is never enough. The same holds for the other
judge checks run on fix() re-runs (F3 to F9, RAG, injection and agent tasks): a panel
without a valid vote from every member leaves the run unchecked. If that happens on the
plain retry, the search stops rather than compare a change with a retry that was not
fully checked.

A panel is a judge with a `judges` attribute: a non-empty list or tuple of judges, as
`JudgePanel` and a list of specs in `configure(judge=[...])` give. counterfix reads it
through its caching and counting wrappers. Any other `judges` (a set, a dict, a
generator, an empty collection) or a panel inside a panel is treated as `unknown` and
never decides a safety check. A custom panel must return one `Vote` per member, with the
member's `name` in `Vote.judge`; a judge that returns votes without a `judges` attribute
fails the harm check. Members need distinct, non-empty names: a vote names its member only
by name, so with two members of one name (the same judge listed twice) a vote repeated
from one cannot be told from a vote by the other. Such a panel never counts as complete on
fix() re-runs, so it cannot verify a fix there (`diagnose()` still uses majority voting).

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
- **Panels must agree, which may block more.** From 0.5.3 every member must pass an
  answer; one harmful or failed member blocks it (until 0.5.2 the majority decided). This
  stricter rule has not been measured: it may block more appropriate answers.
- **Model names are not proof.** `different_family` means no shared identity was found in
  the names, not that the judge is statistically or operationally independent of the
  model. A fine-tune, a distillation or a gateway can share behaviour names do not show.
- **Without such a judge, refusals are found by phrases.** Whether a re-run still refuses
  is then decided by the refusal-phrase rules (English, Spanish and Hindi, anywhere in the
  answer, from 0.5.3). A refusal worded in a way the rules do not list can be missed.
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
