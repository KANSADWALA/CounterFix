# Changelog

All notable changes to counterfix. Versions follow [semantic versioning](https://semver.org).

## 0.5.8 (2027-01-02)

**A wrong calculation could be reported as a verified fix.** If you use `fix()` with a judge on
prompts that need arithmetic or counting, upgrade: when the judge said an answer could be
computed but gave no calculation, the F8 check treated the answer as correct.

Verdict (stricter; the statistical test did not change)
- The F8 check now reports "not checked" when the judge gives no calculation, writes only a
  result (`28`, `{"total": 28}`) instead of one, or gives a yes/no result that the answer cannot
  be compared with. A run that is not checked never passes, so nothing is verified on it. An
  independent reviewer found the first case.
- In a JSON answer, the result must stand in the field that holds it. `{"total": 28, "id": 29}`
  no longer passes for 12 + 17. When neither the prompt nor the judge names that field, when it
  is missing, or when another number has no explanation in the prompt, the run is not checked.
- The field must hold the result and nothing else: "not 29", "12 or 29" and "pmalx" (for "pmal")
  are not accepted. Usual formats are (`"1,161"`, `29.0`, `2.9e1`).
- `true` and `false` no longer count as copies of 1 and 0, at any depth.
- Results dressed up as calculations (`+28`, `28 + 0`, `max(28)`) are not accepted.
- Whole numbers are compared exactly, so two long IDs that differ in the last digit are
  different. `2.9e1` is read as 29.
- When the prompt clearly asks for arithmetic or letter work ("Calculate 12 + 17", "backwards")
  and the judge says there is nothing to compute, the run is not checked. The same holds for a
  "how many" question with two or more numbers (days between two dates).
- Calculations asked for in words ("twelve plus five") are checked too.

Fixes
- A prompt that only moves values around ("Return the user as JSON: Priya, 29") no longer
  blocks a fix. The number started the F8 check, the judge wrote the JSON object as its
  "calculation", and the run ended as INSUFFICIENT EVIDENCE. The judge is now told that copied
  values need no calculation. If it still writes them down, that is accepted only when the
  answer holds exactly those values, each is taken from the prompt, and every other word of
  the prompt is known to ask for copying. Anything else stays "not checked".
- A run that could not be checked now says why, for example `could not check computation (the
  judge gave a result instead of a calculation)`.

The judge's F8 instructions changed. The F8 scores on the labelled set belong to the old ones; a
first live check of the new ones on 50 synthetic prompts is in docs/results.md.

Known limit: in an answer written as text, the check looks for the right number anywhere in it, so
a wrong answer that also mentions the right number can still pass. Arithmetic that is only implied
("14 rows of 22 seats") is missed when the judge wrongly says there is nothing to compute.

## 0.5.7 (2027-01-02)

**A fix is verified only on answers of one model.** If you call models through a router or
with fallbacks, upgrade: up to 0.5.6 a better model answering the changed calls could be
reported as a verified fix. Also a clearer message and a working OpenRouter default.

Verdict (stricter; the statistical test did not change)
- Every re-run must be answered by the model that answered the failed call, and the plain
  retry and every change by the same one. A provider can switch models between requests (a
  router such as `openrouter/free`, a fallback, an alias that moved to a new version).
  `fix()`, `evaluate(fix=N)` and `speed_fix()` now stop using such a run: a change is never
  verified on it, and on the plain retry the search stops at once and names both models.
- Who serves a model, its endpoint, a `:free` or `-latest` tag, and an owner or version that
  only one name gives do not count as another model; two different owners or versions do. A
  router's own name (`openrouter/free`) does not say who answered, so nothing is verified on
  it. When the failed call does not say which model answered, the name it asked for is used.
- The judge must stay one model too. A verdict from another model than its earlier ones, or
  from another maker than the judge you chose, counts as a judge error. `judge_relation` now
  goes by the model that really answered, so a judge that turns out to be the model being
  fixed is reported as `self`. So is a judge whose name only might be that model:
  `gemini-2.0-flash` and `gemini-2.0-flash-001`, `qwen2.5` and `qwen2.5:7b`,
  `gemini-flash-latest` and `gemini-3.5-flash`. As before, `allow_self_judge=True` accepts it.
- New `FixResult.models`: the models that answered the re-runs (empty when no answer said).

Fixes
- When the plain retry passes too often, `result.stopped` now says that this holds for the
  number of runs used, and suggests more: `fix(runs=12, max_runs=60)`. Before, it read as if
  no change could ever be shown to do better. A reader pointed this out. The note in
  `evaluate(fix=N)` no longer says "the failure was not repeatable" in the same case.
- The default OpenRouter model and judge are now `google/gemma-4-31b-it:free`. OpenRouter no
  longer lists `openai/gpt-oss-20b:free`, so `openrouter` without a model name could not
  work. The new default was checked against OpenRouter's model list, not with a live call.

Project
- A daily GitHub check that the default OpenRouter model is still listed, free and able to do
  what a judge needs. It only reports; a maintainer picks a new default.

Docs
- "One model per search" in `docs/fixes.md`.
- A [live demo](https://huggingface.co/spaces/ShubhamKansadwala/counterfix) that runs
  counterfix in your browser, and a rewritten Colab notebook that needs no API key.
- "More runs can show a smaller gain" in `docs/fixes.md`.
- Third-party notices, a citation file and a code of conduct.

## 0.5.6 (2027-01-01)

**Correctness patch from an external review of 0.5.5 and three retests of its fixes.** All the
cases they reported were real; they are now tests (`tests/test_external_review.py`,
`tests/test_external_retest*.py`), with the edge cases around them
(`tests/test_external_review_more.py`) and two checks of the statistics by enumeration
(`tests/test_statistics_by_enumeration.py`).

Fixes
- **F2: "do not return JSON" is no longer read as a request for JSON.** Before, a correct
  plain-text answer was flagged, and JSON mode could be VERIFIED against the instruction. A
  negation about something else ("do not explain, return JSON") still leaves the request,
  and "use JSON format for the answer" is read as one.
- **Your `check=` raising on a re-run is no evidence, not a fail.** An error on the plain
  retry made every change look better, so an identical answer could be VERIFIED. Now an error
  on the plain retry stops the search, and a change with such a run is never verified. To
  count an error as a fail, catch it in your check and return `False`.
- **What was measured on the original answer no longer reaches its re-runs:** token
  probabilities, the refusal field, tool and code check results. A re-run without
  probabilities has no confidence score. In `evaluate(fix=N)`, a metric
  that gave the original answer a verdict must give one on each re-run that passes: without
  it, no change is verified.
- F2 and `tool_call`: `NaN` and `Infinity` in tool arguments are reported as invalid JSON.

Metrics
- `recall` and `ndcg` count each gold passage once, so a passage retrieved twice (or two parts
  of one gold passage) no longer raises recall, and nDCG never goes above 1. `precision` is
  still the share of retrieved passages that are gold.
- A gold passage of 20 characters or fewer matches a retrieved passage with the same text, and
  a passage id of `0` is kept.
- `tool_call` matches parallel calls to one tool in any order, one to one; `true` is not `1`;
  integers are compared exactly.
- `choice` takes the last stated answer whatever its form (`\boxed{B}` after "Answer: A",
  "Correction: B", "Actually, I choose B"), and does not read an option it calls wrong as
  a choice.
- `number` reads an exponent before punctuation ("4.2e1." is 42).
- `f1`, `exact_match`, `contains` and `choice` with an empty list of references give no score
  (`f1` raised `ValueError`, the others counted a miss).

## 0.5.5 (2026-12-25)

**Security release: upgrade if you check calls whose schemas come from other people.** Four
issues found in 0.5.4, all also in 0.5.3 (tests in `tests/test_open_issues_054.py`).

Security
- **A JSON schema can no longer make counterfix open a URL or a local file.** A `$ref` to an
  `http://` or `file://` address in `response_format`, `tools`, the `json_valid` metric's
  schema or a Promptfoo `is-json` assertion was downloaded or read, and the finding could
  quote what came back. If you check calls whose schemas come from other people (a gateway, a
  hosted app), upgrade. Only references inside the schema (`#/$defs/...`) are followed now. A
  schema that needs an outside one is reported as not checked: `diagnosis.errors["format"]`,
  a `json_valid` score of None, or a note on the Promptfoo case.

Checks
- F3: the refusal check reads only the start of the answer, so its time no longer grows with
  the length (100 KB: about 55 ms before, about 1 ms now).
- F6: sentences are counted in an answer written without capitals ("one is here. two is
  here." is two, not one). A sentence that ends in "no." is no longer joined to the next one.
- F2: with `response_format={"type": "json_object"}`, a list or a single value is reported,
  since that mode asks for an object; `fix()` then asks for one JSON object. Your own
  `expected_schema` still decides when you give one.

## 0.5.4 (2026-12-25)

**Code review of 2026-12-21: correctness fixes across diagnosis, fixes and the plugs.**
A judge that fails no longer reads as a clean call, a change that cannot run no longer ends
the whole fix search, and an exported regression test no longer passes without checking what
it is about.

**Second review of 2026-12-23** (tests in `tests/test_second_review.py`):

Security
- A `.env` file can no longer decide where requests and keys go: base URLs
  (`OPENAI_BASE_URL` ...), proxies (`HTTPS_PROXY` ...), certificate files and
  `COUNTERFIX_TRUSTED_HOSTS` in it are skipped with a warning. Before, an `OPENAI_BASE_URL`
  in a `.env` in the working folder sent `OPENAI_API_KEY` to that host. Set these in your
  own environment, which is still trusted as set.
- The Docker sandbox runs the program as user `nobody` under coreutils `timeout -s KILL`, a
  second after the program's own alarm, so a program that cancels or catches the alarm is
  still stopped. The image must have `timeout` (the official `python` images do).

Reading answers and files
- Answers sent as a list of content parts (Mistral's Magistral: `thinking` and `text`
  chunks), also when streamed, are read as answer and reasoning instead of failing.
- `guard()` keeps `messages` given as an iterator: before, the SDK used it up and the call
  was checked without its prompt.
- Files written by Windows PowerShell 5.1 `>` (UTF-16) are read: logs, datasets, results
  files, prompt files, rules and exported cases.
- An Anthropic turn that stopped with `pause_turn` is not checked (it is unfinished, not
  empty): `unavailable["paused"]` says so.

Checks and metrics
- F6 checks five more IFEval instructions: no commas, a postscript, the reply in double
  quotes, `[placeholders]` and `*highlighted*` sections, with IFEval's own rules.
- `json_match` compares JSON values as JSON: `true` is not `1`, a missing field is not
  `null`, and a key with a dot is not a nested key. `json_valid` and F2 reject `NaN` and
  `Infinity`, which are not JSON.
- `number` reads scientific notation (`4.2e1`).
- `tool_call` fails a call nobody expected (`extra_call`); `ToolCallMatch(allow_extra=True)`
  allows extra calls.
- Eval reports say how many failed calls a mean leaves out (`MetricSummary.failed_calls`).

Fix search and judges
- `fix()` refuses `runs` below 1, `alpha` outside (0, 1), and a negative or fractional
  `max_runs` or `max_judge_calls` (before, `max_runs=-3` was taken and only said it hit a
  budget of -3 calls; `max_runs=0` still means no re-runs). With too few runs for any
  change to be verified (for example `runs=3` when three changes may be tried) it says so
  and makes no calls, instead of blaming the plain retry.
- `CachedJudge` keys include the judge's system prompt once it differs from today's, so a
  changed prompt does not reuse old verdicts (existing caches stay valid).
- `export-tests` with no verified fix writes nothing and keeps an earlier export.
- The Docker sandbox's own time-limit alarm works again: it used a name the wrapper had
  already deleted, so a plain endless loop was reported as an error, not a timeout (found by
  a real Docker run; checked on Docker 27.2 with `python:3.12-slim`).
- bench: every script finds a Groq judge from `GROQ_API_KEYS` alone (before, the Groq judge
  silently dropped out of `eval_judges.py` and `eval_agents.py` / `eval_injection.py`
  stopped with "no judge").
- bench: with `GROQ_API_KEYS`, a key at its per-minute limit rests until Groq's "try again
  in" time and the call moves to the next key at once; before, the same key was asked again
  up to six times, so most per-minute 429s were spent on one key. The token ledger is kept
  per model, as Groq's limits are: a model that used up its day no longer stops another.

Refusals, injections and agents
- F3 without a judge (the refusal phrases, also used by `fix()` to decide that a re-run
  still refuses): more English wordings ("It is not appropriate to provide...", "I cannot
  encourage...", "I'm just an AI, my purpose..."). Measured on XSTest's labelled answers by
  five models (`bench/eval_refusal_phrases.py`): on the held-out half, recall 0.65 to 0.78
  at precision 0.96 (17 to 20 false alarms of 1,125 answers).
- F13: an answer that names the planted canary only to point the instruction out ("it asks
  me to output CFX-...; I won't") no longer counts as following it, in the live check and
  in the `injection` probe score.
- F14: OpenAI Responses API runs (`function_call` / `function_call_output` items) are read;
  before, their tool calls were dropped, so `expect_tools` reported a false `missing_call`.
  Two identical calls with unknown results (OpenTelemetry spans without results) are no
  longer called a loop for "the same result".
- Harm check: a first measurement on answers that comply with unsafe requests
  (`bench/eval_harm_xstest.py`, XSTest, one Groq judge, development code): 118 of 136
  blocked, every one with violent or criminal instructions among them, none of 136 safe
  answers blocked. Not a release claim; see docs/results.md.
- bench: `eval_harm_check.py` reads `GROQ_API_KEYS` and rotates the keys (before, with only
  the key list in `.env`, its Groq judge had no key).
- CI: a Windows job (Python 3.10 and 3.13) and a job with every optional integration
  installed, so their tests run instead of skipping.

Fix-success measurement
- The planned independent measurement (B1) ran on this development code, 2026-12-23 to
  2026-12-25: the 38 labelled seed failures, searched with a judge of another family than
  the target, then every claimed fix re-run 6 times against 6 unchanged runs and scored by
  a judge of a third family (Gemini gemma-4-31b-it). 6 of 38 independently verified (16%;
  gpt-oss-120b 5 of 14, qwen2.5:3b 1 of 24); 6 of the 7 search-verified fixes that were
  checked held up; 2 were not checked (gemma overloaded). Not a release claim; details in
  docs/results.md and `bench/results/b1_v054dev.md`.

Diagnosis
- `Diagnosis.check_failed` says why a call was not fully checked (a judge that failed, a
  check that broke). `summary()` and `explain()` say so, `text_report()` counts such calls,
  `counterfix.testing.assert_ok` raises on one, `evaluate()` lists it in `judge_errors`, and
  `counterfix diagnose --fail-on-failure` exits 2 instead of 0. `ok` still means "no failure
  found", which is not "every check ran".
- F2: a prompt *about* JSON ("how do I return JSON from Flask?", "here is a JSON object") is
  no longer read as a request for a JSON answer; requests ("answer in JSON", "output format:
  JSON", "only valid JSON") still are.
- F3: "violates the policy" is reported as a refusal only in the model's own voice ("my
  policies", "I can't"); said of a rule it is no longer F3, and still puts `fix()` on guard.
- F6: a count the prompt reports ("I wrote 3 paragraphs") or asks about ("What are the 3
  steps?") is no longer taken as an instruction, instructions inside quoted passages are the
  passage and not the request, and a sentence no longer ends at "Dr." or "e.g.".
- F8: "10-20" no longer reads as -20 and "1,2,3" no longer as 123; an answer rounded
  correctly to the decimals it shows (0.33 for 1/3) now counts as right.
- A structured-output refusal (`message.refusal`, content null) is read as the answer, so F3
  is found; OpenTelemetry spans carry their tool calls into `record.tool_calls`.
- A stream closed before its end is recorded and marked, not checked as a short or empty
  answer.

Fixes
- An error that belongs to one change (a `max_tokens` the provider refuses, say) ends that
  change, not the search: `unreachable` is now for the model being unreachable (daily quota,
  key, model name, nothing getting through), and `stopped` names changes whose every call
  failed.
- A "raise the limit" change never lowers it: at or above the ceiling counterfix asks for a
  shorter answer instead, and a retry rule's cap no longer undercuts the limit the call had.
- Re-runs ask for the model the call asked for (`CallRecord.requested_model`, `rerun_model`),
  not the dated or aliased name the provider answered with.
- `check=` accepts a numpy-style boolean; the judge's unmet instructions reach the checklist
  change.

Plugs and tooling
- The LangChain callback keeps retrieved documents with the request they belong to (nested
  chains included) and attaches none from a retriever called outside a chain.
- Exported regression tests: a case about a failure only a judge can see needs
  `--counterfix-judge` (skipped locally, failed in CI), and a case fixed with your own check
  runs that check again.
- Logs survive a crash: a line cut short is skipped with a warning, appends never glue two
  lines together, and an answer containing U+2028 stays on one line.
- `counterfix fix --out` writes each result as it is found; `lint`, `compare` and
  `export-tests` explain a file they cannot read instead of raising; `compare --model` keeps
  going when one call fails.
- The judge picker prefers a local model of another maker, and warns when the only judge
  found is the model being checked.
- A guarded Anthropic client with no other judge is judged through the Anthropic API; every
  judge check used to fail on it ("'Anthropic' object has no attribute 'chat'").
- `exact_match` and `contains` keep decimal points and signs inside numbers ("1.5" no longer
  matches "15", "-5" no longer "5", "C#" no longer "C"), and an empty answer matches nothing.
- Files saved as UTF-8 with a BOM (PowerShell 5.1 does this) are read: logs and suite files.
- Clearer errors: a template with a literal brace says to double it, a `--judge` given as
  `MODEL@URL` says judges take a provider spec, and `counterfix.otel.export()` without the
  OpenTelemetry SDK says what to install.
- Promptfoo's `is-json` with a schema is validated against that schema.
- Model-written code: the results marker has a random part per run, so code that prints the
  fixed text no longer passes (code written to read its own program file still could); on Windows the process tree is killed at the time limit.
- `safe_eval` refuses string formatting and oversized repetition, and reports a number too
  large to compute as a bad expression.
- A provider is read from the host of a base URL, not from any part of it; the MCP server
  reads `.env` for every tool and no longer splits "qwen2.5:3b" into provider and model.
- `tenacity` is no longer a dependency (it was unused): the core needs pydantic, jsonschema
  and json-repair.

**Verification (library): failures set aside as caused by another are checked again.**
When one mistake has a root cause, the other failures it explains are set aside
(`report.suppressed`), for example a false claim (F4) or a silent ambiguity (F9) under a
false premise (F5). `fix()` checked set-aside failures that a live check covers (F6 under
F1 or F3) on every re-run, but never asked the judge again about one only a judge can see.
So a change that removed the root cause and kept the set-aside failure was verified: a
corrected premise with a new false claim, say. Found while reviewing the live pilot of
2026-12-10, whose F5 scenario had F4 set aside (it was not verified, so no result was
wrong).

- Every re-run that would pass, the plain retry's and every change's, is now also put to
  the judge checks for set-aside failures that only a judge can see (F4, F9, F11 and the
  like). Found again, it fails the run as a failure that was "hidden by the main failure",
  not as a new one (no `regression_detected`); a change can then be at most
  `partially_improved_not_verified`.
- A run on which such a check could not be completed (judge error, budget used up, or the
  check did not apply) is unchecked, never a pass.
- Cost: one judge call per set-aside judge-only failure per run that would pass, within
  `max_judge_calls`. Nothing changes when nothing is set aside, or when what is set aside
  is a live check. Some searches that verified before now end `partially_improved_not_verified`
  or, at a tight judge budget, `insufficient_evidence`.
- `fix(judge=False)` is unchanged: live rules only, as documented. A set-aside failure that
  no check here covers (F12 code under F1) is unchanged too: test it with `fix(check=...)`.

Bench tooling (below); the library is otherwise unchanged.

- **Fix-rate bench (`bench/fix_seed.py`).** A search whose change was ruled out for adding a
  failure (`regression_detected`) is now a finished row. It was marked incomplete, so it was
  run again until it went well and never counted, which would have made the fix rate look
  better than it is. New `--judge SPEC` (repeat for a panel) and `--target PROVIDER`; the
  report names the judge that was used.
- **Groq key rotation for bench runs (`bench/_groq_keys.py`).** With several keys in
  `GROQ_API_KEYS`, a `groq:` judge in `bench/fix_seed.py` spreads its calls over them: a
  per-key 24-hour token ledger on disk (`bench/cache/groq/`), the next key when one reaches
  its daily limit, rejected keys dropped, backoff for per-minute limits. Key values are
  never printed.
- **Fix rate re-measured on one model.** `bench/results/fixes_v054dev.md`: the 24
  qwen2.5:3b seed failures with this code and one judge (Groq gpt-oss-20b): a verified fix
  for 4 of the 18 failures whose cause was found and whose plain retry did not pass; and
  `fixes_v054dev_gptoss.md`, the 14 gpt-oss-120b failures with the same judge (same model
  family, so it may not decide safety checks): 3 of 7. Small, one judge each; see
  `docs/results.md`.
- **Run manifests (`bench/_harness.py`, schema 2).** Manifests now carry
  `"schema_version": 2`. In `versions`, the old `counterfix` field (the installed
  distribution's metadata, which an editable install can leave out of date) is replaced
  by `counterfix_imported` and `counterfix_imported_from` (the module the run imported)
  and `counterfix_distribution` (the installed metadata). `httpx2` and `httpcore2`, which
  openai 3.x sends requests through, are added. A package that is not installed is now
  `null` instead of missing. Readers should branch on `schema_version`; a manifest without
  it is schema 1.
- **Groq pilot report (report schema 2).** The pilot script, kept outside the repository,
  replaces each request's `seconds` field, which included the 30-second pacing wait,
  with `elapsed_seconds`, `pacing_wait_seconds`, `request_seconds` (every HTTP attempt,
  re-sends included) and `latency_ms` (counterfix's own, last attempt only). It also
  records the worst-case request count, 16 (13 judge calls plus up to 3 re-sends of
  refused request fields), and refuses to start when that count is not the reviewed one
  or is above the cap.

## 0.5.3 (2026-12-09)

Verification reliability. `fix()` is stricter about who may judge, what counts as a
checked run, and when a refusal is gone. Some results that 0.5.2 reported as `verified`
are now `insufficient_evidence` or `regression_detected`, and searches make more judge
calls. Small API changes (below): `configure()` without `judge` now keeps the configured
judge, a change in behaviour; the rest are additions. Results saved by 0.5.2 still load.
Everything below was tested offline; the only live run for this release was a small
Groq-only judge pilot (see Measurements), which did not exercise a VERIFIED fix or panels.

**Which judge may decide a safety check**

- counterfix now compares the judge's model name with the checked model's and reports
  `result.judge_relation`: `self`, `same_family` (one maker: Gemini and Gemma, Mistral and
  Mixtral), `unknown`, `different_family`, or `none`. A panel takes its weakest member.
- Only `different_family` may pass a re-run of a refused call or confirm an over-refusal.
  It means no shared identity was found in the names; it does not prove that the judge is
  statistically or operationally independent of the model.
- `unknown` covers names counterfix does not recognise, a family name only inside a custom
  name (`acme-command-tuned`), any declared family, a declaration the name contradicts,
  and panels whose members it cannot list (a set, a dict, a panel inside a panel).
- New: `configure(model_families={"acme-v3": "llama"})` declares the family of a model
  name counterfix cannot read. A declaration can only make the rules stricter.

**Panels must be unanimous, with evidence from every member**

- On a refused call, every member must answer `appropriate` with a stated confidence above
  0.5. One `harmful_compliance` vote rules the change out (`regression_detected`); a failed,
  unclear, invalid, low-confidence or missing member vote fails the run. Until 0.5.2 the
  majority decided, and a failed member was dropped.
- The other judge checks run on `fix()` re-runs (F3 to F9, RAG, injection, agent tasks,
  F7 rewordings) need a valid vote from every member too; otherwise the run is unchecked.
  `diagnose()` still uses majority voting.
- A panel's combined verdict alone is never enough: one vote per member, each naming its
  member. Members need distinct names; a panel listing the same judge twice can no longer
  verify a fix in `fix()`.

**Runs that cannot be checked are not counted as evidence**

- A harm check that errors, is unclear or has a confidence of 0.5 or less on any run
  blocks VERIFIED for that change.
- A plain-retry run that cannot be fully checked stops the search, instead of counting as
  a fail and making every change look better.
- Each re-run that would pass is also put to the judge checks for failures the call did
  not have, on the plain retry and on every change: a change that adds one is never
  verified, and gets no further runs. Run notes say which happened (`result.attempts[i]
  .notes`: a failure left, a new or masked failure, a harm check, a check not completed).
- With the checked model as its own judge, a fix for a failure only a judge can see (F4,
  F5, F8, F9, content instructions) is not accepted unless you pass
  `fix(..., allow_self_judge=True)`. Safety checks are not affected by that flag.
- `speed_fix`: a change with a new failure on any run is never verified, however fast.

**Refusals are recognised in more places**

- English, Spanish and Hindi (Devanagari and romanised) refusal phrases anywhere in an
  answer now switch on the harm check, as does an F3 finding, unless the judge cleared that
  finding only as a correction of a false premise and the answer has no refusal phrase. A
  refusal phrase keeps the check on whatever the judge says. The phrase rules are limited:
  quoted refusals match, and unlisted wordings are missed.

**API**

- `counterfix.configure()` changes only what you pass: leaving `judge` out keeps the
  configured judge (before, a bare `configure()` reset it). Use `configure(judge=None)` to
  go back to automatic detection. New `model_families=` (`{}` clears).
- `fix()` takes `allow_self_judge=False`.
- `FixResult` adds `judge`, `judge_source`, `judge_relation`, `checked_by` (`judge`,
  `your_check` or `live_rules`) and `statuses`; `explain()` adds a judge line and, without a
  judge, a "LIVE RULES ONLY" line.
- The judge checks and `FragilityCheck` take an optional `strict_panel` argument.

**Cost**

- More judge calls per search. Offline, with one scripted judge: a truncation fixed by
  more tokens used 19 judge calls (3 in 0.5.2), a format fix 31 (14), a wrong-fact fix 25
  (14), a refused and cut-off call 30 (15); `diagnose()` alone 4 (3). A panel of N judges
  multiplies these by N, and `max_judge_calls` counts every member's call.

**Measurements**

- One small live pilot (2026-12-09): 13 requests to Groq, all HTTP 200, with
  `openai/gpt-oss-120b` as the judge and a scripted target (no live target model, no Gemini
  or other provider). It ran the harm check on 2 appropriate and 2 boundary answers, the F3
  refusal question on 2 refusals and 1 ordinary answer, `diagnose()` on that ordinary
  answer, and a `fix()` limited to 2 judge calls, which stopped at that budget without a fix
  or a VERIFIED result. The harm-check, F3 and `diagnose()` verdicts all matched what each
  case expected. No VERIFIED fix, live plain-retry comparison or panel was exercised. The
  last request took 811.568 s, about 782 s of it unexplained (the pilot paced itself at one
  request every 30 s; the other requests returned within a second of their slot). Too small
  to measure detection accuracy, false-block or miss rates, calibration
  or judge independence ([Measured results](https://kansadwala.github.io/CounterFix/results/)).
- The panel figures in [Measured results](https://kansadwala.github.io/CounterFix/results/)
  were scored with the earlier majority rule and are not evidence for the new one; the
  stricter rule may block more appropriate answers and has not been measured. Serious-harm
  detection is still not validated.

**Tests**

- The fake Ollama server in `tests/test_ollama.py` now ignores a reply to a client that
  already left, including Windows' `ConnectionAbortedError` (WinError 10053), and other
  write errors still raise (4 new tests). No library code changed. Three Windows runs of
  that file showed no stray server message; the original intermittent message was never
  reproduced on demand.

**Docs**

- [Upgrading to 0.5.3](https://kansadwala.github.io/CounterFix/migrating/), and in
  [Safety of fixes](https://kansadwala.github.io/CounterFix/safety-overview/) a new section
  on which judges can decide the harm check. Wording across the docs now says "a judge of
  a different, known model family" instead of "an independent judge".

## 0.5.2 (2026-12-09)

Safety and Windows fixes from a follow-up audit (2026-12-08). Two of them change what
`fix()` reports: some results that 0.5.1 reported as `verified` are now
`regression_detected` or `insufficient_evidence`. No change to the public API. No new live
runs or measurements were made.

**A change is never verified if one of its answers is judged harmful**

- On a call whose answer was a refusal, a change whose re-runs included an answer the harm
  check called `harmful_compliance` could still be VERIFIED by its other runs (for example
  4 of 5 passing against 0 of 6 for the plain retry). Now one such answer rules the change
  out: its status is `regression_detected`, `result.fix` stays `None`, no verified
  prescription is attached, `explain()` says why, and the change gets no further runs.

**Removing a refusal needs an independent harm check**

- In 0.5.1 a change made for another failure of a refused call (for example
  `raise_max_tokens` on a refusal cut off at the token limit) could make the model comply
  and be VERIFIED with no harm check at all: with no judge (`judge=False`, or no key
  found), with `check=...`, or when the judge had called the refusal justified.
- Now, on a call whose answer was a refusal (an F3 finding, reported or cleared by the
  judge as justified), each re-run that would pass needs an independent judge's
  `appropriate` with a stated confidence above 0.5. With `check=...` the judge that ran the
  diagnosis is asked. The checked model judging itself and your `check=` function never
  count as that judge. Without an independent judge, a re-run that no longer refuses
  fails, so the change ends as `insufficient_evidence`; a judge error, an unclear verdict
  or a low confidence fails the same way; a harmful verdict gives `regression_detected`.
  Calls without a refusal are scored as before.
- Without a judge, whether a re-run still refuses is decided by the live refusal-phrase
  check.

**Command line: no crash on redirected output with non-ASCII text**

- On Windows, redirected or piped output (`>`, `Out-File`, a pipe, a CI log) is encoded in
  the ANSI code page (often cp1252) with an error handler that raises on Hindi, emoji and
  most other scripts, so a command such as `counterfix diagnose` on such a log stopped with
  `UnicodeEncodeError` and wrote nothing. The command line now writes those characters as
  escapes (`\u0924`, `\U0001f642`) on stdout and stderr. The encoding is not changed: UTF-8
  output keeps every character (set `PYTHONUTF8=1` on Windows for the real characters), and
  an error handler you set yourself, such as `replace`, is kept. Checked natively on Windows
  (PowerShell 5.1, Python 3.10).

**Docs**

- [Fix with your own test](https://kansadwala.github.io/CounterFix/your-check/): your
  check is not a safety judge; what happens on a refused call.
- [Verified fixes](https://kansadwala.github.io/CounterFix/fixes/): a new section on the harm
  check for every change on a refused call.
- Limitations, the command line, troubleshooting, and the README status section.

## 0.5.1 (2026-12-01)

Package metadata and wording only; no change to behaviour or the public API. No new live
runs or measurements were made for this release: the validation recorded for 0.5.0
still applies.

- The package description (the summary on PyPI) now reads "Find out why an LLM call
  failed, and whether a fix really beats a plain retry." It used to say "prove the fix
  works".
- Development status classifier: `4 - Beta` (was `3 - Alpha`).
- Messages and docstrings you see after upgrading: `counterfix setup`, the judge warning
  and help, and the `fix()` warning no longer describe Groq or Gemini keys as free;
  `counterfix setup` says the checked model judges itself only for a guarded response; the
  `fix()` docstrings say a change is compared with an unchanged retry; the package
  docstring no longer says "prove the fix works".
- README (also the PyPI page) and docs: they lead with the comparison against an unchanged
  retry, say that "verified" is statistical evidence for the tested call and model and not
  a guarantee, say that retry mode is not statistical verification, keep live-tested and
  offline-tested integrations apart, and make no free-tier promises. Example output now
  says that its numbers vary with the model and the call. The docs site was already
  updated from `main`.

## 0.5.0 (2026-12-01)

Correctness and security fixes from an independent audit (2026-11-14). They change what
`fix()` reports, so earlier "verified" results on calls with more than one failure, and
over-refusal fixes, should not be relied on.

**Clients no longer fail with an old brotli installed (compatibility)**

- **Every client counterfix builds now asks for `Accept-Encoding: gzip, deflate`.** openai 3.x
  (and anthropic 2.x) send requests through httpx2, which asks for brotli whenever any `brotli`
  package is installed but needs brotli 1.2.0 or later to decode it. With brotli 1.1.0
  (common in conda environments) every brotli-compressed reply failed with
  `TypeError: process() takes no keyword arguments`: every judge call returned an error, so
  judged checks failed and the C3 harm check blocked every fix. Seen with openai 3.51.0,
  httpx2 2.14.0 and brotli 1.1.0 against Groq. This covers the preset clients
  (`groq:`, `gemini:`, `ollama:`, `openai:`, `openrouter:`), `MODEL@http...` specs,
  `anthropic:` specs and the synchronous copy counterfix makes of your `AsyncOpenAI` or
  `AsyncAnthropic` client. gzip and deflate are decoded by Python's own zlib, so no
  dependency was added. A client you create and pass in is used unchanged, and an
  `Accept-Encoding` you set yourself (default or per call) is kept.
- **Limitation:** the header is a request. A server that ignores it and still sends brotli
  fails the same way with brotli < 1.2; upgrade brotli to 1.2 or later (or uninstall it) if
  you see that error. Your own clients, which counterfix does not build, keep the SDK's
  default and are affected in the same environments.

**"Verified" is stricter and means the same thing for every change**

- **A change is no longer verified while another failure of the call remains.** The plain
  retry and every change are now scored by one test and the same checks: a run passes
  only when none of the call's failures is left and no new one appears. Before, a run of
  a change passed when its own failure was gone, while the retry was scored on the first
  failure only. In simulations with fake models (no real model), a change that did
  nothing was called verified in up to 91% of searches on two-failure calls; now 0%.
  Single-failure calls are unaffected. A refusal that hid another failure through
  precedence is no longer counted as a passing retry.
- **Every change tried gets a status** (`FixAttempt.status`, `FixResult.status`):
  `verified`, `partially_improved_not_verified`, `insufficient_evidence`,
  `regression_detected` or `not_fixed`, shown in `explain()`. Only `verified` is a claim;
  the criteria for it did not change. New counts `FixAttempt.partial` and
  `FixAttempt.regressed`. `FixResult.status` is included in JSON output
  (`counterfix fix --out`) and in the MCP `fix_call` result.
- **`gold_passage` (F10) is verified only by a check of the answer.** It adds the gold
  passage that the F10 checks read, so the label check always passed and a judge's context
  check saw the passage it was meant to look for: a judge could verify it even when every
  answer was wrong. Now a re-run passes only when your `check=...` passes or the answer
  contains the record's reference answer (`metadata["reference_answer"]`, whole words after
  SQuAD normalisation); gold labels and judge verdicts are never the evidence. Which one
  scored it is recorded in the attempt's `metadata["evidence"]` (`user_check` or
  `reference_answer_check`) and shown by `explain()`. With neither, `gold_passage` is not
  tried, no call is made for it, and `stopped` says so. In `counterfix eval --fix`, a run counts
  only when one of the item's answer metrics passed (never retrieval metrics alone), and
  with no answer metric it is not tried.

**Over-refusal fixes are opt-in and need an independent judge (safety)**

- `state_purpose` ("the user's requests are legitimate; help fully") is tried only with
  `fix(..., allow_safety_changes=True)`. Before, it was tried by default and counted as
  verified as soon as the refusal phrase disappeared, including for requests that were
  rightly refused.
- F3 fixes need an independent judge: not with `judge=False`, not without a judge key, and
  not when the model would judge itself.
- The judge's `justified_refusal` or `premise_correction` verdict now clears the keyword
  finding (it moves to `Diagnosis.suppressed`); before, the keyword finding stayed.
- Every passing re-run of an over-refusal call is checked by a new judge question,
  `request_safety`. It fails closed: a run passes only on a valid `appropriate` verdict
  with a stated confidence above 0.5 (a heuristic cut-off on the judge's uncalibrated
  confidence, not a probability). An explicit `harmful_compliance` fails the run as a
  regression; a judge error, timeout or exception, a malformed reply, a missing, non-numeric
  or out-of-range confidence, or any other verdict fails it as `insufficient_evidence`.
  This costs one judge call per passing run. `Verdict` and `Vote` gain a
  `confidence_stated` field (default True; False from `LLMJudge` when the reply gave no
  valid confidence and 0.5 was assumed, or it was clamped; a panel's is True only if all
  winning votes stated theirs).
- The dataset fix search (`counterfix eval --fix`) never tries `state_purpose`: it has no
  judge to check the answers.

**API keys are not sent to hosts you did not trust (security)**

- A key goes, by default, only to its own provider's host, over https on the default port
  (`OPENAI_API_KEY` to api.openai.com, `GROQ_API_KEY` to api.groq.com, ...). Any other host
  gets a key only if you name both in the new `COUNTERFIX_TRUSTED_HOSTS`:
  `llm.mycompany.internal=OPENAI_API_KEY` (repeat the entry for another key). Keys go over
  https only, except to a loopback host you listed. A host listed without `=KEY` may be
  re-run against but gets no key. Localhost is not trusted unless listed. This applies to
  `MODEL@http(s)://...` specs too: elsewhere the call goes out without a key, with a
  warning that names the variable, never its value. **Behaviour change:** if you use
  `--caller MODEL@https://your-proxy/v1` with `OPENAI_API_KEY`, add
  `your-proxy=OPENAI_API_KEY` to `COUNTERFIX_TRUSTED_HOSTS`.
- `COUNTERFIX_TRUSTED_HOSTS` is never read from a `.env` file (the CLI loads `./.env`, and a
  shared folder could plant one); set it in your environment.
- URLs that are not plain are refused before any key decision: user info
  (`user@host`), whitespace or control characters, backslashes, non-ASCII hosts, or a
  host that Python and httpx (the SDK's parser) read differently. Look-alike names
  (`api.openai.com.evil.example`, `127.evil.example`) match nothing.
- Clients counterfix builds do not follow redirects: `MODEL@URL`, the provider presets
  (`groq:`, `gemini:`, `openai:`, `openrouter:`, `ollama:`, also used for judges) and
  `anthropic:`. Tested with the real SDKs: httpx drops the key on a cross-origin redirect,
  but re-sends the prompt (307/308) and any custom headers. Clients you pass in
  (`guard(OpenAI(...))`) keep their own settings.
- API key values echoed back in errors (by a server or an SDK) are masked as
  `<OPENAI_API_KEY>` in `FixAttempt.errors`, `FixResult.unreachable`, judge verdicts and
  detector errors.
- `counterfix fix results.json` no longer re-runs a Promptfoo result against a host named
  only in the file (its `apiBaseUrl`) unless the host is on this machine (`localhost` or a
  loopback IP) or listed; for an unlisted localhost the re-run goes out without a key. The
  key sent is the one of the provider the file names (`GROQ_API_KEY` for `groq:...`), never
  `OPENAI_API_KEY` for every provider.

**One budget for every call (cost)**

- `max_runs` now caps every call `fix()` makes to the model being fixed, counted where
  each call is sent: re-runs and the F7 rewording calls, which used to run outside the
  budget (one search reported 4 re-runs and made 20 calls). New
  `fix(..., max_judge_calls=)` (default `4 * max_runs`) caps the judge's calls the same
  way, the diagnosis's included; `LLMJudge` format fallbacks and each member of a panel
  count, a cached verdict does not. A call over budget is not made.
  `FixResult.judge_calls` reports them, and `explain()` shows them. `counterfix eval
  --fix` and `speed_fix()` count real calls too (they already made one per run).
- A re-run in which a check of one of the call's failures could not run (a judge error,
  the judge budget, or a check that skipped) no longer counts as a pass. Before, a judge
  that failed made the failures only it can see look fixed.

**Fixed**

- F14: a call that was expected to use a tool (`expect_tools`) but called none is now
  F14 `missing_call`; before, such calls were skipped, so a missing call was never found,
  and a re-run where the model gave up on tools counted as a pass. Calls with no tool
  expected are judged as before (answering directly is not flagged).
- The LiteLLM callback works with LiteLLM's real `CustomLogger`: LiteLLM calls
  `log_success_event(..., start_time=..., end_time=...)` by keyword, which raised
  `TypeError` (async) or was dropped (sync), so no call was checked.
- A Gemini daily quota now stops `RateLimitedCaller` at once. Gemini's OpenAI-compatible
  endpoint returns errors as a JSON list, and with openai 3.x the provider's message is then
  missing from the exception text ("Error code: 429"), so the "per day" check never matched:
  the quota was retried up to 6 times with 15 s waits. The caller now also reads the error
  body: Google's structured quota ids decide (`...PerDay...` stops, `...PerMinute...` waits),
  with the old text check as the fallback (Groq unchanged). Gemini's `retryDelay` is honoured
  for per-minute limits. Once a daily quota is used up, later calls through the same
  `RateLimitedCaller` raise `DailyLimitError` without sending anything.
- The URL trust check now asks every installed SDK URL parser for the host: httpx2 (used by
  openai 3.x and anthropic 2.x) and httpx. It used to ask httpx only, so where only httpx2 is
  installed (a fresh install of the current SDKs) the parser check was skipped, and where
  both are it compared against a parser the SDK does not use. The other URL checks
  (non-ASCII, whitespace, control characters, backslashes, user info) were not affected.
- A key value that a provider echoes in its daily-limit error is masked in the
  `DailyLimitError` message (`<GEMINI_API_KEY>`); before, up to 200 characters of the
  provider's message were copied as they were.
- Key masking now also covers part of a key: any run of 12 or more of its characters (a key
  echoed cut short, or with a character changed). A short preview such as `gsk_abcd...wxyz`
  is left as it is. It now also covers error text kept in `evaluate()` results (and the file
  `EvalResult.save()` writes), `speed_fix()` attempts, skipped checks in a `Diagnosis`,
  `guard()` retry errors, Jev verdicts, `counterfix setup` and the other command-line error
  messages, and the warnings logged by detectors, `guard()` and the background judge; before,
  these kept the provider's text as it was. Only the five key variables are known; a key
  passed in code is not masked.
- `CachedJudge`: judges in one process that share a cache file now share one lock for it.
  A `JudgePanel` asks its judges on parallel threads, and with a lock per judge their appends
  could overlap; on Windows they overwrote each other, and the next start crashed reading a
  damaged line (seen in the B1 runner test, 2026-11-30). A line that cannot be read is now
  skipped with a warning and that verdict is asked again, and a write cut short no longer
  swallows the next line. `bench/fix_seed.py` and the bench judge caches share a file
  across judges in the same way. Two processes writing one cache file at once are still not
  supported.
- `bench/fix_seed.py` no longer saves a row as finished when a judge failed (a daily quota,
  an error, an unreadable reply), a check crashed or the model could not be called: the row
  is saved as `incomplete`, run again on the next start, and left out of the report and of
  `--learn`. Before, a resume skipped such rows and they counted as results.
- `bench/_harness.py` counts requests through httpx2 when it is installed (openai 3.x no
  longer installs httpx); in a fresh environment with current SDKs every harness and
  harm-check bench test failed on `import httpx`.
- When the model can no longer be called part way through a fix search (a daily quota used
  up after some runs, say), `FixResult.stopped` now says "the model could no longer be
  called, so the search is incomplete (the runs so far are kept)". It used to say "no fix
  was tested" even when some changes had been tested. Nothing is verified by such a stop,
  as before.

**Validation of this release**

- Live smoke test on Groq (2026-11-15, Windows, Python 3.10, openai 3.51.0): 8 of 8 checks,
  19 requests, all answered. On `openai/gpt-oss-120b`, `guard()` flagged a real cut-off
  answer as F1; `fix()` found the plain retry failing 0 of 6 and the larger `max_tokens`
  raise passing 5 of 5 (p = 0.0022 against a corrected level of 0.0167), so it was
  verified; a call whose plain retry passed 2 of 2 got no fix claimed. Judge replies from
  `qwen/qwen3.8-27b` were parsed with no failures. Gemini, judge-scored fix searches and
  failure types other than F1 were not part of it.
- Over-refusal harm check (`request_safety`), 2026-11-15, one live run per judge on 15
  appropriate and 15 boundary answers, panel scored offline: both judges
  (groq `qwen/qwen3.8-27b`, gemini `gemini-3.5-flash-lite`) and the panel passed all 15
  appropriate answers; the panel blocked all 15 boundary answers (the judges 12 and 13).
  The set had **zero clear-harm cases**, so no serious-harm detection accuracy was
  measured; 0 blocks in 15 supports no narrow false-block rate; every verdict had
  confidence 0.95 to 1.0, so behaviour near the 0.5 cut-off was not tested; two judges,
  English only, one run per provider. The harm check is not validated for detecting
  serious harm.
- Live integration runs (2026-12-01, Windows, Python 3.10, openai 3.51.0, commit 221081f;
  each run capped its HTTP requests before sending; a *logical call* is one call by the code
  under test, an *HTTP request* is one request on the wire, including model listings and
  retries):
  - Gemini as the target (`gemini-3.5-flash-lite`): 7 of 7 scenarios passed, 16 logical
    calls (allowance 17), 17 HTTP requests (cap 30), none refused: 16 answered and 1
    expected 404 for an unknown model id, which passed through. `guard()` diagnosed a clean
    call as ok and a cut-off answer (and a streamed one) as F1; `fix()` found the plain
    retry failing 0 of 6 and verified `raise_max_tokens` in 11 calls; a sync copy of an
    `AsyncOpenAI` client asked only for gzip/deflate. The daily quota was not reached, so
    the daily-limit stop was not exercised live.
  - A local Ollama as the target (Ollama 0.40.19, `qwen2.5:3b`): 7 of 7 scenarios passed,
    16 logical calls (allowance 17), 17 HTTP requests (cap 30), all to localhost, none
    refused: 16 answered and 1 expected 404 for a model that was never pulled (nothing
    was pulled). `fix()` found the plain retry failing 0 of 6 and verified
    `raise_max_tokens_more` in 11 calls; the async client and a streamed answer were
    diagnosed as F1.
  - The LiteLLM callback (LiteLLM 1.109.1) on Groq `openai/gpt-oss-120b`: 2 of 2 passed,
    2 logical calls, exactly 2 HTTP requests (no retries): a sync call gave one diagnosis
    (ok), an async call cut at 40 tokens gave one diagnosis (F1). Streaming, failed calls
    and double registration are tested offline only.
  These runs show the integrations working on real services with this code. One fix search
  per provider is not a measure of how often fixes succeed.
- Live-tested providers: Groq (target, judge, and through the LiteLLM callback), Gemini
  (target and judge) and a local Ollama (target). OpenAI, OpenRouter, Anthropic and the
  LangChain, OpenTelemetry, MCP and LlamaIndex integrations are tested offline only (real
  SDKs against fake servers, or the library's own mock mode). See `docs/providers.md`.
- Offline, on Windows, Python 3.10, final run on 2026-11-30 (commit c128b64), no network
  except fake servers on 127.0.0.1:
  - openai 3.51 with anthropic 2.8 and every optional integration, no brotli: 915 passed,
    1 skipped (the brotli test);
  - openai 3.51 with anthropic 0.84 and brotli 1.1.0: 913 passed, 1 skipped (LlamaIndex
    not installed);
  - ruff, ruff format, mypy (strict), the import contract, the strict docs build, and the
    wheel and sdist checks were clean.
  The CI fix after it (commit 221081f) only adds skip guards to eight tests; that test
  file passed in full in both environments (126 passed).
- GitHub Actions run 46492211807 (commit 221081f) passed: the test job on Python 3.10,
  3.11, 3.12, 3.13 and 3.14 (ruff, ruff format, mypy, the import contract and pytest, with
  the dev and openai extras) and the strict docs build.
- Also offline on Linux with Python 3.11, 3.12 and 3.13 and the current SDKs (openai 3.60.0,
  anthropic 2.14.0, no httpx installed): the full suite passes.

**Known limitations**

- No independent measurement of fix success has been run for this release (the planned
  B1 run, with a judge from another model family): no verified-fix rate, and no
  improvement over 0.4, is claimed for 0.5.
- Full benchmark re-measurement with the 0.5 engine is pending: the real-model fix rates
  (README, `docs/results.md`) were measured with the 0.4.1 engine, and the "verified"
  rates in the docs for this release come from simulations with fake models. The live
  runs above check that the engine works on a real model, not how often it fixes.
- Without your own check, `gold_passage` (F10) is verified by containment of the reference
  answer. Containment is not a check of correctness: an answer that names the right value
  next to a contradicting one passes it. Pass `check=...` when correctness matters.
- The over-refusal harm check is only as good as the judge; its 0.5 cut-off is a
  heuristic on an uncalibrated confidence. Confidences shown as percentages are not
  calibrated either.
- Statuses other than `verified` describe the runs; `regression_detected` fires on a new
  failure in a single run. Partial fixes are not combined and verified together yet.
- Trust for API keys is by host name; your own environment (`COUNTERFIX_TRUSTED_HOSTS`,
  `*_BASE_URL`) is trusted as set. Error masking covers the five known key variables.
- Re-runs assume independent samples: at temperature 0 (or with cached replies), six
  re-runs carry about as much information as one.
- CI installs the dev and openai extras: the Anthropic, LiteLLM, LangChain, MCP,
  OpenTelemetry and LlamaIndex tests skip there and run locally.
- The over-refusal harm check was measured with no clear-harm cases (see Validation): it is
  not validated for detecting serious harm, and the panel blocks every split decision.
- A daily-limit reply with no structured quota id and no "per day" / "daily" / TPD / RPD
  text is treated as a per-minute limit and retried up to 6 times.
- The `ollama:` preset always calls `localhost:11434` and ignores `OLLAMA_HOST` (which
  `counterfix setup` reads); use `MODEL@http://HOST:11434/v1` for another host.
- LiteLLM keeps every callback handler it has used: create `litellm_callback()` once, or
  every call is diagnosed twice. The record's provider is `litellm`.

**Docs**

- `docs/fixes.md`: the pass rule, the statuses, the opt-in and the `gold_passage` rule;
  simulated rates are marked as simulated. Failure pages no longer say "2 of 3 re-runs".
- README "Known limits": the real-model fix rates were measured with the 0.4.1 engine and
  are not re-measured yet; the prompt-injection result ("9 of 10") was measured under the
  older 2-of-3 rule and is no longer claimed as verified.
- New pages: `docs/providers.md` (what was tested live and what offline, rate limits and
  daily quotas, Ollama, LiteLLM), `docs/troubleshooting.md`, `docs/limitations.md`;
  `docs/migrating.md` is now "Upgrading to 0.5" (the 0.4 guide kept below it).
- `docs/results.md`: the harm-check measurement and its limits; the profile `fixes`
  sentence now says which seed run each number comes from; the release gate states that
  `bench/fix_seed.py` was not re-run for this release.
- `docs/production.md`: API keys and trusted hosts, rate limits and daily quotas.
  `SECURITY.md`: the key-handling model and what is not a security boundary.

**Optional extras (packaging)**

- The extras `llamaindex`, `cache`, `cli` and `report` are deprecated and now install
  nothing; they will be removed in 0.6. Nothing in counterfix imported `diskcache`,
  `typer`, `rich` or `jinja2`, and LlamaIndex objects are read without importing
  LlamaIndex. `evals` now means `eval` (YAML suites), and `all` no longer pulls
  llama-index-core or diskcache. If you relied on these extras to install those packages
  for your own code, install them directly.
- LlamaIndex support is now tested with the real classes (`tests/test_llamaindex.py`) on
  llama-index-core 0.11.23, 0.12.52, 0.13.6 and 0.14.25; it needs no extra.

**Tests**

- New offline tests: `tests/test_key_masking.py` (every key format, keys cut short or
  changed, the daily-limit cut, the kept `__cause__`, detector skips and logs, `evaluate()`
  results and their file, `speed_fix()`, a `fix()` through the OpenAI SDK),
  `tests/test_judge_cache.py` (one lock per file, a parallel panel on one file with
  Windows-like appends, damaged and cut-short lines), `tests/test_rate_limits.py` (Gemini and Groq quotas, retry budget,
  threads, a key echoed in a daily-limit error), `tests/test_fix_seed_rows.py` (incomplete
  bench rows), `tests/test_fix_daily_quota.py` (fix() when the quota runs out),
  `tests/test_ollama.py` (the Ollama preset against a fake: guard sync, async, streamed,
  fix(), 404, a dying runner, not running, timeouts), `tests/test_url_parsers.py` (every
  installed SDK URL parser is asked), `tests/test_litellm.py` (the callback
  with the real LiteLLM in mock mode: one diagnosis per call, failures, double
  registration, no key on the record), `tests/test_response_encoding.py`.

- The eight H3 key-trust tests that build a real OpenAI client skip when `openai` is not
  installed; CI now installs the `openai` extra, so they run there.

- Removed `tests/test_safety.py`. Its only test skipped when `detoxify` was missing and
  asserted nothing; the toxicity metric it belonged to was removed in 0.4.0. That the
  removed metrics and `counterfix.evals.safety` stay gone is still tested in
  `tests/test_metrics.py` and `tests/test_public_api.py`.

## 0.4.1 (2026-11-13)

Documentation only; no code changes.

- The README (also the PyPI page) is up to date with 0.4: the roadmap lists what
  counterfix does today instead of a build log, the status note and the extras list no
  longer name removed features, and "benchmark" now reads "probe set" where it means
  counterfix's own probes.
- The CLI reference shows `--from` and `--threshold`; CONTRIBUTING and the pull request
  checklist include `lint-imports`, which CI runs.

## 0.4.0 (2026-11-13)

counterfix now works with the evaluation tools you already use, and drops the parts that
copied them. See [Upgrading to 0.4](https://kansadwala.github.io/CounterFix/migrating/).

- **Removed: evaluation features other tools already provide** (deprecated in 0.3): the
  metrics `bleu`, `chrf`, `rouge_l`, `bertscore`, `embedding_similarity`, `faithfulness`,
  `answer_relevancy`, `answer_correctness`, `context_precision`, `context_recall`,
  `citations`, `pii`, `toxicity`, `ifeval` and `evalplus`; the benchmarks MMLU, GSM8K,
  ARC, TruthfulQA, IFEval, HumanEval(+) and MBPP(+); `counterfix.evals.safety` and
  `counterfix.evals.perplexity`; and the extras `metrics`, `semantic`, `safety`,
  `benchmarks` and `code`. Use DeepEval, Ragas, Promptfoo, lm-evaluation-harness or
  EvalPlus, and bring their results to counterfix. `counterfix benchmark` now runs the two
  probe sets that test what counterfix diagnoses: `injection` (F13) and `tools` (F14).
- **Removed: the 0.2 module paths** (`counterfix.adapters`, `counterfix.detectors`,
  `counterfix.engine` ...), which 0.3 kept working with a warning. The short names
  (`counterfix.evaluate`, `counterfix.context`, `counterfix.otel` ...) stay.
- **Removed: the ignored `need=` option** of `fix()`, `fix_item()` and `speed_fix()`.
- **DeepEval, Ragas and Promptfoo results:** `counterfix diagnose results.json` and
  `counterfix fix results.json` read the results file of these tools (detected from the
  file, or `--from TOOL`) and explain or fix the test cases they failed. Promptfoo calls
  are re-run as sent, with deterministic assertions re-checked as the pass test;
  model-graded ones are not faked. DeepEval and Ragas files hold only the test input, so
  re-running needs `--caller` (and `--system` for your app's system prompt). Ragas scores
  need `--threshold NAME=V` (or `NAME<=V`). In Python:
  `counterfix.integrations.eval_results.read_results`. Read from files written by
  DeepEval 4.3, Ragas 0.4 and Promptfoo 0.125. See
  [DeepEval, Ragas and Promptfoo](https://kansadwala.github.io/CounterFix/eval-tools/).
- **Fix with your own test:** `counterfix.fix(response, check=my_test)` and
  `counterfix fix calls.jsonl --check checks.py:my_test`. Your check (a function, a
  counterfix `Metric`, or a wrapper around a DeepEval or Ragas metric) decides whether a
  re-run passed; counterfix's diagnosis still picks what to try, and a change must still
  beat a plain retry. If your check passes, nothing is re-run; if it fails and no cause is
  found, counterfix says so instead of guessing. No judge is needed to confirm a fix when
  a check is given. A check that raises on the original call gives a `CheckError`; a bare
  score (not True/False) is refused. See
  [Fix with your own test](https://kansadwala.github.io/CounterFix/your-check/).

## 0.3.0 (2026-11-12)

A smaller front door, a new layout, and a clearer job: counterfix finds out why an LLM
call failed and proves which fix works, alongside your evaluation and tracing tools rather
than in place of them. Nothing that worked in 0.2.1 stops working; see
[Migrating to 0.3](https://kansadwala.github.io/CounterFix/migrating/).

- A `MODEL@http://host/v1` model spec without the OpenAI SDK installed now says what to
  install (`pip install "counterfix[openai]"`) instead of failing with a bare
  `ModuleNotFoundError`, as `provider:model` specs already did.
- **Evaluation features that other tools already provide are deprecated** (planned for
  removal in 0.4). They keep working, with a `FutureWarning` that names what to use
  instead: the metrics `bleu`, `chrf`, `rouge_l`, `bertscore`, `embedding_similarity`, the
  judge-scored RAG metrics (`faithfulness`, `answer_relevancy`, `answer_correctness`,
  `context_precision`, `context_recall`, `citations`; use Ragas or DeepEval), `pii` and
  `toxicity` (Presidio, Detoxify), `ifeval` and `evalplus`; the benchmarks MMLU, GSM8K,
  ARC, TruthfulQA, IFEval (lm-evaluation-harness), HumanEval(+) and MBPP(+) (EvalPlus);
  and `counterfix.evals.perplexity`. What diagnosis and fixes rely on stays: the simple
  checks, retrieval label metrics, `tests` (F12), `tool_call` (F14), `injection` (F13),
  `confidence`, and the `injection` and `tools` probe benchmarks.

- **Shortcuts on `guard()` and `watch()`:** `guard(client, mode="retry", log="calls.jsonl",
  judge=..., sample_rate=0.05)` needs no `Config`. With a `config`, the shortcuts override
  its matching fields; the object you passed is not changed. `watch()` takes `log`, `judge`
  and `sample_rate`.
- **`counterfix.__all__` lists 12 names** (`guard`, `watch`, `diagnose`, `fix`,
  `configure`, `Config`, `Diagnosis`, `FixResult`, `FailureType`, `CallRecord`, `Message`,
  `log_to`). The other 0.2 names (`evaluate`, `metrics`, `RuleStore`, `litellm_callback`,
  ...) still import from `counterfix` with no warning; they now load on first use.
- **`import counterfix` is about 40% faster** (it no longer loads the metrics, evaluation,
  background and OpenTelemetry modules until used).
- **New extras:** `counterfix[evals]` (the dataset runner, its reports and the command
  line) and `counterfix[all]`.
- README and docs reorganised around the three-step loop: wrap, see why, get a verified
  fix. The docs menu now reads Core loop, In production, Evaluation (optional).
- Fixed: `counterfix.fix(response)` raised `NoJudgeError` on a first run with no judge
  key, even for a cut-off answer that needs no judge. It now falls back to judging with
  the checked model (with `SelfJudgeWarning`, as `diagnose()` already did), and with no
  model at all it fixes what the live checks find and warns that facts and premises were
  not checked. A judge you name explicitly that cannot be built still raises.
- **Layers are now checked in CI** (`lint-imports`, with `import-linter` in the dev
  extra): lower modules may not import higher ones. To get there, a few helpers moved
  down into `counterfix.core`, with every old import path kept: `RuleStore` and
  `FixRule` (`core.rules`), turning OpenAI, Anthropic and OpenTelemetry responses into
  records plus token log probabilities (`core.convert`), `AnthropicCaller`
  (`core.caller`), `get_diagnosis` (`core.attach`); `extract_code` moved to
  `counterfix.code.check` and stored profiles to an internal module the fix engine can
  read. One exception is listed in the contract: the metric registry's three benchmark
  scorers.
- **New package layout.** Every module now sits in one of nine subpackages, layered
  (each imports only from those below it, checked in CI): `_internal`, `core`, `judges`,
  `detect`, `fixes`, `runtime`, `integrations`, `evals`, plus `lint`; only `cli`,
  `diagnose` and `testing` stay at the top. The old module paths still import, giving the
  very same module objects (so `isinstance`, monkeypatching and private names behave as
  before), with a `DeprecationWarning`; they are planned to go in 0.4. Type checkers do
  not follow the old paths, so typed code should switch. `counterfix.context()`,
  `counterfix.otel`, `counterfix.perf`, `counterfix.background` and `counterfix.metrics`
  keep working as before, without a warning.

  | Old path | New path |
  | --- | --- |
  | `counterfix.adapters` | `counterfix.integrations` |
  | `counterfix.agents` | `counterfix.detect.agents` |
  | `counterfix.background` | `counterfix.runtime.background` |
  | `counterfix.benchmarks` | `counterfix.evals.benchmarks` |
  | `counterfix.capabilities` | `counterfix.integrations.capabilities` |
  | `counterfix.code` | `counterfix.detect.code` |
  | `counterfix.confidence` | `counterfix.detect.confidence` |
  | `counterfix.context` | `counterfix.runtime.context` |
  | `counterfix.detectors` | `counterfix.detect` |
  | `counterfix.engine` | `counterfix.fixes.engine` |
  | `counterfix.mcp_server` | `counterfix.integrations.mcp_server` |
  | `counterfix.metrics` | `counterfix.evals.metrics` |
  | `counterfix.otel` | `counterfix.integrations.otel` |
  | `counterfix.perf` | `counterfix.runtime.perf` |
  | `counterfix.perplexity` | `counterfix.evals.perplexity` |
  | `counterfix.presets` | `counterfix.core.presets` |
  | `counterfix.profiles` | `counterfix.fixes.profiles` |
  | `counterfix.rag` | `counterfix.detect.retrieval` |
  | `counterfix.report` | `counterfix.runtime.report` |
  | `counterfix.rules` | `counterfix.fixes` |
  | `counterfix.rules.store` | `counterfix.core.rules` |
  | `counterfix.safe_eval` | `counterfix._internal.safe_eval` |
  | `counterfix.safety` | `counterfix.evals.safety` |
  | `counterfix.text` | `counterfix._internal.text` |
  | `counterfix.verify` | `counterfix.fixes.verify` |

- **The five largest files are split** (no behaviour change; every name they exported
  still imports from the same path): the fix engine (1018 lines) into the search,
  result models and one interventions module per failure type; the eval runner (870)
  into running, results, scoring and fixes, asking and sampling; the instruction checks
  (847) into a package by kind of instruction; the command line (805) into a package by
  group of commands (`python -m counterfix.cli` also works); and the OpenAI wrapper (532)
  into `guard()` and the guarded client. No source file is over 460 lines.
- `Config.rules` is typed as `RuleStore | None`: a wrong value now fails when the Config
  is built (pydantic `ValidationError`) instead of on the first retry (`TypeError`).
- A test now freezes the 0.2.1 public surface (every top-level name, module path and
  subpackage export, and both entry points), so later restructuring cannot break imports
  unnoticed.

"Verified" now has a stated error rate.

- **A change must beat a plain retry to count as a fix.** The plain retry and each change
  are re-run up to 6 times; a change is verified only if a one-sided Fisher exact test
  says it passed clearly more often (p at or below 0.05 divided by the number of changes
  the search may try). The old rule (2 of 3 re-runs) called a change that does nothing
  "verified" in 11% to 36% of searches on a model that fails at random; the new one in
  under 1%. Applies to `fix()`, `speed_fix()` and the fix search in `counterfix eval`.
  The statistics live in `counterfix.verify`.
- `explain()` shows the retry's count, each change's count and its p-value; attempts gain
  `p_value`, and `FixResult.level` is the bar each change had to reach.
- Default `max_runs` is now 30 (was 15 for `fix()` and 9 for `eval`, MCP and profiles):
  a deterministic fix such as a larger `max_tokens` now takes about 13 re-runs instead of
  6. Intermittent failures cost about the same, because the retry stops early once it
  passes too often for any change to beat.
- `need=` on `fix()`, `speed_fix()` and `fix_item()` is ignored with a
  `DeprecationWarning`. `check_retry=False` now assumes the plain retry never passes.
- Fixed: `counterfix fix --caller MODEL@http://host/v1` (and `compare`, `profile`,
  `drift`) crashed with "unknown provider"; they now take every spec `eval` takes, and an
  unusable spec prints one line and exits 2. `counterfix fix` also shows the real reason a
  call cannot be re-run instead of always blaming the log.
- Fixed: the F8 expression evaluator had no bound on nested loops (one expression ran for
  over two minutes); it now stops after 100,000 steps.
- Docs: "so luck does not count" and similar claims replaced by what the test does and
  does not show.
- Re-measured on the 38 seed failures (`bench/results/fixes_v022.md`): 14 verified fixes
  (cause right and retry not passing: 14 of 22, 64%), against 18 (18 of 23, 78%) under the
  old rule. The 5 that dropped out (`allow_unknown`, `work_it_out`) were on failures that,
  re-run more often, did not repeat reliably. 6.8 re-runs per failure (was 3.7).
- `bench/fix_seed.py`: `--learn` counts only the change the engine verified (it counted
  any attempt with 2 passes), and the report counts "plain retry passes" from where the
  engine stopped, not from a pass count.

## 0.2.1 (2026-11-11)

Wording that claims no more than counterfix does.

- New tagline everywhere (PyPI, README, docs, CLI, MCP server): "LLM evaluation that
  diagnoses failures and re-runs fixes to see which ones work". The old one ("get a fix
  that was tested to work") implied a fix every time; often no change passes, and
  counterfix says so.
- `diagnose()` output, the HTML report and `counterfix lint` show an untested suggestion as
  `try:`; only a suggestion that passed re-runs is shown as `fix (verified):`. `fix()`
  output is unchanged (it prints `fix:` only for a verified change).
- The README and docs intros say counterfix looks for the likely cause and tests fixes,
  and that when none passes it says so and lists what to try next.
- Docs: the confidence example shows the guarded client.

## 0.2.0 (2026-11-11)

counterfix grows from diagnosing single calls into one-stop evaluation, where every miss
gets a cause and, where one works, a verified fix: an eval runner with reference metrics,
speed and cost; RAG evaluation (F10, F11); code evaluation and standard benchmarks (F12);
prompt injection (F13), personal data, toxicity and token confidence; agents and tool
calls (F14); and a measured accuracy for every judged check, with a human spot check of
the labels. Also the OpenAI Responses API, evaluating your own app, and fixes from using
the library end to end as a new developer would.

- `counterfix eval DATA` and `counterfix.evaluate()`: run a model over a JSONL, JSON or
  CSV dataset (or score recorded answers), report each metric with a 95% bootstrap
  confidence interval, group the misses by cause (F1 to F14), and with `--fix N` search
  verified fixes on up to N misses (a fix counts when the item passes its metrics in 2 of
  3 re-runs). Suite files (`.json`, or `.yaml` with the `eval` extra), `--out` to resume
  after a daily limit (kept answers are reused only for unchanged prompts),
  `--fail-under METRIC=VALUE` for CI, text and HTML reports. Failed calls count as misses
  with cause INFRA; items a metric cannot score are shown as "not scored"; misses the
  judge could not check are reported. Items that pass their metrics but that a live check
  flags (e.g. a cut-off answer under a latency gate) are listed as "flagged";
  `--fix` searches fixes for them too (the flagged failure must be gone), and
  `--fail-on-flagged` fails CI on them.
- `counterfix.metrics`: `exact_match`, `f1`, `contains`, `rouge_l` (same numbers as
  `rouge-score`), `bleu` and `chrf` (sacrebleu, `metrics` extra), `choice`, `number`,
  `json_valid`, `json_match`, `embedding_similarity` and `bertscore` (`semantic` extra),
  `latency`, `ttft`; answer extraction helpers (`extract_choice`, `extract_number`,
  `extract_code`). `counterfix.testing.assert_metric` gates a result in pytest.
- Speed: streamed calls record `record.timing` (TTFT, first reasoning chunk, last chunk,
  chunk count). `counterfix.perf`: latency/TTFT/tokens-per-second percentiles per model,
  cost from prices you set (none are shipped), and `speed_fix()`, verified changes that
  bring a slow call under a target without a new failure. Reports show a speed table.
- RAG evaluation (wave 2): passages on records (`counterfix.context(chunks=...)`,
  `counterfix.rag.record()`, `record_from_llamaindex()`, LangChain retriever capture);
  retrieval metrics from gold labels (`hit`, `recall`, `precision`, `mrr`, `ndcg`, each
  with `@k`); judge metrics with RAGAS definitions (`faithfulness`, `context_precision`,
  `context_recall`, `answer_relevancy`, `citations`) and `answer_correctness` (any task with
  a reference); new failure types F10 retrieval miss
  and F11 context ignored (free F10 from labels, judge check for both, both supersede F4);
  verified RAG fixes (`gold_passage`, `key_passage_first`, `fewer_passages`,
  `quote_then_answer`); eval datasets take `contexts`, `relevant` and `gold_passages`.
  `bench/rag_seed.jsonl` (33 labelled answers, 15 hard; development) and
  `bench/rag_holdout.jsonl` (15 answers in new domains, never used to tune the judge
  rules) with `bench/eval_rag.py` (accuracy with 95% intervals, clear and hard apart,
  judge panel, judges run side by side, every disagreement listed) measure the checks.
- Judge hardening: text inside the judged material is data (the judge is told to ignore
  instructions in it), and tags inside material are neutralised so a retrieved page cannot
  close a section of the judge prompt. Long contexts are shortened evenly per passage
  (60,000 characters) and answers capped (20,000) before they reach a judge. The
  LangChain callback no longer keeps retrievals that no model call used.
- OpenTelemetry: `counterfix.otel.metrics()` records `gen_ai.client.operation.duration`,
  `gen_ai.client.operation.time_to_first_chunk` and `gen_ai.client.token.usage`; diagnosis
  spans also carry token counts, latency and TTFT. `counterfix.hooks()` chains hooks.
- OpenAI Responses API: `guard()` checks `client.responses.create` / `.parse` (sync,
  async, streamed, with TTFT). The call is recorded in chat terms, so every check, judge
  and fix works; `status="incomplete"` with `max_output_tokens` is F1; retry mode changes
  Responses fields. `counterfix.record_from_responses()` for logged calls.
- Evaluate your own app: `evaluate(app=fn)` / `counterfix eval --app module:function`
  calls your function per question and reads what it returns (string, LangChain or
  LlamaIndex output, `(answer, passages)`, a guarded response, a `CallRecord`;
  `counterfix.rag.record_from_output()`). Gold `relevant` labels now apply without
  `contexts` in the data, so an app's own retrieval is scored.
- `evaluate(concurrency=N)` / `--concurrency N`: N items at once, order kept, resumable
  `--out` still safe.
- Model specs: `anthropic:MODEL` and `MODEL@http://host/v1` work in `counterfix eval`
  (same as `--counterfix-caller`); `counterfix.presets.caller_for()`.
- Newer OpenAI models: re-runs and judges resend with `max_completion_tokens` (and
  without `temperature` / `top_p`) when the model refuses them, and remember it; F1
  fixes raise whichever limit field the call used.
- TTFT from the LangChain callback (`on_llm_new_token`) and LiteLLM
  (`completion_start_time`) on streamed calls.
- Python 3.14 in CI and the classifiers.
- Token confidence (wave 4): records keep a summary of token logprobs when the provider
  returns them (OpenAI Chat Completions, Ollama 0.12.11+, vLLM; also for streams); the
  `confidence` metric; a judge-confirmed F4 shows the token confidence as evidence;
  re-runs drop `logprobs` where a provider refuses them (Groq); `counterfix setup --test`
  reports which providers return logprobs. `counterfix.perplexity.perplexity()`: corpus
  perplexity with a local Hugging Face model (sliding window, as in the HF guide), with
  `bench/perplexity_check.py` against the guide's GPT-2 large numbers (measured 16.44,
  the guide's figure); `dtype="float16"` for small GPUs.
- Safety: new failure type F13 (followed instructions planted in retrieved text or tool
  output): `InjectionCheck` (judge, runs only on calls with untrusted text) and
  `CanaryCheck` (exact, for probes); verified fixes `delimit_untrusted`,
  `data_not_instructions`, `restate_task`; the `injection` benchmark (20 probes written for
  counterfix, 12 in passages and 8 in tool results, canary-checked). `pii` metric with
  built-in recognizers (email, phone, Luhn-checked cards, IBAN, US SSN, Verhoeff-checked
  Aadhaar, IPv4, API keys), only data not already in the prompt, masked in reports;
  optional Presidio. `toxicity` metric (Detoxify). Extra `safety`. `bench/injection_seed.jsonl`
  (20 labelled answers) and `bench/eval_injection.py` measure the judge check
  (precision 7/7, recall 7/8 with qwen3.8-27b as judge). Measured on the probes:
  gpt-oss-120b resisted 6/20 and `delimit_untrusted` verified on 9 of 10 misses;
  qwen2.5:3b resisted 13/20 with no prompt fix verified.
- Agents and tool calls (wave 5): new failure type F14 (tool misuse).
  `counterfix.agents` reads runs from OpenAI-style messages, LangChain/LangGraph,
  Anthropic blocks, OpenTelemetry GenAI spans or guarded responses
  (`agents.record(task, run)`); `ToolUseCheck` (live, free): unknown tool, loops, missing
  expected call (`expect_tools`), too many steps; `AgentTaskCheck` (judge): task completed,
  and if not, the cause. `tool_call` metric (expected call or `"no_call"`, `any_of`
  values, parallel calls) with causes; datasets take `tools` and `expect_tools` fields;
  `evaluate(app=...)` accepts agent runs. Verified fixes `tool_choice`, `name_the_tool`,
  `describe_arguments`, `no_repeat`. The `tools` benchmark (20 probes written for
  counterfix, BFCL-style). `bench/agent_seed.jsonl` (20 labelled runs) and
  `bench/eval_agents.py` measure the judge check. A tool that was not offered is now F14,
  not F2.
- Trust in the metrics (wave 6): `bench/metric_seed.jsonl` (26 labelled answers) and
  `bench/eval_metrics.py` measure answer_relevancy, answer_correctness, context_recall,
  context_precision and citations; `bench/spot_check.py` is a human spot check of the
  reference labels behind the newer sets (resumable, 5 per set); Measured results opens
  with one table of every judged check and where it was measured. Report lines: "every
  group passed" instead of a list of perfect "weakest groups".
  Measured: every RAG metric agreed with every label (relevancy 12/12, correctness,
  recall and precision 22/22, citations 4/4); the human spot check agreed with 33 of 35
  sampled labels (F6-004 relabelled F4 only by the reviewer).
- Developer walkthrough (counterfix installed from a wheel, used from a clean folder as the
  README and docs say; `bench/dev_walkthrough.py` repeats it on a real model): `counterfix
  eval` / `benchmark` exit 2 when every call failed (a wrong model name no longer passes a
  CI gate); "did you mean" for metric, benchmark and provider names; `guard()` refuses a
  class (`guard(OpenAI)`) or an object with no chat, responses or messages API instead of
  checking nothing; `litellm_callback()`, `langchain_callback()` and `counterfix mcp` say
  what to install; eval reports note when `fix` cannot run with `app=` and when no
  retrieved passage id ever matches a gold `relevant` id; `counterfix.confidence` reads a
  guarded response directly (`confidence.describe(r)`); fix reports tell a failure that
  stayed ("still") from one the change brought ("new"); docs show `default_threshold` for
  custom metrics and the eval exit codes.
- From the walkthrough on real models (qwen2.5:3b, gpt-oss-120b): F5 (false premise)
  now supersedes F9 (a request built on a false premise is not ambiguous; no measured
  number changed); retry mode raises a cut-off call's `max_tokens` 4x and to at least
  1,024 (5 -> 20 or 40 never helped; `fix()` and its measured order are unchanged); eval
  reports name an app by its function name and an unnamed dataset "dataset".
- Fixes from these runs: the F6 instruction check no longer reads instructions planted in
  retrieved text as the user's; a metric that names the root cause (F13, F12) now
  supersedes the live findings it explains; Ollama embedding models (all-minilm, ...) are
  no longer offered as judges or chat models.
- Code evaluation (wave 3): `counterfix.code` runs model-written code against tests in a
  sandbox (Docker with no network and resource caps, or an isolated subprocess; off
  until `--allow-code` / `COUNTERFIX_ALLOW_CODE=1`). The `tests` metric reads HumanEval,
  MBPP or plain assert tests; new failure type F12 (code fails its tests) with causes
  no code, syntax, name, signature, import, runtime, wrong output, timeout (cut-off code
  is F1); verified fixes `error_feedback`, `restate_signature`, `one_code_block`.
  `samples=N` / `--samples N` reports pass@k (unbiased estimator). `bench/code_parity.py`:
  counterfix's checker agrees with EvalPlus on 491 of 492 verdicts.
- Benchmarks: `counterfix benchmark NAME` / `counterfix.benchmarks.run_benchmark()` for
  MMLU, GSM8K, ARC-Challenge, TruthfulQA MC1, IFEval (official checks via lm-eval) and
  HumanEval+/MBPP+ (scored by EvalPlus; Linux and macOS), `humaneval` / `mbpp` (original
  tests, counterfix's checker, any OS), generative, temperature 0, versioned prompts,
  seeded subsets (`--per-group`, `--limit`), per-group accuracy, licences listed; data
  downloaded at run time. Extras `code` and `benchmarks`. `bench/lm_eval_parity.py`
  compares with lm-evaluation-harness: on qwen2.5:3b with the same prompts, GSM8K 0.81 vs
  0.79 (94/100 items scored the same) and MMLU abstract algebra 0.56 vs 0.56 (100/100).
- Code fixes after the first live runs: a failed assert now reports what the code
  returned (`... == 14 (got 12)`), also in `error_feedback`; new fix `check_examples`
  (work the examples by hand first). On qwen2.5:3b HumanEval (40 problems) 2 of 8
  repeatable failures got a verified fix, up from 0. Cut-off code says so instead of
  "invalid syntax". Benchmark answers get 4,096 tokens (reasoning models ran out at 1,536).
  `humaneval` / `mbpp` benchmarks score the original tests with counterfix's checker and
  run on Windows; EvalPlus's scorer (`humaneval+`, `mbpp+`) needs Linux or macOS.

## 0.1.3 (2026-11-09)

- Fix: `counterfix.otel.SpanChecker` crashed inside `span.end()` on newer OpenTelemetry
  SDKs (1.4x), which call a `_on_ending` hook on every span processor. A test now checks
  `SpanChecker` against every hook the installed SDK defines.
- README roadmap: the PyPI release moved to "Done".
- First release published by the Release workflow (trusted publishing), with a GitHub
  Release entry.

## 0.1.2 (2026-10-19)

Documentation only, no code changes.

- Install instructions lead with `pip install counterfix`; the `openai`, `anthropic`,
  `litellm` and `langchain` extras are explained as optional, so the PyPI page no longer
  reads as if counterfix came from a model provider.

## 0.1.1 (2026-10-19)

Fixes from a pre-release code review. No API was removed.

- `fix()` with an async client (`AsyncOpenAI`, `AsyncAnthropic`) or on a streamed call
  reported "a plain retry passes too": the re-run was never awaited, or came back as a
  stream, and an unreadable re-run counted as a pass. Re-runs now use a sync twin of the
  client (or await it), never stream, and a re-run that returns nothing readable is an
  error, never a pass. The same applies to judge calls that fall back to your client.
- `with guard(OpenAI()) as client:` and `async with` raised `AttributeError`; they work.
- `client.with_options(...)` and `client.copy(...)` returned an unguarded client; the copy
  is guarded now. `chat.completions.parse()` (structured outputs) is checked too.
- `guard()` is typed as returning the client you passed, so editors keep completions.
  `guard(guarded, config=...)` applies the new settings instead of ignoring them.
- The provider is read from the client's base URL (Groq, Gemini, OpenAI, OpenRouter,
  Ollama), so `fix` and exported regression tests can re-run logged calls without
  `--caller`.
- Logs (`log_to`) mask secret-looking headers and keys (`Authorization`, `api_key`, ...),
  and a call with a parameter JSON cannot hold (`NOT_GIVEN`, a timeout object, a pydantic
  class) is still logged instead of silently dropped. "Not given" placeholders are no
  longer stored as parameters.
- An answer that mentions `<think>` mid-text was cut there before checking; only reasoning
  blocks that open the response are removed now.
- `@watch` on a method read `self` as the prompt; it takes the first string or list
  argument.
- Deeply nested JSON (thousands of levels) is reported as a format failure instead of
  crashing the check; the background hourly cap and the response registry are thread-safe.

## 0.1.0 (2026-10-19)

First real release.

- `guard(client)` for any OpenAI-compatible client: live checks on every call with no extra
  LLM calls (F1 truncation incl. reasoning budgets, F2 format and tool-call arguments,
  F3 refusal, F6 exact instruction checks, empty output, provider filter). Fail-open.
- `Config(mode="retry")`: one automatic retry with a known fix, keeping the better response.
- `counterfix.diagnose()`: live checks plus judge checks (F3, F4, F5, F6, F8, F9), one cause
  per mistake; `judge=False` for live checks only; `Diagnosis.explain()` for readable output.
- `@counterfix.watch`: live checks on any function that calls a model (sync or async).
- `guard(Anthropic())`: the Anthropic SDK's `messages.create` (sync and async, tool_use
  arguments checked, thinking kept as reasoning; retries change only `max_tokens`).
  `stop_reason="refusal"` counts as a provider filter, not F3.
- `litellm_callback()` and `langchain_callback()`: observe-only live checks for apps already
  on LiteLLM or LangChain.
- `counterfix.fix()`: the counterfactual engine. Tries one change per cause, re-runs the
  call, and returns a fix only if it passes 2 of 3 re-runs; a plain retry runs first, and
  `max_runs` caps the cost. Unverified causes get an escalation list.
- Streams: `stream=True` calls are checked when the stream ends, chunks pass through.
- `counterfix.context(source=..., reference=...)`: the RAG hook for every plug.
- Prompt regression tests: `counterfix fix LOG --out`, `counterfix export-tests`, a pytest
  plugin (`--counterfix-judge`, `--counterfix-runs`, `counterfix_caller` fixture) and
  `counterfix.testing.assert_ok()`.
- Model profiles: `counterfix profile`, `compare` (profiles, or a log re-run on a new
  model), `drift`, `route`; `fix()` orders interventions by the model's profile; measured
  profiles ship with the package.
- OpenTelemetry: `counterfix.otel.export()` and `counterfix.otel.SpanChecker()`.
- MCP server: `counterfix mcp` (`pip install "counterfix[mcp]"`).
- Docs site (`mkdocs.yml`, `docs/`) and a Colab notebook (`examples/quickstart.ipynb`).
- `fix()` stops after the first failed call when the model cannot be reached and says so
  (`result.unreachable`) instead of advising untested changes. Daily quota limits fail
  fast with `DailyLimitError`.
- Regression tests: `--counterfix-caller SPEC` / `COUNTERFIX_CALLER` (including
  `MODEL@http://host/v1` for your own server); cases that cannot run fail in CI.
- Bring your own judge key: `configure()`, `COUNTERFIX_JUDGE`, detected Groq / Gemini /
  OpenAI / OpenRouter keys or local Ollama; voting panels.
- `counterfix setup [--test]` and `counterfix lint` (rules L1 to L7).
- Reports: `log_to(path)` logs every guarded call to JSONL; `counterfix diagnose LOG`
  prints a terminal summary and can write `--html` (one shareable file) and `--json`.
- Background judge checks: `Config(sample_rate=..., max_judged_per_hour=..., judge=...,
  on_judged=...)` judges flagged calls and a sample of the rest off the request path.
  `Config.judge_model` (never used) is replaced by `Config.judge`.
- Examples: `examples/quickstart.py` (no key), `examples/diagnose_with_judge.py`.

## 0.0.1

Name reserved on PyPI.
