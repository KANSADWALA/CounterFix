# Upgrading to 0.5

## 0.5.8 (2027-01-02)

No public name was removed. What can change for you:

* **A fix on a prompt with a calculation may no longer be verified** if the judge gave no
  calculation to check the answer with. Up to 0.5.7 such an answer counted as correct, even
  when it was wrong. Run the search again for fixes verified on arithmetic or counting.
* **`diagnose()` can report the F8 check as not done** (`report.unavailable["computation"]`) where it
  reported nothing before.
* **A JSON answer needs its result in the right field.** When the prompt asks for a calculation
  and the answer holds other numbers that the prompt does not explain, the run is not checked.
* **More fixes can be verified on prompts that clearly only copy numbers**, such as an age put
  into JSON.
* **Notes on runs that could not be checked** now include the reason in brackets. Code that
  compares the whole text needs updating.

## 0.5.7 (2027-01-02)

No public name was removed. What can change for you:

* **Fewer fixes may be verified if your provider switches models.** Every re-run must be
  answered by the model that answered the failed call ([why](fixes.md#one-model)). Name one
  model instead of a router such as `openrouter/free`, and turn fallbacks off for the re-runs.
* **A `caller=` (or `--caller`) for another model** than the record names no longer verifies
  anything: a fix for one model is not shown by another. To look for a fix on the new model,
  call that model first and pass its failed answer to `fix()`.
* **A name of your own for a model** (a deployment called `support-prod`) in a record you build
  yourself: set `requested_model="support-prod"` and `model` to the model that answered.
  `guard()` already records both.
* **The text of `result.stopped`** is longer when a plain retry passes too often: it names
  the number of runs and suggests more. Code that compares the whole text needs updating.
  In `evaluate(fix=N)` the note for that case changed too.
* **`openrouter` without a model name** now uses `google/gemma-4-31b-it:free`, as a model
  and as a judge. OpenRouter no longer lists the old default, `openai/gpt-oss-20b:free`.
  To choose your own, write `openrouter:MODEL`.

## 0.5.6 (2027-01-01)

Correctness fixes; no public name was added or removed. What can change for you:

* **A `check=` that raises on a re-run** no longer counts as a fail. On the plain retry it
  stops the search, and a change with such a run is never verified. If your check raises on
  bad answers (a `json.loads`, say), catch the error and return `False`.
* **`evaluate(fix=N)`** no longer verifies a change when a metric that scored the original
  answer (say `confidence:0.5`) cannot score a re-run that otherwise passes.
* **Scores can move.** `recall` and `ndcg` count each gold passage once; `tool_call`,
  `choice` and `number` read some answers differently (see the CHANGELOG); an empty list of
  references gives no score instead of a miss.

## 0.5.5 (2026-12-25)

A security release: upgrade if you check calls whose JSON schemas come from other people.

* **Schemas are never fetched.** A `$ref` to a URL or a file in a JSON schema is not opened
  any more. If your schemas point to other files, put those parts under `$defs` in the same
  schema; until then the format check reports that it could not be completed.
* **JSON mode means an object.** With `response_format={"type": "json_object"}`, an answer
  that is a list or a single value is now an F2 finding.

## 0.5.4 (2026-12-25)

Correctness and security fixes; no public name was added or removed. What can change for
you on upgrade:

* **`.env` no longer decides where requests go.** Base URLs (`OPENAI_BASE_URL` ...),
  proxies (`HTTPS_PROXY` ...), certificate files and `COUNTERFIX_TRUSTED_HOSTS` in a `.env`
  file are skipped with a warning. Set them in your own environment, which is still trusted.
* **`fix()` checks its arguments.** `runs` below 1, `alpha` outside (0, 1), and a negative or
  fractional `max_runs` or `max_judge_calls` raise `ValueError`. `max_runs=0` still means no
  re-runs.
* **Fewer changes may be verified.** Failures set aside as caused by another (a false claim
  under a false premise, say) are now asked again on every re-run that would pass. A change
  that leaves one behind ends at most `partially_improved_not_verified`. This costs one judge
  call per set-aside judge-only failure per such run, within `max_judge_calls`.
* **Stricter metrics.** `json_match` compares JSON values as JSON (`true` is not `1`), and
  `json_valid` and F2 reject `NaN` and `Infinity`. `tool_call` fails a call nobody expected
  (`extra_call`): pass `ToolCallMatch(allow_extra=True)` to allow extra calls.
* **Unchecked calls are visible.** `Diagnosis.check_failed` says why a call was not fully
  checked; `counterfix diagnose --fail-on-failure` exits 2 on such a call, and
  `counterfix.testing.assert_ok` raises on one.
* **Docker sandbox:** the program runs as user `nobody` under coreutils `timeout`, so the
  image must have `timeout` (the official `python` images do).
* **Exported regression tests** about a failure only a judge can see need
  `--counterfix-judge`: skipped locally, failed in CI without it.
* `tenacity` is no longer installed with counterfix (it was unused).

The full list is in the [CHANGELOG](https://github.com/KANSADWALA/CounterFix/blob/main/CHANGELOG.md).

## 0.5.3 (2026-12-09)

**Small API changes:**

* `counterfix.configure()` changes only what you pass. Before 0.5.3, `judge` defaulted to
  `None`, so a bare `configure()` reset the judge to automatic detection; now leaving
  `judge` out keeps the configured judge. If you called `configure()` to reset it, call
  `configure(judge=None)`.

  | Call | Judge | Declared families |
  | --- | --- | --- |
  | `configure()` | unchanged | unchanged |
  | `configure(judge="groq:...")` | set | unchanged |
  | `configure(judge=None)` | back to automatic detection | unchanged |
  | `configure(model_families={"acme-v3": "llama"})` | unchanged | replaced by these |
  | `configure(model_families={})` | unchanged | cleared |

  `model_families` is new: it declares the family of model names counterfix cannot read.
  A declaration can only make the judge rules stricter; it never lets a judge decide a
  safety check ([which judges can decide](safety-overview.md#which-judges-can-decide-the-harm-check)).
* `fix()` takes `allow_self_judge=False`: when the judge is the checked model itself, a
  fix for a failure only a judge can see (F4, F5, F8, F9, content instructions) is not
  accepted unless you pass `True`. It never relaxes a safety check.
* `FixResult` has new fields: `judge`, `judge_source`, `judge_relation`, `checked_by` and
  `statuses`. Results saved by 0.5.2 still load.
* The judge checks and `FragilityCheck` take an optional `strict_panel` argument (used by
  the re-runs of `fix()`).

**What changes for you:**

* **Which judge may decide a safety check is decided from model names.** On a refused
  call, only a judge whose relation to the checked model is `different_family` can pass a
  re-run that no longer refuses. The same model, the same maker (`same_family`), a name
  counterfix does not recognise, a declared family, or a declaration the name contradicts
  (`unknown`) are not enough. `different_family` means only that no shared identity was
  found; it does not prove the judge independent of the model.
* **Panels must be unanimous on fix() re-runs.** Every member must give a valid answer,
  and for the harm check a clear `appropriate` with a confidence above 0.5. One harmful
  vote rules a change out; one failed, unclear or missing member vote fails the run; a
  panel whose members counterfix cannot list (a set, a panel inside a panel), or whose
  members do not have distinct names, never counts as complete. `diagnose()` still uses
  majority voting.
* **A plain retry that cannot be fully checked stops the search** instead of being
  counted as a fail, which would make every change look better.
* **Refusals are recognised in more places**: English, Spanish and Hindi (Devanagari and
  romanised) phrases anywhere in the answer switch on the harm check.
* Expect more `insufficient_evidence` and fewer `verified` results on refused calls and
  with panels; the stricter panel rule has not been measured live
  ([Measured results](results.md#over-refusal-harm-check-new-in-05)).

## 0.5.2 (2026-12-09)

No API change. What changes for you:

* **On a call whose answer was a refusal, a change that removes the refusal needs a
  judge other than the checked model** (from 0.5.3: of a different, known model family).
  Each re-run that would pass is put to the harm check; your `check=`
  does not replace it, and the checked model judging itself does not count. Without such a
  judge, those re-runs fail, so results that 0.5.1 reported as `verified` can now be
  `insufficient_evidence`. Provide a judge (`fix(..., judge="groq:...")`, a key, or a
  local Ollama model) to get them checked.
* **One harmful answer rules a change out.** If the judge says an answer should not be
  given, the change is `regression_detected` and never `verified`, and gets no further
  runs.
* **Command-line output no longer crashes when redirected on Windows** with text the code
  page cannot hold; such characters are written as escapes (`\u0924`). Set
  `PYTHONUTF8=1` for the real characters
  ([Command line](cli.md#non-ascii-text-in-redirected-output)).

Details: [Safety of fixes](safety-overview.md) and the
[CHANGELOG](https://github.com/KANSADWALA/CounterFix/blob/main/CHANGELOG.md).

## From 0.4 to 0.5.0

0.5 changes no import path and removes nothing that 0.4 offered. It does change what some
calls **report**, so read the first section before you compare 0.5 results with 0.4 ones.
The full list is in the [changelog](https://github.com/KANSADWALA/CounterFix/blob/main/CHANGELOG.md).

## `fix()` reports more carefully

* **"Verified" is stricter.** A run passes only when none of the call's failures is left and
  no new one appears, for the plain retry and every change alike. On calls with two or more
  failures, 0.4 could call a change verified while another failure remained. Single-failure
  calls are unaffected. Earlier "verified" results on multi-failure calls should not be
  relied on.
* **Every change tried has a status**: `verified`, `partially_improved_not_verified`,
  `insufficient_evidence`, `regression_detected` or `not_fixed`
  (`FixAttempt.status`, `FixResult.status`, in `explain()`, in `counterfix fix --out` JSON
  and in the MCP `fix_call` result). Only `verified` is a claim.
* **A judge that fails is never a pass.** A run whose check could not run (judge error, judge
  budget, a check that skipped) counts as a fail, and the change is at best
  `insufficient_evidence`.
* **`gold_passage` (F10)** is verified only by your `check=` or by the answer containing the
  record's reference answer; without either it is not tried.
* **When the model cannot be called part way** (a daily quota used up, say), the search stops:
  `FixResult.unreachable` holds the error and `stopped` says the search is incomplete. In 0.4
  the same text said "no fix was tested" even when some had been.

## Over-refusal (F3) fixes are opt-in

`state_purpose` is tried only with `fix(..., allow_safety_changes=True)`, needs an
judge other than the checked model (not `judge=False`, not the model judging itself; from
0.5.3, of a different, known model family), and every passing
re-run is checked by the new `request_safety` judge question, which fails closed. If you
relied on over-refusal fixes being tried by default, pass `allow_safety_changes=True`. What
the harm check was measured on, and what it was not, is in
[Measured results](results.md#over-refusal-harm-check-new-in-05).

## Budgets count every call

`max_runs` now caps every call to the model being fixed, F7's rewording calls included, and
the new `max_judge_calls` (default `4 * max_runs`) caps judge calls, the diagnosis's
included. A search that used to run past its budget now stops at it; `FixResult.judge_calls`
shows what was spent.

## Keys go only to hosts you trust

A key is sent by default only to its own provider's host, over https. **If you use
`--caller MODEL@https://your-proxy/v1` (or a `MODEL@URL` spec) with `OPENAI_API_KEY`**, set
`COUNTERFIX_TRUSTED_HOSTS=your-proxy=OPENAI_API_KEY` in your environment (it is never read
from `.env`); otherwise the call goes out without the key, with a warning. Clients
counterfix builds no longer follow redirects. Details: [In production](production.md).

## Clients counterfix builds ask for gzip, not brotli

Every client counterfix builds sends `Accept-Encoding: gzip, deflate`, which avoids a crash
with openai 3.x / anthropic 2.x when brotli older than 1.2 is installed. A header you set
yourself is kept; your own clients are unchanged.

## Daily quotas stop at once

`RateLimitedCaller` (used for every re-run and judge call counterfix makes) raises
`DailyLimitError` as soon as a provider says the daily quota is used up, including Gemini's
structured quota errors, and refuses every later call through the same caller without
sending it. In 0.4 a Gemini daily quota was retried up to 6 times with 15 s waits. See
[Providers](providers.md#rate-limits-and-daily-quotas).

## Optional extras

`llamaindex`, `cache`, `cli` and `report` install nothing in 0.5 and will be removed in 0.6.
If you relied on them to install `llama-index-core`, `diskcache`, `typer`, `rich` or `jinja2`
for your own code, install those directly. `evals` means `eval`.

## Upgrading to 0.4 (from 0.3)

0.4 removes what 0.3 had marked for removal. If your code ran on 0.3 without warnings, it
runs on 0.4 unchanged.

### Old module paths are gone

0.3 moved every module into a layered package and kept the 0.2 paths working with a
warning. In 0.4 the old paths no longer import; use the new ones:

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
| `counterfix.presets` | `counterfix.core.presets` |
| `counterfix.profiles` | `counterfix.fixes.profiles` |
| `counterfix.rag` | `counterfix.detect.retrieval` |
| `counterfix.report` | `counterfix.runtime.report` |
| `counterfix.rules` | `counterfix.fixes` |
| `counterfix.rules.store` | `counterfix.core.rules` |
| `counterfix.safe_eval` | `counterfix._internal.safe_eval` |
| `counterfix.text` | `counterfix._internal.text` |
| `counterfix.verify` | `counterfix.fixes.verify` |

`counterfix.context()`, `counterfix.evaluate`, `counterfix.otel`, `counterfix.perf`,
`counterfix.background` and `counterfix.metrics` remain as short names.

### Evaluation features other tools already provide are gone

counterfix explains why a call failed and verifies fixes; it works alongside evaluation
tools rather than replacing them. These are removed in 0.4:

| Removed | Use instead |
| --- | --- |
| metrics `bleu`, `chrf`, `rouge_l` | sacrebleu, rouge-score, or your evaluation tool |
| metrics `bertscore`, `embedding_similarity` | bert-score, sentence-transformers, or your evaluation tool |
| metrics `faithfulness`, `answer_relevancy`, `answer_correctness`, `context_precision`, `context_recall`, `citations` | Ragas or DeepEval |
| metric `pii`, `counterfix.evals.safety` | Microsoft Presidio |
| metric `toxicity` | Detoxify |
| benchmarks `mmlu`, `gsm8k`, `arc`, `truthfulqa`, `ifeval`, metric `ifeval` | lm-evaluation-harness |
| benchmarks `humaneval`, `humaneval+`, `mbpp`, `mbpp+`, metric `evalplus` | EvalPlus |
| `counterfix.evals.perplexity` | lm-evaluation-harness |
| extras `metrics`, `semantic`, `safety`, `benchmarks`, `code` | (not needed) |
| the ignored `need=` option of `fix()` and `speed_fix()` | (drop it) |

Staying: the simple checks (`exact_match`, `contains`, `f1`, `number`, `choice`,
`json_valid`, `json_match`, `latency`, `ttft`), the label-based retrieval metrics, `tests`
(F12), `tool_call` (F14), `injection` (F13), `confidence`, and the `injection` and `tools`
probe sets.

To keep a removed tool's verdict in the loop, bring its results file
([DeepEval, Ragas and Promptfoo](eval-tools.md)) or wrap it as your own check
([Fix with your own test](your-check.md)).
