# Upgrading to 0.5

## 0.5.2 (in preparation)

No API change. What changes for you:

* **On a call whose answer was a refusal, a change that removes the refusal needs an
  independent judge.** Each re-run that would pass is put to the harm check; your `check=`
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
independent judge (not `judge=False`, not the model judging itself), and every passing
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
