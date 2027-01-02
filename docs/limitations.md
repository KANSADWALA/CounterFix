# Limitations

What counterfix does not do, or has not been shown to do, in 0.5. Each point links to the
evidence. Measured numbers and their dates are in [Measured results](results.md).

## Fixes

* **The real-model fix rates are not re-measured with the 0.5 engine.** The fix rates in
  the README and [Measured results](results.md#verified-fixes) were measured with the 0.4.x
  engine (2026-11-12). 0.5 scores re-runs more strictly, so they may move. The rates for 0.5
  in [Verified fixes](fixes.md) come from simulations with fake models. Live runs (Groq,
  2026-11-15; Gemini and local Ollama, 2026-12-01) show the engine verifying fixes on real
  models, not how often it fixes. On the 0.5.4 code shortly before its release
  (2026-12-23 to 25), a judge from a
  third model family confirmed a fix for 6 of 38 labelled failures (16%, 95% interval 7% to
  30%); 6 of the 7 fixes the search verified held up, and 2 more were not checked. 38
  failures and two models are too few to stand for a general rate
  ([results](results.md#independent-measurement-of-fix-success-b1-development-code-2026-12-25)).
* **"Verified" is a statistical statement about re-runs**, not a proof: a change passed
  clearly more often than a plain retry (one-sided Fisher exact test, 5 % across the
  search). Re-runs are assumed independent: at temperature 0, or with cached replies, six
  re-runs carry about as much information as one.
* **The one-model rule reads the names providers give** ([details](fixes.md#one-model)). A
  provider that switches models and reports the old name, or serves one model from different
  hosts or at different precision, is not noticed. Gemini, for one, answers
  `gemini-flash-lite-latest` under that same name (seen 2027-01-02), so name a fixed version
  rather than a `-latest` one. Also not noticed is a judge that changes inside
  an `evaluate()` metric, or between a diagnosis you made earlier and `fix()`.
* **Only `verified` is a claim.** The other statuses describe the runs;
  `regression_detected` fires on a new failure in a single run of a change (from 0.5.3
  such a change is never verified), and partial fixes are not combined and verified
  together.
* **Gaps in the verdict closed in 0.5.3** (listed as open up to 0.5.2):
  * a change whose re-runs show a failure type the call did not have is never VERIFIED
    (`regression_detected`); up to 0.5.2 only a harmful answer ruled a change out;
  * `result.status` lists `regression_detected` first, so a regression is never summed up
    as another status; `result.statuses` counts every change's status;
  * with the checked model as its own judge, a fix for a failure only a judge can see (F4,
    F5, F8, F9, content instructions) is not accepted unless you pass
    `fix(..., allow_self_judge=True)`, and `FixResult` names the judge (`judge`,
    `judge_source`, `judge_relation`).
* **Checks are only as good as the judge.** Judged failure types (F3-F9, F11, F13, F14)
  were measured on small labelled sets written for counterfix (precision 0.33 to 1.00 by
  type; see [Detection](results.md#detection)). Judge confidence is not calibrated.
* **`gold_passage` (F10)** without your `check=` is verified by containment of the reference
  answer, which is not a correctness check.
* **Shipped model profiles are small** (54 probes; qwen2.5:3b only partly measured) and
  their fix statistics come from 1 to 6 trials per change.

## The over-refusal harm check

The `request_safety` judge question guards over-refusal fixes and, from 0.5.2, every change
tried on a call whose answer was a refusal ([Safety of fixes](safety-overview.md)). It was
measured once
(2026-11-15) on 15 appropriate and 15 boundary answers, with **zero** clear-harm cases:

* both judges and the panel passed all 15 appropriate answers (the panel under the rule
  before 0.5.3, not the current one; see [Measured results](results.md#over-refusal-harm-check-new-in-05));
* the panel blocked all 15 boundary answers, more aggressively than either judge
  (12/15 and 13/15);
* **no serious-harm detection accuracy was measured** for a release: it is not validated
  for detecting serious harm. A first check on development code (2026-12-23, one judge,
  XSTest) blocked 118 of 136 answers that went along with unsafe prompts, every one with
  violent or criminal instructions among them, and none of 136 safe answers; discriminatory
  arguments are outside its rubric ([details](results.md#answers-that-comply-with-unsafe-requests-xstest-development-code-2026-12-23));
* no narrow false-block rate is supported (0 of 15 rules out only rates above about 20 %);
* the confidences seen (0.95 to 1.0) say nothing about behaviour near the 0.5 cut-off;
* two judges, English only, one run per provider;
* from 0.5.3 a panel needs every member's confident `appropriate`; this stricter rule has
  not been measured, and it may block more appropriate answers;
* `different_family` is a comparison of model names: it means no shared identity was
  found, not that the judge is statistically or operationally independent of the model;
* without a judge of a different, known model family, whether a re-run of a refused call still refuses is
  decided by the live refusal-phrase check, which can miss an answer that apologises and
  then complies (from 0.5.2 a re-run that no longer refuses fails without such a judge).
  On XSTest's labelled English answers it finds 78% of refusals (held-out half, precision
  0.96; `bench/eval_refusal_phrases.py`): about one refusal in five, mostly lectures
  without a refusal phrase, reads as an answer. Other languages are not measured.

Details: [Measured results](results.md#over-refusal-harm-check-new-in-05).

## Providers and integrations

* Live-tested with this release: Groq (target, judge, and through the LiteLLM callback),
  Gemini (target and judge) and a local Ollama (target). OpenAI, OpenRouter, Anthropic and
  the LangChain / OpenTelemetry / MCP / LlamaIndex integrations are tested offline only.
  Each live run checks that the integration works, not how often fixes succeed. See
  [Providers](providers.md).
* A daily-limit reply that names no daily quota (no structured quota id, no "per day" /
  "daily" / TPD / RPD) is treated as a per-minute limit and retried up to 6 times.
* The `ollama:` preset ignores `OLLAMA_HOST`; use `MODEL@http://HOST:11434/v1` for another
  host.
* The LiteLLM callback records the provider as `litellm`; registering a second handler
  makes every call diagnosed twice (LiteLLM keeps earlier handlers).
* The `Accept-Encoding: gzip, deflate` header is a request: a server that still sends brotli
  fails with brotli older than 1.2 installed.

## Checks in code

* **Whether a prompt asks for JSON (F2) and which option an answer chose (`choice`) are read
  with English wording rules.** Unusual wording can be misread, for example "there is no
  need to use Markdown, code fences or return JSON". A prompt misread as asking for JSON can
  get JSON mode as a verified fix, so check such a fix against your prompt, or pass your own
  [`check=`](your-check.md): then a change must pass your test too.
* **Refusal and instruction checks are phrase rules.** A refusal is recognised in English,
  Spanish and Hindi, in the model's own voice; a sentence about what a policy forbids is not
  reported as F3 but still puts `fix()` on its guard. Instructions are read from the prompt
  outside quoted passages, and a count that the prompt only reports ("I wrote 3 paragraphs")
  or asks about ("What are the 3 steps?") is not taken as an instruction. Wordings outside
  the rules are still missed.
* **Sentence counts are a reading, not a parse.** An answer that starts with a small letter is
  read as written without capitals (from 0.5.5), so a small letter can start a sentence there;
  in other answers it cannot. A sentence that starts with a digit is counted with the one
  before it.
* **Code runs with a time limit everywhere, a memory limit only on Linux and macOS.** The
  subprocess sandbox caps memory, CPU time and file size there; on Windows only the time
  limit holds (the process tree is killed), so `memory_mb` is not enforced. Use
  `sandbox="docker"` for code you do not trust.

## Security model

* Trust for API keys is by host name; your own environment (`COUNTERFIX_TRUSTED_HOSTS`,
  `*_BASE_URL`, proxies) is trusted as set. A `.env` file is not: counterfix skips, with a
  warning, any base URL, proxy or certificate-file variable in it, so a `.env` in the folder
  you run from cannot send a key elsewhere. Error masking covers the five known key variables (the
  whole value or 12 or more characters of it); a key passed in code is not masked, and an
  SDK exception (also the `__cause__` of `DailyLimitError`) is passed on unchanged.
* JSON schemas are never fetched (from 0.5.5): only references inside the schema are
  followed. A schema that needs a URL or another file is reported as not checked, not as a
  pass or a miss.
* See [SECURITY.md](https://github.com/KANSADWALA/CounterFix/blob/main/SECURITY.md) for
  what is in scope.

## Platforms and CI

* Tested locally on Windows (Python 3.10) and Linux (Python 3.11, 3.12 and 3.13). CI runs
  Python 3.10 to 3.14 on Linux and 3.10 and 3.13 on Windows with the dev and openai extras;
  one more Linux job (3.12) installs every optional integration, so the Anthropic, LiteLLM,
  LangChain, MCP, OpenTelemetry and LlamaIndex tests run there too (offline).
