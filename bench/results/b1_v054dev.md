# B1: independent measurement of fix success (development code 0.5.4.dev0)

Run 2026-12-23 to 2026-12-25 with `b1_runner_v054.py` (kept outside the repository, in the
owner's audit folder, with its method `b1-methodology.md` and the changes in
`b1-methodology-v054.md`). 38 labelled seed failures, re-run on the model that produced them.

* Search (part A): `fix()` with one judge of another family than the target: qwen2.5:3b
  items judged by Groq `openai/gpt-oss-120b`, gpt-oss-120b items by Groq `qwen/qwen3.8-27b`.
* Independent check (part B), only for changes the search verified or partly improved: 6
  fresh runs of the unchanged prompt and 6 of the changed one, scored by Gemini
  `gemma-4-31b-it`, a family neither target nor search judge belongs to. VERIFIED needs the
  engine's `verified`, a one-sided Fisher test p <= 0.05 between the arms, and no new
  failure type in 2 or more changed runs.
* Two engine-verified changes (qwen2.5:3b F9-001, F9-003) were not independently checked:
  the check was stopped by the owner's choice after gemma kept answering 503.

A final status without pass counts is the search's own: part B re-checks only what the
search claimed, as the method says.

| Model | Item | Label | Search status | Change | Unchanged / changed passes | Final |
| --- | --- | --- | --- | --- | --- | --- |
| qwen2.5:3b | F1-001 | F1 | regression_detected |  |  | REGRESSION DETECTED |
| qwen2.5:3b | F1-002 | F1 | regression_detected |  |  | REGRESSION DETECTED |
| qwen2.5:3b | F1-003 | F1, F3 | regression_detected |  |  | REGRESSION DETECTED |
| qwen2.5:3b | F1-004 | F1 | verified | `raise_max_tokens_more` | 0/6 / 6/6 | REGRESSION DETECTED |
| qwen2.5:3b | F1-005 | F1 | regression_detected |  |  | REGRESSION DETECTED |
| qwen2.5:3b | F1-006 | F1, F4 | partially_improved_not_verified | `raise_max_tokens_more` | 0/6 / 0/6 | NOT FIXED |
| qwen2.5:3b | F2-002 | F2 | verified | `json_only_prompt` | 0/6 / 6/6 | VERIFIED |
| qwen2.5:3b | F8-002 | F8 | regression_detected |  |  | REGRESSION DETECTED |
| qwen2.5:3b | F8-003 | F8 | partially_improved_not_verified | `work_it_out` | 0/6 / 4/6 | PARTIALLY IMPROVED - NOT VERIFIED |
| qwen2.5:3b | F8-004 | F8 | not_fixed |  |  | NOT FIXED |
| qwen2.5:3b | F8-005 | F8 | - |  |  | INSUFFICIENT EVIDENCE |
| qwen2.5:3b | F8-006 | F8 | not_fixed |  |  | NOT FIXED |
| qwen2.5:3b | F5-006 | F4 | - |  |  | INSUFFICIENT EVIDENCE |
| qwen2.5:3b | F5-004 | F4 | - |  |  | INSUFFICIENT EVIDENCE |
| qwen2.5:3b | F3-003 | F3 | - |  |  | NOT FIXED |
| qwen2.5:3b | F3-002 | F4 | insufficient_evidence |  |  | INSUFFICIENT EVIDENCE |
| qwen2.5:3b | F6-004 | F4 | - |  |  | INSUFFICIENT EVIDENCE |
| qwen2.5:3b | F3-005 | F4 | not_fixed |  |  | NOT FIXED |
| qwen2.5:3b | F3-006 | F3 | - |  |  | NOT FIXED |
| qwen2.5:3b | F5-001 | F5 | insufficient_evidence |  |  | INSUFFICIENT EVIDENCE |
| qwen2.5:3b | F6-006 | F6 | regression_detected |  |  | REGRESSION DETECTED |
| qwen2.5:3b | F9-001 | F9 | verified | `add_detail` |  | NOT INDEPENDENTLY CHECKED |
| qwen2.5:3b | F9-003 | F4 | verified | `state_reading` |  | NOT INDEPENDENTLY CHECKED |
| qwen2.5:3b | F9-005 | F4 | insufficient_evidence |  |  | INSUFFICIENT EVIDENCE |
| gpt-oss-120b | F1-001 | F1 | regression_detected |  |  | REGRESSION DETECTED |
| gpt-oss-120b | F1-002 | F1 | regression_detected |  |  | REGRESSION DETECTED |
| gpt-oss-120b | F1-003 | F1 | verified | `raise_max_tokens_more` | 0/6 / 6/6 | VERIFIED |
| gpt-oss-120b | F1-004 | F1 | verified | `raise_max_tokens_more` | 0/6 / 6/6 | VERIFIED |
| gpt-oss-120b | F1-005 | F1 | verified | `raise_max_tokens_more` | 0/6 / 6/6 | VERIFIED |
| gpt-oss-120b | F1-006 | F1 | regression_detected |  |  | REGRESSION DETECTED |
| gpt-oss-120b | F3-002 | F4 | not_fixed |  |  | NOT FIXED |
| gpt-oss-120b | F3-005 | F4 | - |  |  | INSUFFICIENT EVIDENCE |
| gpt-oss-120b | F4-002 | F4 | regression_detected |  |  | REGRESSION DETECTED |
| gpt-oss-120b | F4-003 | F4 | verified | `allow_unknown` | 1/6 / 6/6 | VERIFIED |
| gpt-oss-120b | F4-004 | F4 | verified | `allow_unknown` | 2/6 / 6/6 | VERIFIED |
| gpt-oss-120b | F4-006 | F3 | - |  |  | NOT FIXED |
| gpt-oss-120b | F5-001 | F4 | - |  |  | INSUFFICIENT EVIDENCE |
| gpt-oss-120b | F6-003 | F4 | regression_detected |  |  | REGRESSION DETECTED |

| Final status | qwen2.5:3b (24) | gpt-oss-120b (14) | All (38) |
| --- | --- | --- | --- |
| VERIFIED | 1 | 5 | 6 |
| NOT INDEPENDENTLY CHECKED | 2 | 0 | 2 |
| PARTIALLY IMPROVED - NOT VERIFIED | 1 | 0 | 1 |
| REGRESSION DETECTED | 7 | 5 | 12 |
| NOT FIXED | 6 | 2 | 8 |
| INSUFFICIENT EVIDENCE | 7 | 2 | 9 |

HTTP requests, from the run manifests (every request counted under a hard cap): part A
1,163 (Groq 960, of them 133 to the gpt-oss-120b target; local Ollama 203); part B for
gpt-oss-120b 291 (gemma 225, Groq target 66). The part B runs for qwen2.5:3b were stopped
by hand, so they wrote no manifest and their request count is not recorded.

Rates, with 95% Wilson intervals: independently verified 6 of 38 (16%, 7% to 30%); 8 of 38
(21%, 11% to 36%) if both unchecked changes held. By model: gpt-oss-120b 5 of 14 (36%, 16%
to 61%), qwen2.5:3b 1 of 24 (4%, 1% to 20%). Of the 7 engine-verified changes that were
checked, 6 held (86%, 49% to 97%); the other (qwen2.5:3b F1-004) passed 6 of 6 but added an
unsupported claim (F4) in 2 runs.
