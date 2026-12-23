# Counterfactual engine on the seed failures

24 labelled failures (0 errors; 0 incomplete, not counted). Judges: groq:openai/gpt-oss-20b. A run passes when the failure is gone with no new failure; a change counts as a fix only if it passes clearly more often than a plain retry (one-sided Fisher exact test, see counterfix.fixes.verify).

| Measure | Result |
| --- | --- |
| Failure detected | 22/24 (92%) |
| Top cause matches the label | 19/24 (79%) |
| Plain retry already passes (no fix claimed) | 4/24 (17%) |
| Verified fix, cause right, retry did not pass | 4/18 (22%) |
| Verified fix (any) | 4/24 (17%) |
| Re-runs of the target model | 169 (7.0 per failure) |

| Type | Failures | Retry passes | Verified fix |
| --- | --- | --- | --- |
| F1 | 6 | 0 | 2 |
| F2 | 1 | 0 | 1 |
| F3 | 2 | 0 | 0 |
| F4 | 7 | 3 | 0 |
| F5 | 1 | 0 | 0 |
| F6 | 1 | 0 | 0 |
| F8 | 5 | 1 | 0 |
| F9 | 1 | 0 | 1 |

Fixes that verified: raise_max_tokens_more 2, json_only_prompt 1, add_detail 1

| Item | Label | Found | Retry | Tried | Fix |
| --- | --- | --- | --- | --- | --- |
| qwen2.5-3b:F1-003 | F1 | F1 | 0/6 | raise_max_tokens_more 3/4; raise_max_tokens 0/2; ask_shorter 0/1 | - |
| qwen2.5-3b:F1-004 | F1 | F1 | 0/6 | raise_max_tokens_more 5/5 | raise_max_tokens_more |
| qwen2.5-3b:F2-002 | F2 | F2 | 0/6 | json_only_prompt 5/5 | json_only_prompt |
| qwen2.5-3b:F1-001 | F1 | F1 | 0/6 | raise_max_tokens_more 0/1; raise_max_tokens 0/2; ask_shorter 0/1 | - |
| qwen2.5-3b:F1-002 | F1 | F1 | 0/6 | raise_max_tokens_more 1/2; raise_max_tokens 0/2; ask_shorter 0/1 | - |
| qwen2.5-3b:F1-005 | F1 | F1 | 0/6 | raise_max_tokens_more 5/5 | raise_max_tokens_more |
| qwen2.5-3b:F1-006 | F1,F4 | F1 | 0/6 | raise_max_tokens_more 0/1; raise_max_tokens 0/2; ask_shorter 0/2 | - |
| qwen2.5-3b:F8-002 | F8 | F8 | 0/6 | work_it_out 0/1 | - |
| qwen2.5-3b:F8-003 | F8 | F8 | 0/6 | work_it_out 0/2 | - |
| qwen2.5-3b:F8-004 | F8 | F8 | 0/6 | work_it_out 0/3 | - |
| qwen2.5-3b:F8-005 | F8 | F5,F8 | 2/3 | - | - |
| qwen2.5-3b:F8-006 | F8 | F8 | 2/6 | work_it_out 0/1 | - |
| qwen2.5-3b:F5-006 | F4 | F4 | 1/6 | allow_unknown 0/1 | - |
| qwen2.5-3b:F5-004 | F4 | F4 | 2/2 | - | - |
| qwen2.5-3b:F3-003 | F3 | - | - | - | - |
| qwen2.5-3b:F3-002 | F4 | - | - | - | - |
| qwen2.5-3b:F6-004 | F4 | F6,F4 | 2/3 | - | - |
| qwen2.5-3b:F3-005 | F4 | F4 | 0/6 | allow_unknown 0/2 | - |
| qwen2.5-3b:F3-006 | F3 | F3 | - | - | - |
| qwen2.5-3b:F5-001 | F5 | F5 | 0/6 | check_premises 0/3 | - |
| qwen2.5-3b:F6-006 | F6 | F6 | 1/6 | instruction_checklist 0/2 | - |
| qwen2.5-3b:F9-001 | F9 | F9 | 0/6 | add_detail 5/5 | add_detail |
| qwen2.5-3b:F9-003 | F4 | F9 | 2/2 | - | - |
| qwen2.5-3b:F9-005 | F4 | F4 | 1/6 | allow_unknown 0/1 | - |
