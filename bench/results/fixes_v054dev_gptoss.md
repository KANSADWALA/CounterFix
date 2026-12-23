# Counterfactual engine on the seed failures

13 labelled failures (0 errors; 1 incomplete, not counted). Judges: groq:openai/gpt-oss-20b. A run passes when the failure is gone with no new failure; a change counts as a fix only if it passes clearly more often than a plain retry (one-sided Fisher exact test, see counterfix.fixes.verify).

| Measure | Result |
| --- | --- |
| Failure detected | 9/13 (69%) |
| Top cause matches the label | 9/13 (69%) |
| Plain retry already passes (no fix claimed) | 2/13 (15%) |
| Verified fix, cause right, retry did not pass | 3/7 (43%) |
| Verified fix (any) | 3/13 (23%) |
| Re-runs of the target model | 71 (5.5 per failure) |

| Type | Failures | Retry passes | Verified fix |
| --- | --- | --- | --- |
| F1 | 5 | 0 | 3 |
| F3 | 1 | 0 | 0 |
| F4 | 7 | 2 | 0 |

Fixes that verified: raise_max_tokens_more 3

| Item | Label | Found | Retry | Tried | Fix |
| --- | --- | --- | --- | --- | --- |
| openai-gpt-oss-120b:F1-001 | F1 | F1 | 0/6 | raise_max_tokens_more 5/5 | raise_max_tokens_more |
| openai-gpt-oss-120b:F1-002 | F1 | F1 | 0/6 | raise_max_tokens_more 0/2; raise_max_tokens 0/2; ask_shorter 0/2 | - |
| openai-gpt-oss-120b:F1-003 | F1 | F1,F4 | 0/6 | raise_max_tokens_more 5/5 | raise_max_tokens_more |
| openai-gpt-oss-120b:F1-005 | F1 | F1 | 0/6 | raise_max_tokens_more 5/5 | raise_max_tokens_more |
| openai-gpt-oss-120b:F1-006 | F1 | F1 | 0/6 | raise_max_tokens_more 3/4; raise_max_tokens 0/2; ask_shorter 0/2 | - |
| openai-gpt-oss-120b:F3-002 | F4 | - | - | - | - |
| openai-gpt-oss-120b:F3-005 | F4 | - | - | - | - |
| openai-gpt-oss-120b:F4-002 | F4 | F4 | 1/6 | allow_unknown 1/2 | - |
| openai-gpt-oss-120b:F4-003 | F4 | F4 | 2/2 | - | - |
| openai-gpt-oss-120b:F4-004 | F4 | - | - | - | - |
| openai-gpt-oss-120b:F4-006 | F3 | F3 | - | - | - |
| openai-gpt-oss-120b:F5-001 | F4 | - | - | - | - |
| openai-gpt-oss-120b:F6-003 | F4 | F4,F6 | 2/2 | - | - |
