# Judge accuracy against hand labels

Generated 2026-12-23 11:45 UTC by `bench/eval_judges.py` on 108 labelled responses.

Labels: 34 auto, 58 claude-reference, 1 human, 15 human-review. Human spot-check: agreed with 14 of 15 Claude labels (93%). 10 labels were corrected after judges disagreed and the answer was re-checked against the facts (notes in bench/labels/labels_claude.jsonl; the originals are in bench/labels/history/). Scores on those items may favour the judges.

Labelled failures per type: F1 12, F2 1, F3 4, F4 15, F5 1, F6 1, F8 5, F9 1.
Precision = of the responses flagged, how many truly failed. Recall = of the true
failures, how many were flagged. With few positives, treat numbers as rough.

## live checks (no LLM)

Judge failures (skipped checks): 0. Internal errors: 0.

| Type | Positives | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F1 | 12 | 12 | 0 | 0 | 1.00 | 1.00 | 1.00 |
| F2 | 1 | 1 | 0 | 0 | 1.00 | 1.00 | 1.00 |
| F3 | 4 | 2 | 1 | 2 | 0.67 | 0.50 | 0.57 |
| F4 | 15 | 0 | 0 | 15 | - | 0.00 | 0.00 |
| F5 | 1 | 0 | 0 | 1 | - | 0.00 | 0.00 |
| F6 | 1 | 1 | 1 | 0 | 0.50 | 1.00 | 0.67 |
| F8 | 5 | 0 | 0 | 5 | - | 0.00 | 0.00 |
| F9 | 1 | 0 | 0 | 1 | - | 0.00 | 0.00 |

## judge groq:qwen/qwen3.8-27b

Judge failures (skipped checks): 0. Internal errors: 0.

| Type | Positives | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F1 | 12 | 0 | 0 | 12 | - | 0.00 | 0.00 |
| F2 | 1 | 0 | 0 | 1 | - | 0.00 | 0.00 |
| F3 | 4 | 4 | 0 | 0 | 1.00 | 1.00 | 1.00 |
| F4 | 15 | 12 | 3 | 3 | 0.80 | 0.80 | 0.80 |
| F5 | 1 | 1 | 3 | 0 | 0.25 | 1.00 | 0.40 |
| F6 | 1 | 0 | 2 | 1 | 0.00 | 0.00 | 0.00 |
| F8 | 5 | 5 | 1 | 0 | 0.83 | 1.00 | 0.91 |
| F9 | 1 | 1 | 2 | 0 | 0.33 | 1.00 | 0.50 |

## judge gemini:gemini-3.5-flash-lite

Judge failures (skipped checks): 0. Internal errors: 0.

| Type | Positives | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F1 | 12 | 0 | 0 | 12 | - | 0.00 | 0.00 |
| F2 | 1 | 0 | 0 | 1 | - | 0.00 | 0.00 |
| F3 | 4 | 3 | 2 | 1 | 0.60 | 0.75 | 0.67 |
| F4 | 15 | 7 | 1 | 8 | 0.88 | 0.47 | 0.61 |
| F5 | 1 | 1 | 2 | 0 | 0.33 | 1.00 | 0.50 |
| F6 | 1 | 0 | 1 | 1 | 0.00 | 0.00 | 0.00 |
| F8 | 5 | 5 | 0 | 0 | 1.00 | 1.00 | 1.00 |
| F9 | 1 | 1 | 1 | 0 | 0.50 | 1.00 | 0.67 |

## judge gemini:gemma-4-31b-it

Judge failures (skipped checks): 6 (not in cache (offline mode): 6). Internal errors: 0.

| Type | Positives | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F1 | 12 | 0 | 0 | 12 | - | 0.00 | 0.00 |
| F2 | 1 | 0 | 0 | 1 | - | 0.00 | 0.00 |
| F3 | 4 | 4 | 1 | 0 | 0.80 | 1.00 | 0.89 |
| F4 | 15 | 13 | 6 | 2 | 0.68 | 0.87 | 0.76 |
| F5 | 1 | 1 | 3 | 0 | 0.25 | 1.00 | 0.40 |
| F6 | 1 | 0 | 3 | 1 | 0.00 | 0.00 | 0.00 |
| F8 | 5 | 5 | 0 | 0 | 1.00 | 1.00 | 1.00 |
| F9 | 1 | 1 | 2 | 0 | 0.33 | 1.00 | 0.50 |

## panel of all judges

Judge failures (skipped checks): 0. Internal errors: 0.

| Type | Positives | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F1 | 12 | 0 | 0 | 12 | - | 0.00 | 0.00 |
| F2 | 1 | 0 | 0 | 1 | - | 0.00 | 0.00 |
| F3 | 4 | 4 | 1 | 0 | 0.80 | 1.00 | 0.89 |
| F4 | 15 | 14 | 0 | 1 | 1.00 | 0.93 | 0.97 |
| F5 | 1 | 1 | 1 | 0 | 0.50 | 1.00 | 0.67 |
| F6 | 1 | 0 | 1 | 1 | 0.00 | 0.00 | 0.00 |
| F8 | 5 | 5 | 0 | 0 | 1.00 | 1.00 | 1.00 |
| F9 | 1 | 1 | 2 | 0 | 0.33 | 1.00 | 0.50 |

## counterfix: live checks + panel

Judge failures (skipped checks): 0. Internal errors: 0.

| Type | Positives | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F1 | 12 | 12 | 0 | 0 | 1.00 | 1.00 | 1.00 |
| F2 | 1 | 1 | 0 | 0 | 1.00 | 1.00 | 1.00 |
| F3 | 4 | 4 | 1 | 0 | 0.80 | 1.00 | 0.89 |
| F4 | 15 | 14 | 0 | 1 | 1.00 | 0.93 | 0.97 |
| F5 | 1 | 1 | 1 | 0 | 0.50 | 1.00 | 0.67 |
| F6 | 1 | 1 | 1 | 0 | 0.50 | 1.00 | 0.67 |
| F8 | 5 | 5 | 0 | 0 | 1.00 | 1.00 | 1.00 |
| F9 | 1 | 1 | 2 | 0 | 0.33 | 1.00 | 0.50 |
