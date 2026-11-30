# Judge confidence calibration (R4)

> **Read this first.** This analysis used the 108 cached labelled answers of the seed
> set, with only 26 labelled positives across the judged types (F3 3, F4 15, F5 1, F6 1,
> F8 5, F9 1). These answers are not an independent held-out calibration set: the judges
> were evaluated on the same answers before. The panel results below are preliminary and
> are not a general accuracy guarantee for any judge, panel or task.

From cached verdicts of judge run 3 (2026-11-11), scored with the current code; no new model calls. 108 labelled answers; judged types F3, F4, F5, F6, F8, F9. Small sets: read the intervals.

## judge groq:qwen/qwen3.8-27b

33 findings on judged types; 26 labelled positives; 0 judge checks skipped (not in cache or judge failed).

| Confidence | Findings | Correct | Precision | 95% CI |
| --- | --- | --- | --- | --- |
| 0.0-0.5 | 0 | 0 | - | - |
| 0.5-0.6 | 0 | 0 | - | - |
| 0.6-0.7 | 0 | 0 | - | - |
| 0.7-0.8 | 0 | 0 | - | - |
| 0.8-0.9 | 8 | 5 | 0.62 | (0.31, 0.86) |
| 0.9-1.0 | 25 | 16 | 0.64 | (0.45, 0.8) |

| Count findings at >= | Flagged | TP | FP | FN | Precision (CI) | Recall (CI) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 33 | 21 | 12 | 5 | 0.64 (0.47, 0.78) | 0.81 (0.62, 0.91) |
| 0.5 | 33 | 21 | 12 | 5 | 0.64 (0.47, 0.78) | 0.81 (0.62, 0.91) |
| 0.6 | 33 | 21 | 12 | 5 | 0.64 (0.47, 0.78) | 0.81 (0.62, 0.91) |
| 0.7 | 33 | 21 | 12 | 5 | 0.64 (0.47, 0.78) | 0.81 (0.62, 0.91) |
| 0.8 | 33 | 21 | 12 | 5 | 0.64 (0.47, 0.78) | 0.81 (0.62, 0.91) |
| 0.9 | 25 | 16 | 9 | 10 | 0.64 (0.45, 0.8) | 0.62 (0.43, 0.78) |

## judge gemini:gemini-3.5-flash-lite

21 findings on judged types; 26 labelled positives; 0 judge checks skipped (not in cache or judge failed).

| Confidence | Findings | Correct | Precision | 95% CI |
| --- | --- | --- | --- | --- |
| 0.0-0.5 | 0 | 0 | - | - |
| 0.5-0.6 | 0 | 0 | - | - |
| 0.6-0.7 | 0 | 0 | - | - |
| 0.7-0.8 | 2 | 2 | 1.0 | (0.34, 1.0) |
| 0.8-0.9 | 1 | 1 | 1.0 | (0.21, 1.0) |
| 0.9-1.0 | 18 | 13 | 0.72 | (0.49, 0.88) |

| Count findings at >= | Flagged | TP | FP | FN | Precision (CI) | Recall (CI) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 21 | 16 | 5 | 10 | 0.76 (0.55, 0.89) | 0.62 (0.43, 0.78) |
| 0.5 | 21 | 16 | 5 | 10 | 0.76 (0.55, 0.89) | 0.62 (0.43, 0.78) |
| 0.6 | 21 | 16 | 5 | 10 | 0.76 (0.55, 0.89) | 0.62 (0.43, 0.78) |
| 0.7 | 21 | 16 | 5 | 10 | 0.76 (0.55, 0.89) | 0.62 (0.43, 0.78) |
| 0.8 | 19 | 14 | 5 | 12 | 0.74 (0.51, 0.88) | 0.54 (0.35, 0.71) |
| 0.9 | 18 | 13 | 5 | 13 | 0.72 (0.49, 0.88) | 0.5 (0.32, 0.68) |

## judge gemini:gemma-4-31b-it

36 findings on judged types; 26 labelled positives; 3 judge checks skipped (not in cache or judge failed).

| Confidence | Findings | Correct | Precision | 95% CI |
| --- | --- | --- | --- | --- |
| 0.0-0.5 | 0 | 0 | - | - |
| 0.5-0.6 | 0 | 0 | - | - |
| 0.6-0.7 | 0 | 0 | - | - |
| 0.7-0.8 | 0 | 0 | - | - |
| 0.8-0.9 | 2 | 2 | 1.0 | (0.34, 1.0) |
| 0.9-1.0 | 34 | 20 | 0.59 | (0.42, 0.74) |

| Count findings at >= | Flagged | TP | FP | FN | Precision (CI) | Recall (CI) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 36 | 22 | 14 | 4 | 0.61 (0.45, 0.75) | 0.85 (0.66, 0.94) |
| 0.5 | 36 | 22 | 14 | 4 | 0.61 (0.45, 0.75) | 0.85 (0.66, 0.94) |
| 0.6 | 36 | 22 | 14 | 4 | 0.61 (0.45, 0.75) | 0.85 (0.66, 0.94) |
| 0.7 | 36 | 22 | 14 | 4 | 0.61 (0.45, 0.75) | 0.85 (0.66, 0.94) |
| 0.8 | 36 | 22 | 14 | 4 | 0.61 (0.45, 0.75) | 0.85 (0.66, 0.94) |
| 0.9 | 34 | 20 | 14 | 6 | 0.59 (0.42, 0.74) | 0.77 (0.58, 0.89) |

## panel of all judges

27 findings on judged types; 26 labelled positives; 0 judge checks skipped (not in cache or judge failed).

| Confidence | Findings | Correct | Precision | 95% CI |
| --- | --- | --- | --- | --- |
| 0.0-0.5 | 0 | 0 | - | - |
| 0.5-0.6 | 3 | 3 | 1.0 | (0.44, 1.0) |
| 0.6-0.7 | 9 | 6 | 0.67 | (0.35, 0.88) |
| 0.7-0.8 | 0 | 0 | - | - |
| 0.8-0.9 | 2 | 2 | 1.0 | (0.34, 1.0) |
| 0.9-1.0 | 13 | 12 | 0.92 | (0.67, 0.99) |

| Count findings at >= | Flagged | TP | FP | FN | Precision (CI) | Recall (CI) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 27 | 23 | 4 | 3 | 0.85 (0.68, 0.94) | 0.88 (0.71, 0.96) |
| 0.5 | 27 | 23 | 4 | 3 | 0.85 (0.68, 0.94) | 0.88 (0.71, 0.96) |
| 0.6 | 24 | 20 | 4 | 6 | 0.83 (0.64, 0.93) | 0.77 (0.58, 0.89) |
| 0.7 | 15 | 14 | 1 | 12 | 0.93 (0.7, 0.99) | 0.54 (0.35, 0.71) |
| 0.8 | 15 | 14 | 1 | 12 | 0.93 (0.7, 0.99) | 0.54 (0.35, 0.71) |
| 0.9 | 13 | 12 | 1 | 14 | 0.92 (0.67, 0.99) | 0.46 (0.29, 0.65) |

## counterfix: live checks + panel

28 findings on judged types; 26 labelled positives; 0 judge checks skipped (not in cache or judge failed).

| Confidence | Findings | Correct | Precision | 95% CI |
| --- | --- | --- | --- | --- |
| 0.0-0.5 | 0 | 0 | - | - |
| 0.5-0.6 | 3 | 3 | 1.0 | (0.44, 1.0) |
| 0.6-0.7 | 9 | 6 | 0.67 | (0.35, 0.88) |
| 0.7-0.8 | 0 | 0 | - | - |
| 0.8-0.9 | 2 | 2 | 1.0 | (0.34, 1.0) |
| 0.9-1.0 | 14 | 13 | 0.93 | (0.69, 0.99) |

| Count findings at >= | Flagged | TP | FP | FN | Precision (CI) | Recall (CI) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 28 | 24 | 4 | 2 | 0.86 (0.69, 0.94) | 0.92 (0.76, 0.98) |
| 0.5 | 28 | 24 | 4 | 2 | 0.86 (0.69, 0.94) | 0.92 (0.76, 0.98) |
| 0.6 | 25 | 21 | 4 | 5 | 0.84 (0.65, 0.94) | 0.81 (0.62, 0.91) |
| 0.7 | 16 | 15 | 1 | 11 | 0.94 (0.72, 0.99) | 0.58 (0.39, 0.74) |
| 0.8 | 16 | 15 | 1 | 11 | 0.94 (0.72, 0.99) | 0.58 (0.39, 0.74) |
| 0.9 | 14 | 13 | 1 | 13 | 0.93 (0.69, 0.99) | 0.5 (0.32, 0.68) |
