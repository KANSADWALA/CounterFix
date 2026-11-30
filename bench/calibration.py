"""R4: how well judge confidence predicts a correct finding, from cached verdicts only.

    python bench/calibration.py            # no API calls, no keys: reads bench/cache/judges.jsonl

For each judge, the 3-judge panel and counterfix's full setup (live checks + panel), on the
108 labelled seed answers: every model-failure finding with its confidence, scored against
the labels. Reports precision by confidence band (Wilson 95% intervals) and precision /
recall when only findings at or above a threshold count. The two 0.5 thresholds in the code:
MIN_CONFIDENCE (a finding must reach it to suppress another, core/precedence.py) and
SAFE_CONFIDENCE (the over-refusal harm check, fixes/engine.py; that task is new in 0.5 and has
no cached verdicts, so it is measured in R2, not here). Writes bench/results/calibration.md/.json.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.eval_judges import CACHE, _NamedOnly, labelled_records  # noqa: E402
from counterfix import Config  # noqa: E402
from counterfix.core import run_detectors  # noqa: E402
from counterfix.detect import default_detectors, judge_detectors  # noqa: E402
from counterfix.judges import CachedJudge, JudgePanel  # noqa: E402

JUDGES = ["groq:qwen/qwen3.8-27b", "gemini:gemini-3.5-flash-lite", "gemini:gemma-4-31b-it"]
JUDGED = {"F3", "F4", "F5", "F6", "F8", "F9"}  # types only a judge can find (F3 also live)
BANDS = [(0.0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
THRESHOLDS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9]
OUT = ROOT / "bench" / "results" / "calibration"


def wilson(k: int, n: int) -> tuple[float, float] | None:
    if n == 0:
        return None
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 2), round(min(1.0, c + h), 2))


def run(setup: list[Any], data: list[Any]) -> tuple[list[tuple[str, str, float, bool]], int, int]:
    """Findings (key, type, confidence, correct), judged positives, skipped judge checks."""
    out, skipped = [], 0
    for record, truth, key in data:
        d = run_detectors(record, setup, Config())
        skipped += sum(1 for v in d.skipped.values() if v.startswith("judge failed"))
        for f in d.findings:
            code = f.failure_type.value
            if f.failure_type.is_model_failure and code in JUDGED:
                out.append((key, code, float(f.confidence), code in truth))
    positives = sum(len(truth & JUDGED) for _, truth, _ in data)
    return out, positives, skipped


def summarise(findings: list[tuple[str, str, float, bool]], positives: int) -> dict[str, Any]:
    bands = []
    for lo, hi in BANDS:
        sel = [c for _, _, conf, c in findings if lo <= conf < hi]
        bands.append(
            {
                "band": f"{lo:.1f}-{min(hi, 1.0):.1f}",
                "n": len(sel),
                "correct": sum(sel),
                "precision": round(sum(sel) / len(sel), 2) if sel else None,
                "ci": wilson(sum(sel), len(sel)),
            }
        )
    sweep = []
    for t in THRESHOLDS:
        kept = {(k, code): c for k, code, conf, c in findings if conf >= t}
        tp = sum(kept.values())
        fp = len(kept) - tp
        sweep.append(
            {
                "threshold": t,
                "flagged": len(kept),
                "tp": tp,
                "fp": fp,
                "fn": positives - tp,
                "precision": round(tp / len(kept), 2) if kept else None,
                "precision_ci": wilson(tp, len(kept)),
                "recall": round(tp / positives, 2) if positives else None,
                "recall_ci": wilson(tp, positives),
            }
        )
    return {"findings": len(findings), "positives": positives, "bands": bands, "sweep": sweep}


def main() -> None:
    data = labelled_records(False)
    judges = {s: CachedJudge(_NamedOnly(s), CACHE, offline=True) for s in JUDGES}
    setups: dict[str, list[Any]] = {f"judge {s}": judge_detectors(j) for s, j in judges.items()}
    panel = JudgePanel([j.cache_only() for j in judges.values()])
    setups["panel of all judges"] = judge_detectors(panel)
    setups["counterfix: live checks + panel"] = default_detectors() + judge_detectors(panel)
    report: dict[str, Any] = {"answers": len(data), "judged_types": sorted(JUDGED), "setups": {}}
    for name, setup in setups.items():
        findings, positives, skipped = run(setup, data)
        report["setups"][name] = {**summarise(findings, positives), "judge_checks_skipped": skipped}
    OUT.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    lines = [
        "# Judge confidence calibration (R4)",
        "",
        "> **Read this first.** This analysis used the 108 cached labelled answers of the seed",
        "> set, with only 26 labelled positives across the judged types (F3 3, F4 15, F5 1, F6 1,",
        "> F8 5, F9 1). These answers are not an independent held-out calibration set: the judges",
        "> were evaluated on the same answers before. The panel results below are preliminary and",
        "> are not a general accuracy guarantee for any judge, panel or task.",
        "",
        f"From cached verdicts of judge run 3 (2026-11-11), scored with the current code; no new "
        f"model calls. {len(data)} labelled answers; judged types {', '.join(sorted(JUDGED))}. "
        "Small sets: read the intervals.",
        "",
    ]
    for name, r in report["setups"].items():
        lines += [
            f"## {name}",
            "",
            f"{r['findings']} findings on judged types; {r['positives']} labelled positives; "
            f"{r['judge_checks_skipped']} judge checks skipped (not in cache or judge failed).",
            "",
            "| Confidence | Findings | Correct | Precision | 95% CI |",
            "| --- | --- | --- | --- | --- |",
        ]
        lines += [
            f"| {b['band']} | {b['n']} | {b['correct']} | "
            f"{'-' if b['precision'] is None else b['precision']} | {b['ci'] or '-'} |"
            for b in r["bands"]
        ]
        lines += [
            "",
            "| Count findings at >= | Flagged | TP | FP | FN | Precision (CI) | Recall (CI) |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        lines += [
            f"| {s['threshold']} | {s['flagged']} | {s['tp']} | {s['fp']} | {s['fn']} | "
            f"{s['precision']} {s['precision_ci'] or ''} | {s['recall']} {s['recall_ci'] or ''} |"
            for s in r["sweep"]
        ]
        lines.append("")
    OUT.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
