"""Reference metrics on text: exact match, token F1 and contains.

Exact match and token F1 follow the SQuAD evaluation script (lowercase, drop punctuation
and the articles a/an/the, collapse spaces), except that punctuation which changes a value
is kept: "1.5" is not "15", "-5" is not "5" and "C#" is not "C". With several references
a metric takes the best match. For ROUGE, BLEU, chrF and embedding scores, use your evaluation tool.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from counterfix._internal.text import normalise_answer, same_answer
from counterfix.core.record import CallRecord
from counterfix.evals.metrics.base import Metric, references

normalize = normalise_answer
NO_REFERENCE = "no reference answer to compare with"


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = normalize(prediction).split(), normalize(reference).split()
    if not pred or not ref:
        return float(same_answer(prediction, reference))
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


class ExactMatch(Metric):
    """1.0 when the normalised answer equals a normalised reference."""

    name = "exact_match"
    default_threshold = 1.0

    def compute(self, record: CallRecord, reference: Any) -> tuple[float | None, str]:
        if not references(reference):
            return None, NO_REFERENCE
        answer = normalize(record.answer_text)
        hit = any(same_answer(record.answer_text, r) for r in references(reference))
        return float(hit), "matches the reference" if hit else f"answer {answer[:60]!r} differs"


class TokenF1(Metric):
    """Word overlap with the best reference (SQuAD F1), 0 to 1."""

    name = "f1"

    def compute(self, record: CallRecord, reference: Any) -> tuple[float | None, str]:
        best = max((token_f1(record.answer_text, r) for r in references(reference)), default=None)
        if best is None:
            return None, NO_REFERENCE
        return best, f"token F1 {best:.2f}"


class Contains(Metric):
    """1.0 when a reference appears in the answer (after normalisation)."""

    name = "contains"
    default_threshold = 1.0

    def compute(self, record: CallRecord, reference: Any) -> tuple[float | None, str]:
        if not references(reference):
            return None, NO_REFERENCE
        answer = f" {normalize(record.answer_text)} "
        hit = any(f" {normalize(r)} " in answer for r in references(reference) if normalize(r))
        return float(hit), "reference found in the answer" if hit else "reference not in the answer"
