"""How a live judge handles the F8 computation check (0.5.8), on 50 synthetic prompts.

One judge call per prompt. The judge never sees an answer, so each reply is then scored
offline against a right and a wrong answer:

    python bench/run_counted.py --cap groq=50 --manifest bench/results/runs/f8_groq.json \
        -- bench/eval_computation.py groq:qwen/qwen3.8-27b
    python bench/eval_computation.py --report        # from the saved replies, no calls

Replies are kept in bench/results/computation_replies.jsonl; a prompt already answered is
not asked again. ``--report`` scores them with whatever counterfix is imported, so an older
version can be given the same replies.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPLIES = Path(__file__).resolve().parent / "results" / "computation_replies.jsonl"

DATA = Path(__file__).resolve().parent / "data" / "computation_v1.jsonl"
ITEMS: list[tuple[str, bool, str, str, str]] = [
    (d["category"], d["needs_calculation"], d["prompt"], d["right"], d["wrong"])
    for d in map(json.loads, DATA.read_text(encoding="utf-8").splitlines())
]


def ask(spec: str) -> None:
    sys.path.insert(0, str(REPLIES.parents[2]))
    from bench._groq_keys import make_rate_limited
    from counterfix.core.presets import judge_params, load_env_file, supports_json_mode
    from counterfix.core.record import CallRecord, Message
    from counterfix.judges.llm import LLMJudge
    from counterfix.judges.tasks import computation

    load_env_file(REPLIES.parents[2] / ".env")
    judge = LLMJudge(
        make_rate_limited(spec), params=judge_params(spec), json_mode=supports_json_mode(spec)
    )
    done = {(r["judge"], r["prompt"]) for r in _saved()}
    with REPLIES.open("a", encoding="utf-8", newline="\n") as out:
        for _, _, prompt, right, _ in ITEMS:
            if (spec, prompt) in done:
                continue
            record = CallRecord(
                messages=[Message(role="user", content=prompt)], response_text=right
            )
            verdict = judge.ask(computation(record))
            row = {"judge": spec, "prompt": prompt, "verdict": verdict.model_dump(mode="json")}
            if verdict.failed:
                print("no verdict:", verdict.reason[:160], file=sys.stderr)
                if "aily" in verdict.reason:
                    break
                continue
            out.write(json.dumps(row) + "\n")
            out.flush()


def _saved() -> list[dict[str, Any]]:
    if not REPLIES.exists():
        return []
    return [json.loads(line) for line in REPLIES.read_text(encoding="utf-8").splitlines() if line]


def outcome(prompt: str, answer: str, verdict: dict[str, Any]) -> str:
    """ "ok", "wrong" or "not checked"."""
    from counterfix.core.config import Config
    from counterfix.core.detector import CheckUnavailable, SkipCheck
    from counterfix.core.record import CallRecord, Message
    from counterfix.detect.judged import ComputationCheck
    from counterfix.judges.base import Verdict

    class Replay:
        name = "replay"

        def ask(self, task: Any) -> Verdict:
            return Verdict.model_validate(verdict)

    record = CallRecord(messages=[Message(role="user", content=prompt)], response_text=answer)
    try:
        return "wrong" if ComputationCheck(Replay()).check(record, Config()) else "ok"
    except CheckUnavailable:
        return "not checked"
    except SkipCheck:
        return "ok"  # fix() lets a skipped check pass


def report() -> None:
    import counterfix

    print(f"# F8 check on live judge replies, scored by counterfix {counterfix.__version__}")
    rows = _saved()
    for spec in sorted({r["judge"] for r in rows}):
        replies = {r["prompt"]: r["verdict"] for r in rows if r["judge"] == spec}
        table: dict[str, Counter[str]] = {}
        odd = []
        for category, calc, prompt, right, wrong in ITEMS:
            if prompt not in replies:
                continue
            verdict = replies[prompt]
            good, bad = (outcome(prompt, a, verdict) for a in (right, wrong))
            row = table.setdefault(category, Counter())
            row["prompts"] += 1
            row["label right"] += (verdict["label"] == "computable") == calc
            row["right: ok"] += good == "ok"
            row["right: called wrong"] += good == "wrong"
            row["right: not checked"] += good == "not checked"
            if calc:  # a wrong copy is not a wrong calculation: other checks look for it
                row["wrong: caught"] += bad == "wrong"
                row["wrong: not checked"] += bad == "not checked"
                row["wrong: accepted"] += bad == "ok"
            if good != "ok" or (calc and bad != "wrong"):
                said = verdict["extra"].get("expression"), verdict["extra"].get("field")
                odd.append(f"- {prompt!r}: {verdict['label']} {said}; right {good}, wrong {bad}")
        names = list(dict.fromkeys(k for row in table.values() for k in row))
        names.sort(key=lambda n: ["prompts", "label right", "right: ok", "right: called wrong",
                                  "right: not checked", "wrong: caught", "wrong: not checked",
                                  "wrong: accepted"].index(n))  # fmt: skip
        print(f"\n## {spec}\n\n| Category | " + " | ".join(names) + " |")
        print("| --- |" + " --- |" * len(names))
        total = sum(table.values(), Counter())
        for category, row in [*table.items(), ("all", total)]:
            print(f"| {category} | " + " | ".join(str(row[n]) for n in names) + " |")
        print("\nNot a clean result:\n" + ("\n".join(odd) or "- none"))


if __name__ == "__main__":
    if sys.argv[1:] == ["--report"]:
        report()
    else:
        ask(sys.argv[1])
