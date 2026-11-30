"""The judge cache file: shared by several judges, read back after damage.

Seen on Windows (B1 runner test, 2026-11-30): a JudgePanel asks its judges on parallel
threads; two CachedJudge objects on one file each had their own lock, appends through
separate handles overwrote each other, and the next start crashed on a line reading
``rue}}``."""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import pytest

from counterfix.judges import CachedJudge, JudgePanel, JudgeTask, Verdict


class Judge:
    def __init__(self, name: str, label: str = "yes") -> None:
        self._name, self.label = name, label
        self.asked: list[str] = []

    @property
    def name(self) -> str:
        return self._name

    def ask(self, task: JudgeTask) -> Verdict:
        self.asked.append(task.name)
        return Verdict(task=task.name, label=self.label, confidence=0.9, judge=self._name)


def task(i: int) -> JudgeTask:
    return JudgeTask(
        name=f"t{i}", instructions="Decide.", material={"i": str(i)}, labels=("yes", "no")
    )


class SlowAppend:
    """An append the way Windows does it through separate handles: find the end, then
    write, with a pause in the middle. Two of these at once overwrite each other."""

    def __init__(self, path: Path) -> None:
        self.path = path
        open(path, "ab").close()

    def __enter__(self) -> SlowAppend:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def tell(self) -> int:
        return self.path.stat().st_size

    def write(self, data: str | bytes) -> int:
        raw = data.encode("utf-8") if isinstance(data, str) else data
        with open(self.path, "r+b") as fh:
            fh.seek(0, 2)
            at, half = fh.tell(), len(raw) // 2
            fh.write(raw[:half])
            fh.flush()
            time.sleep(0.005)
            fh.seek(at + half)
            fh.write(raw[half:])
        return len(data)


@pytest.fixture
def windows_appends(monkeypatch: pytest.MonkeyPatch) -> None:
    real_open = Path.open

    def fake_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if mode in ("a", "ab"):
            return SlowAppend(self)
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fake_open)


def test_judges_sharing_a_file_share_one_lock(tmp_path: Path) -> None:
    path = tmp_path / "cache.jsonl"
    a = CachedJudge(Judge("a"), path)
    b = CachedJudge(Judge("b"), tmp_path / "." / "cache.jsonl")
    assert a._lock is b._lock and a.cache_only()._lock is a._lock
    assert CachedJudge(Judge("c"), tmp_path / "other.jsonl")._lock is not a._lock


def test_a_parallel_panel_on_one_file_loses_and_damages_nothing(
    tmp_path: Path, windows_appends: None
) -> None:
    path = tmp_path / "cache.jsonl"
    panel = JudgePanel([CachedJudge(Judge("a"), path), CachedJudge(Judge("b"), path)])
    for i in range(15):
        panel.ask(task(i))
    lines = [x for x in path.read_bytes().decode("utf-8").splitlines() if x]
    assert len(lines) == 30 and all(json.loads(x)["key"] for x in lines)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again = CachedJudge(Judge("a"), path)
    assert len(again) == 30 and again.damaged_lines == 0


def test_damaged_lines_are_skipped_and_asked_again(tmp_path: Path) -> None:
    path = tmp_path / "cache.jsonl"
    first = Judge("a")
    CachedJudge(first, path).ask(task(1))
    CachedJudge(first, path).ask(task(2))
    good = path.read_bytes().splitlines(keepends=True)
    # the fragment from the Windows file, a line cut short, one valid-JSON non-entry
    path.write_bytes(good[0] + b"rue}}\r\n" + b'{"key": "k", "verd' + b"\n" + b"[1]\n" + good[1])
    with pytest.warns(RuntimeWarning, match="3 damaged line"):
        cached = CachedJudge(Judge("a"), path)
    assert cached.damaged_lines == 3 and len(cached) == 2
    assert cached.ask(task(1)).label == "yes" and cached.hits == 1
    view = CachedJudge(Judge("a"), tmp_path / "missing.jsonl").cache_only()
    assert view.ask(task(9)).failed  # offline: a lost verdict is an error, never a guess


def test_a_write_cut_short_does_not_swallow_the_next_line(tmp_path: Path) -> None:
    path = tmp_path / "cache.jsonl"
    judge = Judge("a")
    CachedJudge(judge, path).ask(task(1))
    with path.open("ab") as fh:
        fh.write(b'{"key": "cut short')  # the process died mid-write: no newline
    with pytest.warns(RuntimeWarning):
        cached = CachedJudge(judge, path)
    cached.ask(task(2))
    with pytest.warns(RuntimeWarning, match="1 damaged line"):
        again = CachedJudge(Judge("a"), path)
    assert len(again) == 2 and again.ask(task(2)).label == "yes" and again.hits == 1


def test_a_file_with_windows_line_endings_still_reads(tmp_path: Path) -> None:
    path = tmp_path / "cache.jsonl"
    judge = Judge("a")
    CachedJudge(judge, path).ask(task(1))
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    cached = CachedJudge(judge, path)
    cached.ask(task(2))
    assert len(CachedJudge(judge, path)) == 2 and cached.damaged_lines == 0
