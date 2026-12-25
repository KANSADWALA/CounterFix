"""A file cache for judge verdicts, so re-running an evaluation costs no API calls."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import warnings
from pathlib import Path
from typing import Any

from counterfix._internal.lines import json_lines
from counterfix.judges.base import Judge, JudgeTask, Verdict

_FILE_LOCKS: dict[str, threading.Lock] = {}
_FILE_LOCKS_GUARD = threading.Lock()


def _file_lock(path: Path) -> threading.Lock:
    """One lock per cache file for the whole process, shared by every CachedJudge on it.

    A JudgePanel asks its judges on parallel threads, and several judges often share one
    file. With a lock per instance their appends could interleave; on Windows, appends
    through separate handles are not atomic, and lines were overwritten."""
    key = os.path.normcase(os.path.abspath(path))
    with _FILE_LOCKS_GUARD:
        return _FILE_LOCKS.setdefault(key, threading.Lock())


class CachedJudge:
    """Wraps a judge; stores verdicts in a JSON-lines file keyed by (judge, task).
    Error verdicts are never cached, so failed calls are retried next time.

    The key also holds the judge's ``cache_tag`` when it has one (an LLM judge's system
    prompt, once it differs from the one these caches were made with), so verdicts asked
    with an older prompt are not reused. Request settings (``params``, temperature) are
    not in the key: keep one cache file per judge setting.

    Judges in one process may share a file. Two processes must not write to the same file
    at once: lines they damage are skipped on load (with a warning) and those verdicts
    are asked again, so damage costs calls, never a wrong verdict or a crash."""

    def __init__(self, judge: Judge, path: str | Path, *, offline: bool = False):
        self.judge = judge
        self.offline = offline  # True: answer only from the cache, never call the judge
        self.path = Path(path)
        self._lock = _file_lock(self.path)
        self._store: dict[str, Verdict] = {}
        self.damaged_lines = 0  # lines in the file that could not be read (skipped)
        if self.path.is_file():
            with self._lock:
                text = self.path.read_bytes().decode("utf-8", errors="replace")
            for line in json_lines(text):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    verdict = Verdict.model_validate(item["verdict"])
                    key = item["key"]
                    if not isinstance(key, str):
                        raise TypeError("key is not a string")
                except (ValueError, TypeError, KeyError):  # pydantic errors are ValueErrors
                    self.damaged_lines += 1
                    continue
                self._store[key] = verdict
        if self.damaged_lines:
            warnings.warn(
                f"{self.path}: {self.damaged_lines} damaged line(s) skipped; "
                "those verdicts will be asked again",
                RuntimeWarning,
                stacklevel=2,
            )
        self.hits = 0

    @property
    def name(self) -> str:
        return self.judge.name

    def key(self, task: JudgeTask) -> str:
        parts: list[Any] = [self.judge.name, task.model_dump(mode="json")]
        if tag := getattr(self.judge, "cache_tag", None):
            parts.append(tag)
        blob = json.dumps(parts, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def ask(self, task: JudgeTask) -> Verdict:
        key = self.key(task)
        with self._lock:
            cached = self._store.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        if self.offline:
            return Verdict(
                task=task.name,
                label="error",
                confidence=0,
                judge=self.name,
                reason="not in cache (offline mode)",
            )
        verdict = self.judge.ask(task)
        if not verdict.failed:
            line = json.dumps({"key": key, "verdict": verdict.model_dump(mode="json")}) + "\n"
            with self._lock:
                self._store[key] = verdict
                self._append(line.encode("utf-8"))
        return verdict

    def _append(self, data: bytes) -> None:
        """Append one line in one write. Call with the file's lock held."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab") as fh:
            if fh.tell() > 0:  # an earlier write cut short leaves no newline: start a new line
                with self.path.open("rb") as rh:
                    rh.seek(-1, os.SEEK_END)
                    if rh.read(1) != b"\n":
                        data = b"\n" + data
            fh.write(data)

    def cache_only(self) -> CachedJudge:
        """A view of the same cache that never calls the judge."""
        view = CachedJudge.__new__(CachedJudge)
        view.__dict__.update(self.__dict__)
        view.offline = True
        return view

    def __len__(self) -> int:
        return len(self._store)
