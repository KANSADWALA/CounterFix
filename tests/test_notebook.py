"""The Colab notebook runs from top to bottom without a key and without a model call."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).parent.parent / "examples" / "quickstart.ipynb"


def test_the_notebook_runs_without_a_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    cells = json.loads(NOTEBOOK.read_text("utf-8"))["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    names: dict[str, object] = {"__name__": "__main__"}
    for source in code:
        if not source.startswith("%pip"):
            exec(compile(source, NOTEBOOK.name, "exec"), names)
    out = capsys.readouterr().out
    for said in ("F1 Truncation", "F2 Format break", "F6 Dropped instruction"):
        assert said in out
    assert "passed 5/5 vs retry 0/6, p=0.002 -> VERIFIED" in out  # part 2, as its text says
    assert "too often for any change to be shown to do better" in out  # part 3
    assert out.count("status: VERIFIED") == 2  # parts 2 and 4, not 3
    assert "part 5 is skipped" in out
