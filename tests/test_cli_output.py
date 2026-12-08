"""The command line's output when stdout and stderr cannot hold every character.

Redirected or piped output on Windows (PowerShell ``>``, ``Out-File``, a pipe, a CI log) is
encoded in the ANSI code page, often cp1252, which has no Hindi or emoji. Python gives such a
stream the ``surrogateescape`` error handler on Windows (seen natively with Python 3.10 and
3.12: ``cp1252 surrogateescape``), and ``strict`` when PYTHONIOENCODING names only an encoding;
both raise. The command used to end with a UnicodeEncodeError and nothing written (audit
2026-12-08, C-01). These tests set the same encoding and handler with PYTHONIOENCODING, so
they reproduce it on any platform. Offline: the commands read a local log, nothing is sent.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import counterfix
from counterfix.cli import main

PROMPT = "तीन चरण बताइए 🙂"  # "name three steps", with an emoji
ESCAPED = "\\u0924\\u0940\\u0928"  # how "तीन" reads once escaped
EMOJI = "\\U0001f642"
SRC = str(Path(counterfix.__file__).resolve().parent.parent)
WINDOWS = "cp1252:surrogateescape"  # what Python on Windows gives redirected output
STRICT = "cp1252"  # PYTHONIOENCODING with an encoding only: the strict handler
UNSAFE = [WINDOWS, STRICT]


def _log(tmp_path: Path) -> Path:
    path = tmp_path / "calls.jsonl"
    row = {
        "id": "call-hi",
        "provider": "openai",
        "model": "m",
        "messages": [{"role": "user", "content": PROMPT}],
        "params": {"max_tokens": 64},
        "response_text": "पहला चरण",
        "finish_reason": "length",
    }
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _env(encoding: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
    env["PYTHONIOENCODING"] = encoding
    env["PYTHONPATH"] = os.pathsep.join([SRC, *filter(None, [env.get("PYTHONPATH")])])
    return env


def _run(
    args: list[str], encoding: str, cwd: Path, stdout: object = subprocess.PIPE
) -> tuple[int, bytes, bytes]:
    proc = subprocess.run(
        [sys.executable, "-m", "counterfix", *args],
        stdout=stdout,  # type: ignore[arg-type]
        stderr=subprocess.PIPE,
        env=_env(encoding),
        cwd=cwd,
        timeout=120,
        check=False,
    )
    return proc.returncode, proc.stdout or b"", proc.stderr


@pytest.mark.parametrize("encoding", UNSAFE)
def test_report_redirected_to_a_cp1252_file_is_written_in_full(
    tmp_path: Path, encoding: str
) -> None:
    log = _log(tmp_path)
    out = tmp_path / "report.txt"
    with out.open("wb") as handle:
        code, _, err = _run(["diagnose", str(log)], encoding, tmp_path, stdout=handle)
    text = out.read_bytes().decode("cp1252")
    assert code == 0, err.decode("cp1252", "replace")
    assert b"Traceback" not in err and b"UnicodeEncodeError" not in err
    assert "F1 Truncation" in text and "1 call(s) checked" in text
    assert ESCAPED in text and EMOJI in text  # escaped, not lost


@pytest.mark.parametrize("encoding", UNSAFE)
def test_report_piped_through_cp1252_is_written_in_full(tmp_path: Path, encoding: str) -> None:
    code, out, err = _run(["diagnose", str(_log(tmp_path))], encoding, tmp_path)
    assert code == 0 and b"Traceback" not in err
    text = out.decode("cp1252")
    assert "F1 Truncation" in text and ESCAPED in text and EMOJI in text


@pytest.mark.parametrize("encoding", UNSAFE)
def test_an_error_message_with_non_ascii_text_is_printed_not_raised(
    tmp_path: Path, encoding: str
) -> None:
    # The message for a missing file names the file: it is printed (to stdout) and the
    # command exits 2, instead of a UnicodeEncodeError traceback.
    code, out, err = _run(["diagnose", "नहीं.jsonl"], encoding, tmp_path)
    assert code == 2 and b"Traceback" not in err
    assert "No such file" in out.decode("cp1252") and "\\u0928" in out.decode("cp1252")


@pytest.mark.parametrize("encoding", UNSAFE)
def test_a_usage_error_on_stderr_keeps_the_non_ascii_value(tmp_path: Path, encoding: str) -> None:
    code, _, err = _run(["diagnose", str(_log(tmp_path)), "--from", "हिन्दी"], encoding, tmp_path)
    text = err.decode("cp1252")
    assert code == 2 and "Traceback" not in text
    assert "invalid choice" in text and "\\u0939" in text


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8:surrogateescape"])
def test_utf8_output_is_written_unchanged(tmp_path: Path, encoding: str) -> None:
    code, out, _ = _run(["diagnose", str(_log(tmp_path))], encoding, tmp_path)
    assert code == 0
    text = out.decode("utf-8")
    assert "तीन" in text and "🙂" in text and ESCAPED not in text


def test_an_error_handler_you_chose_is_kept(tmp_path: Path) -> None:
    code, out, _ = _run(["diagnose", str(_log(tmp_path))], "cp1252:replace", tmp_path)
    text = out.decode("cp1252")
    assert code == 0 and "???" in text and ESCAPED not in text


def _stream(encoding: str, errors: str) -> io.TextIOWrapper:
    return io.TextIOWrapper(io.BytesIO(), encoding=encoding, errors=errors)


@pytest.mark.parametrize("errors", ["surrogateescape", "strict"])
def test_unsafe_stdout_and_stderr_are_made_safe_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, errors: str
) -> None:
    out, err = _stream("cp1252", errors), _stream("cp1252", errors)
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    assert main(["diagnose", str(_log(tmp_path))]) == 0
    with pytest.raises(SystemExit) as stop:  # argparse writes its error to stderr
        main(["diagnose", str(_log(tmp_path)), "--from", "हिन्दी"])
    assert stop.value.code == 2
    for stream in (out, err):
        stream.flush()
        assert stream.errors == "backslashreplace" and stream.encoding == "cp1252"
    assert ESCAPED in out.buffer.getvalue().decode("cp1252")  # type: ignore[attr-defined]
    assert "\\u0939" in err.buffer.getvalue().decode("cp1252")  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("encoding", "errors"),
    [("utf-8", "surrogateescape"), ("cp1252", "replace"), ("cp1252", "xmlcharrefreplace")],
)
def test_utf8_surrogateescape_and_chosen_handlers_are_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, encoding: str, errors: str
) -> None:
    out, err = _stream(encoding, errors), _stream(encoding, errors)
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    assert main(["diagnose", str(_log(tmp_path))]) == 0
    assert (out.errors, err.errors) == (errors, errors)
    assert out.encoding == encoding
