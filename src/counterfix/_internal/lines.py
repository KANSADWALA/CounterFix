"""JSON-lines files: read them without breaking on odd characters, append without gluing.

``str.splitlines()`` also splits on U+2028, U+2029 and U+0085, which may appear unescaped
inside a JSON string, so one such character in an answer would cut its line in two.
"""

from __future__ import annotations

import codecs
import os
from pathlib import Path


def json_lines(text: str) -> list[str]:
    """The lines of a JSON-lines text: split on line feeds only."""
    return [line.rstrip("\r") for line in text.split("\n")]


def decode(data: bytes, errors: str = "strict") -> str:
    """Text of a file's bytes, by its byte-order mark: UTF-16 (Windows PowerShell 5.1 writes
    ``>`` output as UTF-16 LE), UTF-8 with a BOM (Excel, PowerShell), else UTF-8."""
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors=errors)
    return data.decode("utf-8-sig", errors=errors)


def read_text(path: str | Path) -> str:
    """The text of a file you give counterfix, whatever BOM it starts with (see decode)."""
    return decode(Path(path).read_bytes())


def read_json_lines(path: str | Path) -> list[str]:
    """The lines of the file, without a byte-order mark (PowerShell and Excel write one).
    A character cut in half by a crash does not make the other lines unreadable."""
    return json_lines(decode(Path(path).read_bytes(), errors="replace"))


def cut_off(line: str) -> bool:
    """A line that starts as a JSON object and was cut short (a crash while writing)."""
    return line.lstrip().startswith("{") and not line.rstrip().endswith("}")


def append_line(path: str | Path, line: str) -> None:
    """Append one line in one write; after a line a crash cut short, start on a new one."""
    data = line.encode("utf-8", errors="replace") + b"\n"
    path = Path(path)
    with path.open("ab") as out:
        if out.tell() > 0:
            with path.open("rb") as before:
                before.seek(-1, os.SEEK_END)
                if before.read(1) != b"\n":
                    data = b"\n" + data
        out.write(data)
