"""Which compressed response encodings counterfix asks for on the clients it builds.

openai >= 3 (and anthropic >= 2) send requests through httpx2, which offers ``br`` whenever any
``brotli`` package is importable but decodes it with ``Decompressor.process(data,
output_buffer_limit=...)``, a keyword only brotli >= 1.2 accepts. With an older brotli
installed, every brotli-compressed reply fails with ``TypeError: process() takes no keyword
arguments``. gzip and deflate are decoded by Python's own zlib, so asking for those works in
every environment. The header is a request: a server that ignores it can still send brotli.
"""

from __future__ import annotations

from collections.abc import Mapping

ACCEPT_ENCODING = "gzip, deflate"


def with_accept_encoding(headers: Mapping[str, str] | None = None) -> dict[str, str]:
    """``headers`` plus ``Accept-Encoding: gzip, deflate``, unless they already set one (any
    letter case): a caller's own choice is kept."""
    out = dict(headers or {})
    if not any(key.lower() == "accept-encoding" for key in out):
        out["Accept-Encoding"] = ACCEPT_ENCODING
    return out
