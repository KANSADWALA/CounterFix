"""Test helpers for response encodings: a fake server on 127.0.0.1 and a simulated old brotli.

``simulate_old_brotli`` makes httpx2 behave as it does with brotli < 1.2 installed (offer ``br``,
then call ``Decompressor.process(data, output_buffer_limit=...)`` on a ``process`` that takes no
keyword arguments), so the Stage C Phase 1 failure can be reproduced in an environment with any
brotli, or none. The fake codec labelled ``br`` is raw deflate: only the simulated decoder reads it.
"""

from __future__ import annotations

import gzip
import json
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import pytest

TEXT = "decoded fine"


def _raw_deflate(data: bytes) -> bytes:
    c = zlib.compressobj(wbits=-15)
    return c.compress(data) + c.flush()


class _OldDecompressor:
    """Like brotli < 1.2: ``process`` takes the data only, no keyword arguments."""

    def __init__(self) -> None:
        self._z = zlib.decompressobj(wbits=-15)

    def process(self, data: bytes, /) -> bytes:
        return self._z.decompress(data)


OLD_BROTLI = SimpleNamespace(
    Decompressor=_OldDecompressor, error=zlib.error, compress=_raw_deflate, __version__="1.1.0"
)


def simulate_old_brotli(monkeypatch: pytest.MonkeyPatch) -> Any:
    """httpx2 as with an old brotli installed. Returns the matching fake ``br`` compressor."""
    decoders = pytest.importorskip("httpx2._decoders")
    client = pytest.importorskip("httpx2._client")
    monkeypatch.setattr(decoders, "brotli", OLD_BROTLI)
    monkeypatch.setitem(decoders.SUPPORTED_DECODERS, "br", decoders.BrotliDecoder)
    monkeypatch.setattr(client, "ACCEPT_ENCODING", "gzip, deflate, br")
    return OLD_BROTLI.compress


def real_brotli_is_old() -> bool | None:
    """None if brotli is not installed; else whether it lacks output_buffer_limit (< 1.2)."""
    try:
        import brotli
    except ImportError:
        return None
    if hasattr(brotli.Decompressor(), "decompress"):  # brotlicffi: httpx2 calls decompress
        return False
    try:
        brotli.Decompressor().process(b"", output_buffer_limit=1)
    except TypeError:
        return True
    return False


_OPENAI = {
    "id": "x",
    "object": "chat.completion",
    "created": 0,
    "model": "m",
    "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": TEXT}}
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
_ANTHROPIC = {
    "id": "x",
    "type": "message",
    "role": "assistant",
    "model": "m",
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "content": [{"type": "text", "text": TEXT}],
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
_CHUNK = {
    "id": "x",
    "object": "chat.completion.chunk",
    "created": 0,
    "model": "m",
    "choices": [{"index": 0, "delta": {"content": TEXT}, "finish_reason": "stop"}],
}


class EncodingServer:
    """Answers OpenAI chat (plain or streamed) and Anthropic messages. ``mode`` is ``honour``
    (the first of br, gzip, deflate the client offers, like a real provider) or a coding to send
    whatever was asked (``identity``, ``gzip``, ``deflate``, ``br``). ``redirect`` answers 307."""

    def __init__(self, br: Any = None) -> None:
        self.mode = "honour"
        self.br = br
        self.redirect = False
        self.requests: list[dict[str, str]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def do_POST(self) -> None:
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({k.lower(): v for k, v in self.headers.items()})
                if outer.redirect:
                    self.send_response(307)
                    self.send_header("Location", "http://127.0.0.1:9/elsewhere")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path.endswith("/messages"):
                    body, ctype = json.dumps(_ANTHROPIC).encode(), "application/json"
                elif req.get("stream"):
                    body = f"data: {json.dumps(_CHUNK)}\n\ndata: [DONE]\n\n".encode()
                    ctype = "text/event-stream"
                else:
                    body, ctype = json.dumps(_OPENAI).encode(), "application/json"
                coding = outer.coding(self.headers.get("Accept-Encoding") or "")
                body = outer.encode(coding, body)
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                if coding != "identity":
                    self.send_header("Content-Encoding", coding)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def coding(self, offered: str) -> str:
        if self.mode != "honour":
            return self.mode
        names = [c.split(";")[0].strip().lower() for c in offered.split(",")]
        usable = ("br", "gzip", "deflate") if self.br else ("gzip", "deflate")
        return next((c for c in usable if c in names), "identity")

    def encode(self, coding: str, body: bytes) -> bytes:
        if coding == "gzip":
            return gzip.compress(body)
        if coding == "deflate":
            return zlib.compress(body)
        if coding == "br":
            assert self.br is not None, "no br compressor"
            return bytes(self.br(body))
        return body

    @property
    def last_accept_encoding(self) -> str | None:
        return self.requests[-1].get("accept-encoding") if self.requests else None

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
