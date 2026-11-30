"""counterfix reads LlamaIndex objects by duck typing; these tests use the real classes.

They run only where llama-index-core is installed (it is not a counterfix dependency).
Without it, tests/test_rag.py covers the same paths with stand-in objects.
"""

from __future__ import annotations

import pytest

from conftest import FakeClient, FakeCompletions, make_response

core = pytest.importorskip("llama_index.core")
from llama_index.core.base.response.schema import Response  # noqa: E402
from llama_index.core.schema import Document, NodeWithScore, TextNode  # noqa: E402

import counterfix  # noqa: E402
from counterfix.detect.retrieval import (  # noqa: E402
    CHUNKS_KEY,
    chunks_of,
    record_from_llamaindex,
    record_from_output,
    to_chunks,
)


def _response() -> Response:
    return Response(
        response="Paris.",
        source_nodes=[
            NodeWithScore(
                node=TextNode(text="Paris is the capital of France.", id_="doc-1"), score=0.9
            ),
            NodeWithScore(node=TextNode(text="Lyon is a city in France.", id_="doc-2"), score=0.4),
        ],
    )


def test_record_from_a_real_llamaindex_response() -> None:
    rec = record_from_llamaindex("What is the capital of France?", _response(), relevant=["doc-1"])
    assert rec.answer_text == "Paris."
    chunks = chunks_of(rec)
    assert [c.id for c in chunks] == ["doc-1", "doc-2"]
    assert [c.score for c in chunks] == [0.9, 0.4]
    assert chunks[0].text == "Paris is the capital of France."
    assert rec.metadata["relevant"] == ["doc-1"]


def test_real_nodes_with_and_without_scores_and_documents() -> None:
    doc = Document(text="A whole document.", id_="d-9")
    chunks = to_chunks([TextNode(text="plain node", id_="n-1"), doc])
    assert [(c.text, c.id, c.score) for c in chunks] == [
        ("plain node", "n-1", None),
        ("A whole document.", "d-9", None),
    ]
    assert [c.id for c in to_chunks(_response())] == ["doc-1", "doc-2"]  # its source_nodes


def test_app_output_and_live_context_accept_llamaindex_objects() -> None:
    rec = record_from_output("Capital of France?", _response())
    assert rec.answer_text == "Paris." and [c.id for c in chunks_of(rec)] == ["doc-1", "doc-2"]

    seen: list[counterfix.CallRecord] = []
    client = counterfix.guard(
        FakeClient(FakeCompletions(make_response("Paris."))),
        config=counterfix.Config(on_diagnosis=lambda r, d: seen.append(r)),
    )
    with counterfix.context(chunks=_response().source_nodes):
        client.chat.completions.create(model="m", messages=[{"role": "user", "content": "?"}])
    assert [c["id"] for c in seen[0].metadata[CHUNKS_KEY]] == ["doc-1", "doc-2"]
