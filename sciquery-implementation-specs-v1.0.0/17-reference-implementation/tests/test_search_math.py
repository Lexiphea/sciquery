from __future__ import annotations

from sciquery.application.services import _tokens


def test_token_normalization() -> None:
    assert _tokens("Graph-RAG and HNSW") == {"graph", "rag", "and", "hnsw"}
