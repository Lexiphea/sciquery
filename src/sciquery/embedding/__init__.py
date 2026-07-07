"""SciQuery embedding subpackage."""

from __future__ import annotations

from sciquery.embedding.chunker import build_paper_text, chunk_sections
from sciquery.embedding.registry import EmbeddingRegistry
from sciquery.embedding.sentence_transformer import SentenceTransformerEmbedder

__all__ = [
    "EmbeddingRegistry",
    "SentenceTransformerEmbedder",
    "build_paper_text",
    "chunk_sections",
]
