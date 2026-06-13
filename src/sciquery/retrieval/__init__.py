"""SciQuery retrieval subpackage."""

from __future__ import annotations

from sciquery.retrieval.base import BaseRetriever, RetrievalMode, RetrievedItem
from sciquery.retrieval.fusion import diversify, fuse, normalize_scores
from sciquery.retrieval.rerank import CrossEncoderReranker
from sciquery.retrieval.service import Retriever

__all__ = [
    "BaseRetriever",
    "CrossEncoderReranker",
    "RetrievedItem",
    "RetrievalMode",
    "Retriever",
    "diversify",
    "fuse",
    "normalize_scores",
]
