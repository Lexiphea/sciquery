"""BM25 keyword index."""

from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from sciquery.index.base import BaseKeywordIndex

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Bm25Index(BaseKeywordIndex):
    """BM25Okapi wrapper over string ids."""

    def __init__(self) -> None:
        self.doc_ids: list[str] = []
        self.tokenized_corpus: list[list[str]] = []
        self._index: BM25Okapi | None = None

    def build(self, doc_ids: list[str], texts: list[str]) -> None:
        if len(doc_ids) != len(texts):
            msg = "doc_ids and texts must have the same length"
            raise ValueError(msg)
        self.doc_ids = list(doc_ids)
        self.tokenized_corpus = [_tokenize(text) for text in texts]
        self._index = BM25Okapi(self.tokenized_corpus) if self.tokenized_corpus else None

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if k <= 0 or self._index is None:
            return []
        scores = self._index.get_scores(_tokenize(query))
        order = np.argsort(scores)[::-1][:k]
        return [
            (self.doc_ids[int(index)], float(scores[int(index)]))
            for index in order
            if scores[int(index)] > 0.0
        ]

    def save(self, path: Path) -> None:
        index_path = _index_path(path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        with index_path.open("wb") as file:
            pickle.dump(
                {
                    "doc_ids": self.doc_ids,
                    "tokenized_corpus": self.tokenized_corpus,
                },
                file,
            )

    def load(self, path: Path) -> None:
        index_path = _index_path(path)
        with index_path.open("rb") as file:
            data = pickle.load(file)
        self.doc_ids = list(data["doc_ids"])
        self.tokenized_corpus = list(data["tokenized_corpus"])
        self._index = BM25Okapi(self.tokenized_corpus) if self.tokenized_corpus else None


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _index_path(path: Path) -> Path:
    return path if path.suffix else path / "bm25.pkl"
