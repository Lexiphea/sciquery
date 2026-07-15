from __future__ import annotations

import math
import pickle
import re
from collections import Counter
from pathlib import Path

from sciquery.index.base import BaseKeywordIndex

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class TfidfKeywordIndex(BaseKeywordIndex):
    def __init__(self) -> None:
        self.doc_ids: list[str] = []
        self.term_frequencies: list[Counter[str]] = []
        self.idf: dict[str, float] = {}
        self.doc_norms: list[float] = []

    def build(self, doc_ids: list[str], texts: list[str]) -> None:
        if len(doc_ids) != len(texts):
            msg = "doc_ids and texts must have the same length"
            raise ValueError(msg)
        self.doc_ids = list(doc_ids)
        self.term_frequencies = [Counter(_tokenize(text)) for text in texts]
        self.idf = _idf(self.term_frequencies)
        self.doc_norms = [_norm(_tfidf_vector(tf, self.idf)) for tf in self.term_frequencies]

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if k <= 0 or not self.doc_ids:
            return []
        query_vector = _tfidf_vector(Counter(_tokenize(query)), self.idf)
        query_norm = _norm(query_vector)
        if query_norm == 0.0:
            return []
        scored: list[tuple[str, float]] = []
        for doc_id, term_frequency, doc_norm in zip(
            self.doc_ids, self.term_frequencies, self.doc_norms, strict=True
        ):
            if doc_norm == 0.0:
                continue
            score = _dot(query_vector, _tfidf_vector(term_frequency, self.idf)) / (
                query_norm * doc_norm
            )
            if score > 0.0:
                scored.append((doc_id, score))
        return sorted(scored, key=lambda item: item[1], reverse=True)[:k]

    def save(self, path: Path) -> None:
        index_path = _index_path(path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        with index_path.open("wb") as file:
            pickle.dump(
                {
                    "doc_ids": self.doc_ids,
                    "term_frequencies": self.term_frequencies,
                    "idf": self.idf,
                    "doc_norms": self.doc_norms,
                },
                file,
            )

    def load(self, path: Path) -> None:
        index_path = _index_path(path)
        with index_path.open("rb") as file:
            data = pickle.load(file)
        self.doc_ids = list(data["doc_ids"])
        self.term_frequencies = list(data["term_frequencies"])
        self.idf = dict(data["idf"])
        self.doc_norms = list(data["doc_norms"])


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _idf(term_frequencies: list[Counter[str]]) -> dict[str, float]:
    total_docs = len(term_frequencies)
    document_frequency: Counter[str] = Counter()
    for term_frequency in term_frequencies:
        document_frequency.update(term_frequency.keys())
    return {
        term: math.log((1 + total_docs) / (1 + frequency)) + 1.0
        for term, frequency in document_frequency.items()
    }


def _tfidf_vector(term_frequency: Counter[str], idf: dict[str, float]) -> dict[str, float]:
    total = sum(term_frequency.values())
    if total == 0:
        return {}
    return {
        term: (count / total) * idf_value
        for term, count in term_frequency.items()
        if (idf_value := idf.get(term, 0.0)) > 0.0
    }


def _dot(left: dict[str, float], right: dict[str, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(term, 0.0) for term, value in left.items())


def _norm(vector: dict[str, float]) -> float:
    return math.sqrt(sum(value * value for value in vector.values()))


def _index_path(path: Path) -> Path:
    return path if path.suffix else path / "tfidf.pkl"
