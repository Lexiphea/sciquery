from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from sciquery.embedding.base import BaseEmbedder
from sciquery.evaluation.citation_quality import bootstrap_ci


def evaluate_context_relevance(
    records: Sequence[dict],
    embedder: BaseEmbedder,
    *,
    n_boot: int = 1000,
    seed: int | None = 13,
) -> dict[str, object]:
    pairs = [
        (str(record.get("context_sentence") or ""), str(_abstract(record) or ""))
        for record in records
        if record.get("context_sentence") and _abstract(record)
    ]
    if not pairs:
        return {
            "mean_context_relevance": 0.0,
            "context_relevance_ci95": (0.0, 0.0),
            "per_pair": [],
            "num_pairs": 0,
        }

    texts = [text for pair in pairs for text in pair]
    vectors = embedder.embed_texts(texts)
    scores: list[float] = []
    per_pair: list[dict[str, float | int]] = []
    for index in range(0, len(vectors), 2):
        score = _cosine(vectors[index], vectors[index + 1])
        scores.append(score)
        per_pair.append({"pair_index": index // 2, "similarity": score})

    return {
        "mean_context_relevance": float(sum(scores) / len(scores)),
        "context_relevance_ci95": bootstrap_ci(scores, n_boot=n_boot, seed=seed),
        "per_pair": per_pair,
        "num_pairs": len(scores),
    }


def _abstract(record: dict) -> object:
    return record.get("cited_abstract") or record.get("abstract")


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom == 0.0:
        return 0.0
    return float(np.dot(left, right) / denom)
