from __future__ import annotations

import threading
from collections.abc import Callable

from sciquery.accelerator import resolve_device
from sciquery.retrieval.base import RetrievedItem

Scorer = Callable[[str, list[str]], list[float]]


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str,
        scorer: Scorer | None = None,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.scorer = scorer
        self.device = device
        self._model: object | None = None
        self._model_lock = threading.Lock()

    def rerank(
        self,
        query: str,
        items: list[RetrievedItem],
        top_k: int,
    ) -> list[RetrievedItem]:
        if top_k <= 0 or not items:
            return []

        scores = self._score(query, [item.text for item in items])
        reranked: list[RetrievedItem] = []
        for item, score in zip(items, scores, strict=True):
            breakdown = dict(item.score_breakdown)
            breakdown["cross_encoder"] = float(score)
            reranked.append(
                item.model_copy(
                    update={
                        "score": float(score),
                        "score_breakdown": breakdown,
                    }
                )
            )
        return sorted(reranked, key=lambda item: item.score, reverse=True)[:top_k]

    def warmup(self) -> None:
        if self.scorer is None:
            self._load_model()

    def _score(self, query: str, texts: list[str]) -> list[float]:
        if self.scorer is not None:
            return [float(score) for score in self.scorer(query, texts)]

        model = self._load_model()
        scores = model.predict([(query, text) for text in texts])  # type: ignore[attr-defined]
        return [float(score) for score in scores]

    def _load_model(self) -> object:
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(
                    self.model_name,
                    device=resolve_device(self.device),
                )
        return self._model
