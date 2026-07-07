"""SentenceTransformers embedding backend."""

from __future__ import annotations

from typing import Any

import numpy as np

from sciquery.embedding.base import BaseEmbedder


class SentenceTransformerEmbedder(BaseEmbedder):
    """Lazy-loading SentenceTransformer embedder."""

    def __init__(
        self,
        model_name: str,
        *,
        batch_size: int = 32,
        device: str | None = None,
        encode_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.encode_kwargs = encode_kwargs or {}
        self._model: Any | None = None

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        embeddings = self._get_model().encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
            **self.encode_kwargs,
        )
        return _normalize(np.asarray(embeddings, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_texts([text])[0]

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)
