from __future__ import annotations

import threading
from typing import Any

import numpy as np

from sciquery.accelerator import resolve_device
from sciquery.embedding.base import BaseEmbedder


class SentenceTransformerEmbedder(BaseEmbedder):
    def __init__(
        self,
        model_name: str,
        *,
        batch_size: int = 32,
        device: str | None = None,
        encode_kwargs: dict[str, Any] | None = None,
        target_dim: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.encode_kwargs = encode_kwargs or {}
        self.target_dim = target_dim
        self._model: Any | None = None
        self._model_lock = threading.Lock()

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.target_dim or 0), dtype=np.float32)

        embeddings = self._get_model().encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
            **self.encode_kwargs,
        )
        vectors = np.asarray(embeddings, dtype=np.float32)
        if self.target_dim is not None:
            if self.target_dim <= 0:
                msg = "target_dim must be positive"
                raise ValueError(msg)
            if self.target_dim > vectors.shape[1]:
                msg = f"target_dim {self.target_dim} exceeds embedding dim {vectors.shape[1]}"
                raise ValueError(msg)
            vectors = vectors[:, : self.target_dim]
        return _normalize(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_texts([text])[0]

    def warmup(self) -> None:
        self.embed_query("sciquery startup readiness")

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(
                    self.model_name,
                    device=resolve_device(self.device),
                )
        return self._model


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)
