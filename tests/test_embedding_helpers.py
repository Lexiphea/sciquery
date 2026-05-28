"""Shared embedding test helpers."""

from __future__ import annotations

import hashlib

import numpy as np

from sciquery.embedding.base import BaseEmbedder


class FakeEmbedder(BaseEmbedder):
    """Deterministic unit-normalized vectors derived from text hashes."""

    def __init__(self, dim: int = 8, model_name: str = "fake-embedder") -> None:
        self.dim = dim
        self.model_name = model_name

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.embed_query(text) for text in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        values: list[float] = []
        counter = 0
        while len(values) < self.dim:
            digest = hashlib.sha256(f"{text}:{counter}".encode()).digest()
            values.extend(byte / 255.0 for byte in digest)
            counter += 1
        vector = np.asarray(values[: self.dim], dtype=np.float32)
        vector = vector - vector.mean()
        norm = np.linalg.norm(vector)
        return vector / max(float(norm), 1e-12)
