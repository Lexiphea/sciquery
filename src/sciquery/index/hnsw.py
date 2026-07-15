from __future__ import annotations

import json
from pathlib import Path

import hnswlib
import numpy as np

from sciquery.index.base import BaseVectorIndex


class HnswVectorIndex(BaseVectorIndex):
    def __init__(
        self,
        dim: int | None = None,
        *,
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 100,
        initial_capacity: int = 1024,
    ) -> None:
        self.dim = dim
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.initial_capacity = max(1, initial_capacity)
        self._index: hnswlib.Index | None = None
        self._ids: set[int] = set()
        self._count = 0
        self._max_elements = self.initial_capacity
        if dim is not None:
            self._init_index(self.initial_capacity)

    @property
    def count(self) -> int:
        return self._count

    @property
    def max_elements(self) -> int:
        return self._max_elements

    def add(self, ids: list[int], vectors: np.ndarray) -> None:
        if len(ids) == 0:
            return
        vectors = _as_2d_float32(vectors)
        if len(ids) != vectors.shape[0]:
            msg = "ids and vectors must have the same length"
            raise ValueError(msg)

        if self.dim is None:
            self.dim = int(vectors.shape[1])
            self._init_index(max(self.initial_capacity, len(ids)))
        elif vectors.shape[1] != self.dim:
            msg = f"expected vectors with dim {self.dim}, got {vectors.shape[1]}"
            raise ValueError(msg)

        deduped_ids: list[int] = []
        vector_by_id: dict[int, np.ndarray] = {}
        for offset, item_id in enumerate(ids):
            if item_id not in vector_by_id:
                deduped_ids.append(item_id)
            vector_by_id[item_id] = vectors[offset]

        new_ids = {item_id for item_id in deduped_ids if item_id not in self._ids}
        self._ensure_capacity(self._count + len(new_ids))
        deduped_vectors = np.vstack([vector_by_id[item_id] for item_id in deduped_ids])
        self._require_index().add_items(
            _normalize(deduped_vectors),
            np.asarray(deduped_ids, dtype=np.int64),
        )
        self._ids.update(deduped_ids)
        self._count += len(new_ids)

    def search(self, vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        if k <= 0 or self._count == 0:
            return []
        query = np.asarray(vector, dtype=np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)
        if self.dim is not None and query.shape[1] != self.dim:
            msg = f"expected query dim {self.dim}, got {query.shape[1]}"
            raise ValueError(msg)
        labels, distances = self._require_index().knn_query(
            _normalize(query),
            k=min(k, self._count),
        )
        return [
            (int(label), float(1.0 - distance))
            for label, distance in zip(labels[0], distances[0], strict=True)
        ]

    def get_vectors(self, ids: list[int]) -> dict[int, np.ndarray]:
        if not ids or self._count == 0:
            return {}
        existing_ids = [item_id for item_id in ids if item_id in self._ids]
        if not existing_ids:
            return {}
        vectors = self._require_index().get_items(np.asarray(existing_ids, dtype=np.int64))
        vectors = _as_2d_float32(vectors)
        return {
            item_id: vector
            for item_id, vector in zip(existing_ids, vectors, strict=True)
        }

    def save(self, path: Path) -> None:
        index_path, metadata_path = _index_paths(path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "dim": self.dim,
            "m": self.m,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "count": self._count,
            "max_elements": self._max_elements,
            "ids": sorted(self._ids),
        }
        if self._index is not None:
            self._index.save_index(str(index_path))
        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, sort_keys=True)

    def load(self, path: Path) -> None:
        index_path, metadata_path = _index_paths(path)
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        metadata_dim = metadata.get("dim")
        self.dim = int(metadata_dim) if metadata_dim is not None else None
        self.m = int(metadata["m"])
        self.ef_construction = int(metadata["ef_construction"])
        self.ef_search = int(metadata["ef_search"])
        self._count = int(metadata.get("count", 0))
        self._max_elements = max(1, int(metadata.get("max_elements", self.initial_capacity)))
        self._ids = {int(item_id) for item_id in metadata.get("ids", [])}

        if self.dim is None:
            if self._count > 0:
                msg = "persisted non-empty index is missing vector dimension"
                raise ValueError(msg)
            self._index = None
            self._ids.clear()
            self._count = 0
            return

        self._index = hnswlib.Index(space="cosine", dim=self.dim)
        if self._count > 0:
            self._index.load_index(str(index_path), max_elements=self._max_elements)
            self._index.set_ef(self.ef_search)
        else:
            self._init_index(self._max_elements)

    def _init_index(self, capacity: int) -> None:
        if self.dim is None:
            msg = "dim must be set before initializing the index"
            raise ValueError(msg)
        self._max_elements = max(1, capacity)
        self._index = hnswlib.Index(space="cosine", dim=self.dim)
        self._index.init_index(
            max_elements=self._max_elements,
            ef_construction=self.ef_construction,
            M=self.m,
        )
        self._index.set_ef(self.ef_search)

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self._max_elements:
            return
        new_capacity = max(needed, self._max_elements * 2)
        self._require_index().resize_index(new_capacity)
        self._max_elements = new_capacity

    def _require_index(self) -> hnswlib.Index:
        if self._index is None:
            msg = "index is not initialized"
            raise RuntimeError(msg)
        return self._index


def _index_paths(path: Path) -> tuple[Path, Path]:
    if path.suffix:
        return path, path.with_suffix(f"{path.suffix}.json")
    return path / "index.hnsw", path / "index.json"


def _as_2d_float32(vectors: np.ndarray) -> np.ndarray:
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2:
        msg = "vectors must be a 2D array"
        raise ValueError(msg)
    return array


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)
