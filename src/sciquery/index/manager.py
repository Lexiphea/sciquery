from __future__ import annotations

import json
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from sciquery.index.hnsw import HnswVectorIndex

MetadataLookup = Callable[[str], dict[str, Any] | None]
EntityPredicate = Callable[[str], bool]

# ``notes`` (F14) is deliberately last and deliberately separate: it holds the
# reader's own writing, and nothing in the retrieval service or /synthesize
# reaches into it. Only the ``search_my_notes`` chat tool queries it.
NAMESPACES = ("papers", "chunks", "citation_contexts", "general_papers", "notes")


@dataclass
class _NamespaceState:
    index: HnswVectorIndex
    int_to_entity: dict[int, str] = field(default_factory=dict)
    entity_to_int: dict[str, int] = field(default_factory=dict)
    next_id: int = 0


class IndexManager:
    def __init__(
        self,
        dim: int | None = None,
        *,
        metadata_lookup: MetadataLookup | None = None,
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 100,
        initial_capacity: int = 1024,
    ) -> None:
        self.dim = dim
        self.metadata_lookup = metadata_lookup
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.initial_capacity = initial_capacity
        # Serialises id-map/index mutations so concurrent uploads running in the
        # FastAPI threadpool cannot interleave next_id/entity map updates.
        self._write_lock = threading.Lock()
        self.namespaces = {
            namespace: _NamespaceState(
                HnswVectorIndex(
                    dim,
                    m=m,
                    ef_construction=ef_construction,
                    ef_search=ef_search,
                    initial_capacity=initial_capacity,
                )
            )
            for namespace in NAMESPACES
        }

    def add_papers(self, ids: list[str], vectors: np.ndarray) -> None:
        self._add("papers", ids, vectors)

    def add_general_papers(self, ids: list[str], vectors: np.ndarray) -> None:
        self._add("general_papers", ids, vectors)

    def add_chunks(self, ids: list[str], vectors: np.ndarray) -> None:
        self._add("chunks", ids, vectors)

    def add_contexts(self, ids: list[str], vectors: np.ndarray) -> None:
        self._add("citation_contexts", ids, vectors)

    def add_notes(self, ids: list[str], vectors: np.ndarray) -> None:
        self._add("notes", ids, vectors)

    def search_notes(
        self,
        vector: np.ndarray,
        k: int,
        allow_ids: EntityPredicate | None = None,
    ) -> list[tuple[str, float]]:
        """Nearest reader notes. Deliberately has no ``filters`` parameter: the
        paper metadata filters are a corpus concept and notes are not corpus."""
        return self._search("notes", vector, k, None, allow_ids)

    def remove(self, namespace: str, ids: list[str]) -> None:
        """Retire ``ids`` from ``namespace``: index node and id mapping both."""
        state = self._state(namespace)
        with self._write_lock:
            int_ids = [
                state.entity_to_int.pop(entity_id)
                for entity_id in dict.fromkeys(ids)
                if entity_id in state.entity_to_int
            ]
            for int_id in int_ids:
                state.int_to_entity.pop(int_id, None)
            state.index.remove(int_ids)

    def search_papers(
        self,
        vector: np.ndarray,
        k: int,
        filters: dict[str, Any] | None = None,
        allow_ids: EntityPredicate | None = None,
    ) -> list[tuple[str, float]]:
        return self._search("papers", vector, k, filters, allow_ids)

    def search_general_papers(
        self,
        vector: np.ndarray,
        k: int,
        filters: dict[str, Any] | None = None,
        allow_ids: EntityPredicate | None = None,
    ) -> list[tuple[str, float]]:
        return self._search("general_papers", vector, k, filters, allow_ids)

    def search_chunks(
        self,
        vector: np.ndarray,
        k: int,
        filters: dict[str, Any] | None = None,
        allow_ids: EntityPredicate | None = None,
    ) -> list[tuple[str, float]]:
        return self._search("chunks", vector, k, filters, allow_ids)

    def search_contexts(
        self,
        vector: np.ndarray,
        k: int,
        filters: dict[str, Any] | None = None,
        allow_ids: EntityPredicate | None = None,
    ) -> list[tuple[str, float]]:
        return self._search("citation_contexts", vector, k, filters, allow_ids)

    def get_vector(self, namespace: str, entity_id: str) -> np.ndarray | None:
        return self.get_vectors(namespace, [entity_id]).get(entity_id)

    def get_vectors(self, namespace: str, ids: list[str]) -> dict[str, np.ndarray]:
        state = self._state(namespace)
        int_ids = [
            state.entity_to_int[entity_id] for entity_id in ids if entity_id in state.entity_to_int
        ]
        if not int_ids:
            return {}
        vectors_by_int_id = state.index.get_vectors(int_ids)
        return {
            state.int_to_entity[int_id]: vector
            for int_id, vector in vectors_by_int_id.items()
            if int_id in state.int_to_entity
        }

    def save_all(self, index_dir: Path | str) -> None:
        root = Path(index_dir)
        root.mkdir(parents=True, exist_ok=True)
        for namespace in self.namespaces:
            self.save_namespace(root, namespace)

    def save_namespace(self, index_dir: Path | str, namespace: str) -> None:
        """Persist one namespace. Lets a single-row write (a note) avoid paying
        for a full-corpus save."""
        state = self._state(namespace)
        namespace_dir = Path(index_dir) / namespace
        if state.index.count == 0:
            if namespace_dir.exists():
                shutil.rmtree(namespace_dir)
            return
        namespace_dir.mkdir(parents=True, exist_ok=True)
        state.index.save(namespace_dir / "vector")
        self._save_id_map(state, namespace_dir / "id_map.json")

    def load_all(self, index_dir: Path | str) -> None:
        root = Path(index_dir)
        for namespace in NAMESPACES:
            namespace_dir = root / namespace
            if not namespace_dir.exists():
                continue
            if (
                not (namespace_dir / "vector" / "index.json").exists()
                or not (namespace_dir / "id_map.json").exists()
            ):
                continue
            state = self.namespaces[namespace]
            state.index.load(namespace_dir / "vector")
            self._load_id_map(state, namespace_dir / "id_map.json")

    def rebuild(
        self,
        namespace: str,
        ids: list[str] | None = None,
        vectors: np.ndarray | None = None,
    ) -> None:
        state = self._state(namespace)
        with self._write_lock:
            state.index = HnswVectorIndex(
                None,
                m=self.m,
                ef_construction=self.ef_construction,
                ef_search=self.ef_search,
                initial_capacity=self.initial_capacity,
            )
            state.int_to_entity.clear()
            state.entity_to_int.clear()
            state.next_id = 0
        if ids is not None or vectors is not None:
            if ids is None or vectors is None:
                msg = "ids and vectors must be provided together"
                raise ValueError(msg)
            self._add(namespace, ids, vectors)

    def _add(self, namespace: str, ids: list[str], vectors: np.ndarray) -> None:
        state = self._state(namespace)
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2:
            msg = "vectors must be a 2D array"
            raise ValueError(msg)
        if len(ids) != vectors.shape[0]:
            msg = "ids and vectors must have the same length"
            raise ValueError(msg)

        with self._write_lock:
            int_ids: list[int] = []
            vector_by_int_id: dict[int, np.ndarray] = {}
            for offset, entity_id in enumerate(ids):
                if entity_id in state.entity_to_int:
                    int_id = state.entity_to_int[entity_id]
                else:
                    int_id = state.next_id
                    state.next_id += 1
                    state.entity_to_int[entity_id] = int_id
                    state.int_to_entity[int_id] = entity_id
                if int_id not in vector_by_int_id:
                    int_ids.append(int_id)
                vector_by_int_id[int_id] = vectors[offset]

            if int_ids:
                state.index.add(
                    int_ids, np.vstack([vector_by_int_id[int_id] for int_id in int_ids])
                )

    def _search(
        self,
        namespace: str,
        vector: np.ndarray,
        k: int,
        filters: dict[str, Any] | None,
        allow_ids: EntityPredicate | None = None,
    ) -> list[tuple[str, float]]:
        if k <= 0:
            return []
        state = self._state(namespace)
        predicate = allow_ids
        if predicate is None and filters:
            predicate = lambda entity_id: self._matches_filters(entity_id, filters)  # noqa: E731
        if predicate is None:
            raw_results = state.index.search(vector, k)
        else:
            # Resolve each ANN-visited label to its entity id once per query and
            # evaluate the predicate at the ANN layer (index.search(allow=...)),
            # so restrictive filters keep full recall instead of losing matches
            # that fall outside an unfiltered top-k.
            cache: dict[int, bool] = {}

            def allow(label: int) -> bool:
                cached = cache.get(label)
                if cached is None:
                    entity_id = state.int_to_entity.get(label)
                    cached = entity_id is not None and predicate(entity_id)
                    cache[label] = cached
                return cached

            raw_results = state.index.search(vector, k, allow=allow)
        return [
            (state.int_to_entity[int_id], score)
            for int_id, score in raw_results
            if int_id in state.int_to_entity
        ]

    def _matches_filters(self, entity_id: str, filters: dict[str, Any]) -> bool:
        if self.metadata_lookup is None:
            return True
        metadata = self.metadata_lookup(entity_id) or {}
        year = metadata.get("year")
        if filters.get("year_min") is not None and (year is None or year < filters["year_min"]):
            return False
        if filters.get("year_max") is not None and (year is None or year > filters["year_max"]):
            return False
        if filters.get("venue") is not None and metadata.get("venue") != filters["venue"]:
            return False
        if filters.get("source") is not None and metadata.get("source") != filters["source"]:
            return False
        categories = filters.get("categories")
        return not categories or _matches_categories(metadata, categories)

    def _state(self, namespace: str) -> _NamespaceState:
        if namespace not in self.namespaces:
            msg = f"unknown namespace: {namespace}"
            raise ValueError(msg)
        return self.namespaces[namespace]

    @staticmethod
    def _save_id_map(state: _NamespaceState, path: Path) -> None:
        with path.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "next_id": state.next_id,
                    "int_to_entity": {
                        str(int_id): entity_id
                        for int_id, entity_id in sorted(state.int_to_entity.items())
                    },
                },
                file,
                indent=2,
                sort_keys=True,
            )

    @staticmethod
    def _load_id_map(state: _NamespaceState, path: Path) -> None:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        state.next_id = int(data["next_id"])
        state.int_to_entity = {
            int(int_id): str(entity_id) for int_id, entity_id in data["int_to_entity"].items()
        }
        state.entity_to_int = {
            entity_id: int_id for int_id, entity_id in state.int_to_entity.items()
        }


def _matches_categories(metadata: dict[str, Any], categories: list[str]) -> bool:
    """Match persisted category-like metadata against the requested categories.

    The Paper model has no dedicated ``categories`` column; the closest
    persisted signals are ``field_of_study`` (a single string) and ``keywords``
    (a list). A paper matches when either overlaps the requested set
    (case-insensitive).
    """
    wanted = {str(value).lower() for value in categories}
    field_of_study = metadata.get("field_of_study")
    if isinstance(field_of_study, str) and field_of_study.lower() in wanted:
        return True
    keywords = metadata.get("keywords") or []
    return any(isinstance(kw, str) and kw.lower() in wanted for kw in keywords)
