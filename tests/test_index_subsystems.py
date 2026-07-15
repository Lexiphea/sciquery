from __future__ import annotations

from pathlib import Path

import numpy as np

from sciquery.index.bm25 import Bm25Index
from sciquery.index.hnsw import HnswVectorIndex
from sciquery.index.manager import IndexManager
from sciquery.index.tfidf import TfidfKeywordIndex


def test_hnsw_add_search_persistence_and_growth(tmp_path: Path) -> None:
    vectors = _normalized(
        np.asarray(
            [
                [1.0, 0.0, 0.0],
                [0.9, 0.1, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
    )
    index = HnswVectorIndex(dim=3, initial_capacity=2, ef_search=20)
    index.add([10, 11, 12, 13], vectors)

    assert index.count == 4
    assert index.max_elements >= 4
    assert index.search(vectors[0], k=1)[0][0] == 10

    index.save(tmp_path / "hnsw.bin")
    reloaded = HnswVectorIndex()
    reloaded.load(tmp_path / "hnsw.bin")

    results = reloaded.search(vectors[0], k=2)
    assert results[0][0] == 10
    assert results[0][1] > results[1][1]


def test_hnsw_readding_existing_id_replaces_vector() -> None:
    index = HnswVectorIndex(dim=2, initial_capacity=2, ef_search=20)
    index.add([7], np.asarray([[1.0, 0.0]], dtype=np.float32))
    index.add([8], np.asarray([[1.0, 0.0]], dtype=np.float32))

    index.add([7], np.asarray([[0.0, 1.0]], dtype=np.float32))

    assert index.count == 2
    assert index.search(np.asarray([0.0, 1.0], dtype=np.float32), k=1)[0][0] == 7


def test_bm25_ranking_and_persistence(tmp_path: Path) -> None:
    index = Bm25Index()
    index.build(
        ["d1", "d2", "d3"],
        [
            "neural retrieval with citations",
            "graph databases and edges",
            "statistical parsing for papers",
        ],
    )

    assert index.search("citations", k=2)[0][0] == "d1"
    assert index.search("no-overlap-token", k=2) == []

    index.save(tmp_path / "bm25")
    reloaded = Bm25Index()
    reloaded.load(tmp_path / "bm25")

    assert reloaded.search("citations", k=1)[0][0] == "d1"


def test_tfidf_ranking_and_persistence(tmp_path: Path) -> None:
    index = TfidfKeywordIndex()
    index.build(
        ["d1", "d2", "d3"],
        [
            "neural retrieval with citations citations",
            "graph databases and edges",
            "statistical parsing for papers",
        ],
    )

    assert index.search("citations retrieval", k=2)[0][0] == "d1"
    assert index.search("no-overlap-token", k=2) == []

    index.save(tmp_path / "tfidf")
    reloaded = TfidfKeywordIndex()
    reloaded.load(tmp_path / "tfidf")

    assert reloaded.search("citations", k=1)[0][0] == "d1"


def test_manager_filters_without_metadata_lookup_pass_through() -> None:
    vectors = _normalized(np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    manager = IndexManager(dim=2, initial_capacity=2, ef_search=20)
    manager.add_papers(["p1", "p2"], vectors)

    assert manager.search_papers(vectors[0], k=1, filters={"year_min": 2024}) == [("p1", 1.0)]


def test_manager_id_mapping_post_filter_and_persistence(tmp_path: Path) -> None:
    vectors = _normalized(
        np.asarray(
            [
                [1.0, 0.0, 0.0],
                [0.98, 0.02, 0.0],
                [0.96, 0.04, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    metadata = {
        "p-old": {"year": 2019, "venue": "A", "source": "arxiv"},
        "p-new": {"year": 2025, "venue": "A", "source": "arxiv"},
        "p-newer": {"year": 2026, "venue": "B", "source": "crossref"},
        "p-far": {"year": 2024, "venue": "A", "source": "arxiv"},
    }

    manager = IndexManager(
        dim=3,
        metadata_lookup=lambda entity_id: metadata.get(entity_id),
        initial_capacity=2,
        ef_search=20,
    )
    manager.add_papers(["p-old", "p-new", "p-newer", "p-far"], vectors)
    manager.add_chunks(["c1"], vectors[:1])
    manager.add_contexts(["x1"], vectors[1:2])
    manager.add_general_papers(["g1"], vectors[2:3])

    unfiltered = manager.search_papers(vectors[0], k=2)
    filtered = manager.search_papers(vectors[0], k=2, filters={"year_min": 2025})

    assert unfiltered[0][0] == "p-old"
    assert [entity_id for entity_id, _ in filtered] == ["p-new", "p-newer"]
    assert manager.search_chunks(vectors[0], k=1)[0][0] == "c1"
    assert manager.search_contexts(vectors[1], k=1)[0][0] == "x1"
    assert manager.search_general_papers(vectors[2], k=1)[0][0] == "g1"

    manager.save_all(tmp_path / "indexes")
    reloaded = IndexManager(
        dim=3,
        metadata_lookup=lambda entity_id: metadata.get(entity_id),
        initial_capacity=2,
        ef_search=20,
    )
    reloaded.load_all(tmp_path / "indexes")

    assert reloaded.search_papers(vectors[0], k=1)[0][0] == "p-old"
    assert reloaded.search_chunks(vectors[0], k=1)[0][0] == "c1"


def test_manager_get_vectors_maps_entity_ids() -> None:
    vectors = _normalized(np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    manager = IndexManager(dim=2, initial_capacity=2, ef_search=20)
    manager.add_papers(["p1", "p2"], vectors)

    stored = manager.get_vectors("papers", ["p2", "missing", "p1"])

    assert set(stored) == {"p1", "p2"}
    np.testing.assert_allclose(stored["p1"], vectors[0])
    np.testing.assert_allclose(stored["p2"], vectors[1])
    np.testing.assert_allclose(manager.get_vector("papers", "p1"), vectors[0])
    assert manager.get_vector("papers", "missing") is None


def test_manager_chunks_only_persistence_skips_empty_namespaces(tmp_path: Path) -> None:
    vectors = _normalized(np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    manager = IndexManager(initial_capacity=2, ef_search=20)
    manager.add_chunks(["c1", "c2"], vectors)
    manager.save_all(tmp_path / "indexes")

    reloaded = IndexManager(initial_capacity=2, ef_search=20)
    reloaded.load_all(tmp_path / "indexes")

    assert reloaded.search_chunks(vectors[0], k=1)[0][0] == "c1"
    assert reloaded.search_papers(vectors[0], k=1) == []
    assert reloaded.search_contexts(vectors[0], k=1) == []


def test_manager_add_existing_entity_replaces_vector() -> None:
    vectors = _normalized(np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    manager = IndexManager(dim=2, initial_capacity=2, ef_search=20)
    manager.add_papers(["p1"], vectors[:1])

    manager.add_papers(["p1"], vectors[1:])

    assert manager.search_papers(vectors[1], k=1)[0][0] == "p1"


def test_manager_rebuild_namespace() -> None:
    manager = IndexManager(dim=2, initial_capacity=1)
    vectors = _normalized(np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))

    manager.add_papers(["p1"], vectors[:1])
    manager.rebuild("papers", ["p2"], vectors[1:])

    assert manager.search_papers(vectors[0], k=1)[0][0] == "p2"


def test_manager_save_all_removes_empty_namespace_persistence(tmp_path: Path) -> None:
    vectors = _normalized(np.asarray([[1.0, 0.0]], dtype=np.float32))
    index_dir = tmp_path / "indexes"
    manager = IndexManager(dim=2, initial_capacity=1, ef_search=20)
    manager.add_papers(["p1"], vectors)
    manager.save_all(index_dir)

    assert (index_dir / "papers" / "vector" / "index.json").exists()
    assert (index_dir / "papers" / "id_map.json").exists()

    manager.rebuild("papers")
    manager.save_all(index_dir)

    assert not (index_dir / "papers").exists()
    reloaded = IndexManager(dim=2, initial_capacity=1, ef_search=20)
    reloaded.load_all(index_dir)
    assert reloaded.search_papers(vectors[0], k=1) == []


def test_manager_reloads_and_rebuilds_mixed_dimension_namespaces(tmp_path: Path) -> None:
    paper_vectors = _normalized(np.ones((1, 768), dtype=np.float32))
    general_vectors = _normalized(np.ones((1, 384), dtype=np.float32))
    updated_general_vectors = _normalized(np.full((1, 384), 2.0, dtype=np.float32))

    manager = IndexManager(initial_capacity=1, ef_search=20)
    manager.add_papers(["p1"], paper_vectors)
    manager.add_general_papers(["g1"], general_vectors)
    manager.save_all(tmp_path / "indexes")

    reloaded = IndexManager(initial_capacity=1, ef_search=20)
    reloaded.load_all(tmp_path / "indexes")

    reloaded.rebuild("general_papers", ["g2"], updated_general_vectors)

    assert reloaded.search_papers(paper_vectors[0], k=1)[0][0] == "p1"
    assert reloaded.search_general_papers(updated_general_vectors[0], k=1)[0][0] == "g2"
    assert reloaded.namespaces["papers"].index.dim == 768
    assert reloaded.namespaces["general_papers"].index.dim == 384


def _normalized(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)
