from __future__ import annotations

import json
import pickle
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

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


def test_hnsw_filtered_search_keeps_recall_when_few_match() -> None:
    # The recall bug: matching vectors sit outside the unfiltered top-k. A
    # post-filter over an unfiltered top-k would miss them; ANN-level filtering
    # (allow=) must still return them at full k.
    rng = np.random.default_rng(7)
    dim = 16
    n_common = 300  # unrelated vectors that dominate an unfiltered top-k
    n_match = 20  # the few vectors that pass the filter
    # Common vectors cluster tightly around the query (sim ~1.0); matching
    # vectors are near-orthogonal (small fixed query component), so every match
    # sits strictly outside the unfiltered top-k.
    common_raw = np.zeros((n_common, dim), dtype=np.float32)
    common_raw[:, 0] = 1.0
    common_raw[:, 1:] = 0.02 * rng.standard_normal((n_common, dim - 1)).astype(np.float32)
    common = _normalized(common_raw)
    query = _normalized(np.array([[1.0, *([0.0] * (dim - 1))]], dtype=np.float32))[0]
    match_raw = np.zeros((n_match, dim), dtype=np.float32)
    match_raw[:, 0] = 0.2
    match_raw[:, 1:] = rng.standard_normal((n_match, dim - 1)).astype(np.float32)
    match = _normalized(match_raw)
    vectors = np.vstack([common, match])
    labels = list(range(n_common + n_match))
    allowed = set(range(n_common, n_common + n_match))

    index = HnswVectorIndex(dim=dim, initial_capacity=8, ef_search=32)
    index.add(labels, vectors)

    k = 10
    unfiltered = {label for label, _ in index.search(query, k)}
    assert not (unfiltered & allowed)  # unfiltered top-k has no matching item

    filtered = index.search(query, k, allow=lambda label: label in allowed)
    assert len(filtered) == k  # full k despite selectivity
    assert all(label in allowed for label, _ in filtered)

    sims = vectors @ query
    exact = [int(i) for i in np.argsort(-sims) if int(i) in allowed][:k]
    assert {label for label, _ in filtered} == set(exact)  # 1.0 filtered recall


def test_hnsw_filtered_search_short_fills_when_matches_below_k() -> None:
    rng = np.random.default_rng(11)
    dim = 8
    vectors = _normalized(rng.standard_normal((100, dim)).astype(np.float32))
    index = HnswVectorIndex(dim=dim, initial_capacity=8, ef_search=32)
    index.add(list(range(100)), vectors)

    allowed = {3, 17, 42}  # only three items pass the filter
    results = index.search(vectors[0], k=10, allow=lambda label: label in allowed)

    assert len(results) == 3  # returns what exists instead of raising
    assert {label for label, _ in results} == allowed

    assert index._index is not None
    assert index._index.ef == index.ef_search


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


def test_bm25_save_load_round_trip_equal_results(tmp_path: Path) -> None:
    index = Bm25Index()
    index.build(
        ["d1", "d2", "d3", "d4"],
        [
            "neural retrieval with citations and graphs",
            "graph databases and edges for citations",
            "statistical parsing for scientific papers",
            "citation graphs support retrieval evaluation",
        ],
    )
    before = index.search("citation graph retrieval", k=10)

    index.save(tmp_path / "bm25")
    reloaded = Bm25Index()
    reloaded.load(tmp_path / "bm25")
    after = reloaded.search("citation graph retrieval", k=10)

    assert before == after
    assert before  # sanity: the query actually matched something


def test_bm25_empty_corpus_does_not_crash(tmp_path: Path) -> None:
    index = Bm25Index()
    index.build([], [])

    assert index.search("anything", k=5) == []

    index.save(tmp_path / "bm25")
    reloaded = Bm25Index()
    reloaded.load(tmp_path / "bm25")

    assert reloaded.search("anything", k=5) == []


def test_bm25_single_doc_and_unknown_token_query() -> None:
    index = Bm25Index()
    index.build(["d1"], ["a lone document about neural graphs"])

    assert index.search("neural", k=5)[0][0] == "d1"
    assert index.search("neural", k=100)[0][0] == "d1"
    assert index.search("qqqzzzunknowntoken", k=5) == []


def _legacy_bm25_dir(tmp_path: Path) -> Path:
    target = tmp_path / "legacy"
    target.mkdir()
    with (target / "bm25.pkl").open("wb") as file:
        pickle.dump({"doc_ids": ["d1"], "tokenized_corpus": [["a", "b"]]}, file)
    return target


def _corrupt_bm25_dir(tmp_path: Path) -> Path:
    target = tmp_path / "corrupt"
    target.mkdir()
    (target / "bm25_doc_ids.json").write_text(json.dumps(["d1"]), encoding="utf-8")
    (target / "params.index.json").write_text("{not valid json", encoding="utf-8")
    return target


def _missing_bm25_dir(tmp_path: Path) -> Path:
    return tmp_path / "does-not-exist"


def _missing_matrix_bm25_dir(tmp_path: Path) -> Path:
    target = tmp_path / "missing-matrix"
    target.mkdir()
    (target / "bm25_doc_ids.json").write_text(
        json.dumps({"doc_ids": ["d1", "d2"], "count": 2}), encoding="utf-8"
    )
    return target


def _stale_matrix_bm25_dir(tmp_path: Path) -> Path:
    target = tmp_path / "stale-matrix"
    index = Bm25Index()
    index.build(["d1", "d2", "d3"], ["alpha beta", "gamma delta", "epsilon zeta"])
    index.save(target)
    (target / "bm25_doc_ids.json").write_text(
        json.dumps({"doc_ids": ["e1", "e2"], "count": 2}), encoding="utf-8"
    )
    return target


def _count_mismatch_bm25_dir(tmp_path: Path) -> Path:
    target = tmp_path / "count-mismatch"
    index = Bm25Index()
    index.build(["d1", "d2"], ["alpha beta gamma", "delta epsilon zeta"])
    index.save(target)
    sidecar_path = target / "bm25_doc_ids.json"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar["count"] = 99
    sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
    return target


def _malformed_sidecar_bm25_dir(tmp_path: Path) -> Path:
    target = tmp_path / "malformed-sidecar"
    index = Bm25Index()
    index.build(["d1"], ["neural retrieval"])
    index.save(target)
    (target / "bm25_doc_ids.json").write_text(json.dumps({"unexpected": True}), encoding="utf-8")
    return target


@pytest.mark.parametrize(
    ("corrupt_fn", "match"),
    [
        pytest.param(_legacy_bm25_dir, None, id="legacy"),
        pytest.param(_corrupt_bm25_dir, None, id="corrupt"),
        pytest.param(_missing_bm25_dir, None, id="missing-directory"),
        pytest.param(_missing_matrix_bm25_dir, None, id="missing-matrix"),
        pytest.param(_stale_matrix_bm25_dir, None, id="stale-matrix"),
        pytest.param(_count_mismatch_bm25_dir, None, id="count-mismatch"),
        pytest.param(_malformed_sidecar_bm25_dir, "Malformed", id="malformed-sidecar"),
    ],
)
def test_bm25_load_falls_back_on_invalid_persistence(
    tmp_path: Path,
    corrupt_fn: Callable[[Path], Path],
    match: str | None,
) -> None:
    with pytest.raises(FileNotFoundError, match=match):
        Bm25Index().load(corrupt_fn(tmp_path))


def test_bm25_save_overwrites_existing_index_directory(tmp_path: Path) -> None:
    save_dir = tmp_path / "bm25"
    first = Bm25Index()
    first.build(["a1", "a2"], ["neural networks", "graph theory"])
    first.save(save_dir)

    second = Bm25Index()
    second.build(
        ["b1", "b2", "b3"],
        ["citation graphs", "retrieval systems", "parsing papers"],
    )
    second.save(save_dir)

    reloaded = Bm25Index()
    reloaded.load(save_dir)

    assert reloaded.doc_ids == ["b1", "b2", "b3"]
    assert reloaded.search("citation", k=5)[0][0] == "b1"
    # The atomic swap must not leave temp/backup staging directories behind.
    leftovers = [p.name for p in save_dir.parent.iterdir() if p.name != "bm25"]
    assert leftovers == []


def test_bm25_build_rejects_mismatched_doc_ids_and_texts() -> None:
    index = Bm25Index()
    with pytest.raises(ValueError, match="same length"):
        index.build(["d1", "d2"], ["only one text"])


def test_bm25_search_query_with_no_tokenizable_content_returns_empty() -> None:
    index = Bm25Index()
    index.build(["d1"], ["neural retrieval"])

    assert index.search("???", k=5) == []
    assert index.search("", k=5) == []


def test_bm25_save_cleans_up_temp_dir_and_reraises_on_failure(tmp_path: Path) -> None:
    save_dir = tmp_path / "bm25"
    index = Bm25Index()
    index.build(["d1"], ["neural retrieval"])
    index._index.save = _raise_runtime_error  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="boom"):
        index.save(save_dir)

    leftovers = list(tmp_path.iterdir())
    assert leftovers == []  # no .tmp-* staging directory left behind


def _raise_runtime_error(*_args: object, **_kwargs: object) -> None:
    msg = "boom"
    raise RuntimeError(msg)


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


def test_tfidf_build_rejects_mismatched_doc_ids_and_texts() -> None:
    index = TfidfKeywordIndex()
    with pytest.raises(ValueError, match="same length"):
        index.build(["d1", "d2"], ["only one text"])


def test_tfidf_search_non_positive_k_or_empty_corpus_returns_empty() -> None:
    index = TfidfKeywordIndex()
    index.build(["d1"], ["neural retrieval"])
    assert index.search("neural", k=0) == []

    empty = TfidfKeywordIndex()
    empty.build([], [])
    assert empty.search("neural", k=5) == []


def test_tfidf_search_skips_zero_norm_documents_and_zero_token_queries() -> None:
    index = TfidfKeywordIndex()
    index.build(["d1", "d2"], ["", "neural retrieval graphs"])

    # d1 has no tokens (zero norm) and must be skipped, not crash the scoring loop.
    assert [doc_id for doc_id, _ in index.search("neural", k=5)] == ["d2"]
    # A query with no recognizable tokens hits the empty-vector branch.
    assert index.search("???", k=5) == []


def test_tfidf_search_swaps_shorter_vector_when_query_has_more_terms_than_doc() -> None:
    # "two three four five" must appear somewhere in the corpus so they carry
    # a nonzero idf; only then does the query vector (5 terms) outgrow the
    # "short" doc vector (1 term) and exercise the length-based dot-product swap.
    index = TfidfKeywordIndex()
    index.build(["short", "other"], ["one", "two three four five"])

    results = index.search("one two three four five", k=2)

    assert results[0][0] == "other"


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


def test_manager_filtered_search_full_recall_at_ann_layer() -> None:
    # Many papers, few matching the filter, matches outside the unfiltered
    # top-k: manager.search_papers must still return them (ANN-level filter).
    rng = np.random.default_rng(23)
    dim = 12
    n_recent, n_old = 15, 200
    old_raw = np.zeros((n_old, dim), dtype=np.float32)
    old_raw[:, 0] = 1.0
    old_raw[:, 1:] = 0.02 * rng.standard_normal((n_old, dim - 1)).astype(np.float32)
    old_vecs = _normalized(old_raw)
    query = _normalized(np.array([[1.0, *([0.0] * (dim - 1))]], dtype=np.float32))[0]
    recent_raw = np.zeros((n_recent, dim), dtype=np.float32)
    recent_raw[:, 0] = 0.2
    recent_raw[:, 1:] = rng.standard_normal((n_recent, dim - 1)).astype(np.float32)
    recent_vecs = _normalized(recent_raw)
    metadata = {
        **{f"old-{i}": {"year": 2000} for i in range(n_old)},
        **{f"recent-{j}": {"year": 2025} for j in range(n_recent)},
    }
    manager = IndexManager(
        dim=dim,
        metadata_lookup=lambda entity_id: metadata.get(entity_id),
        initial_capacity=8,
        ef_search=32,
    )
    manager.add_papers([f"old-{i}" for i in range(n_old)], old_vecs)
    manager.add_papers([f"recent-{j}" for j in range(n_recent)], recent_vecs)

    unfiltered = {pid for pid, _ in manager.search_papers(query, k=10)}
    assert all(pid.startswith("old-") for pid in unfiltered)

    filtered = manager.search_papers(query, k=10, filters={"year_min": 2024})
    assert len(filtered) == 10  # full k
    assert all(pid.startswith("recent-") for pid, _ in filtered)


def test_manager_categories_filter_matches_field_of_study_or_keywords() -> None:
    vectors = _normalized(np.asarray([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]], dtype=np.float32))
    metadata = {
        "p1": {"year": 2024, "field_of_study": "Computer Science"},
        "p2": {"year": 2024, "keywords": ["cs.LG", "stat.ML"]},
        "p3": {"year": 2024, "field_of_study": "Biology", "keywords": ["q-bio"]},
    }
    manager = IndexManager(
        dim=2,
        metadata_lookup=lambda entity_id: metadata.get(entity_id),
        initial_capacity=4,
        ef_search=20,
    )
    manager.add_papers(["p1", "p2", "p3"], vectors)

    hits = {
        pid for pid, _ in manager.search_papers(vectors[0], k=3, filters={"categories": ["cs.lg"]})
    }
    assert hits == {"p2"}  # matches a keyword, case-insensitive
    fos = {
        pid
        for pid, _ in manager.search_papers(
            vectors[0], k=3, filters={"categories": ["computer science"]}
        )
    }
    assert fos == {"p1"}  # matches field_of_study


def test_manager_get_vectors_maps_entity_ids() -> None:
    vectors = _normalized(np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    manager = IndexManager(dim=2, initial_capacity=2, ef_search=20)
    manager.add_papers(["p1", "p2"], vectors)

    stored = manager.get_vectors("papers", ["p2", "missing", "p1"])

    assert set(stored) == {"p1", "p2"}
    np.testing.assert_allclose(stored["p1"], vectors[0])
    np.testing.assert_allclose(stored["p2"], vectors[1])
    p1_vector = manager.get_vector("papers", "p1")
    assert p1_vector is not None
    np.testing.assert_allclose(p1_vector, vectors[0])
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
    assert manager.namespaces["papers"].index.count == 1
    assert len(manager.namespaces["papers"].entity_to_int) == 1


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


def test_manager_incremental_add_preserves_existing_entries_no_empty_window() -> None:
    # A concurrent search during an upload must never see the namespace emptied:
    # an incremental add appends, it never clears-then-refills a live index.
    vectors = _normalized(np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    manager = IndexManager(dim=2, initial_capacity=2, ef_search=20)
    manager.add_papers(["p1"], vectors[:1])

    assert manager.search_papers(vectors[0], k=1)[0][0] == "p1"

    manager.add_papers(["p2"], vectors[1:])

    assert manager.namespaces["papers"].index.count == 2
    assert manager.search_papers(vectors[0], k=1)[0][0] == "p1"
    assert manager.search_papers(vectors[1], k=1)[0][0] == "p2"


def test_manager_concurrent_adds_keep_id_map_consistent() -> None:
    import threading

    manager = IndexManager(dim=2, initial_capacity=2, ef_search=20)
    vector = _normalized(np.asarray([[1.0, 0.0]], dtype=np.float32))

    def worker(index: int) -> None:
        manager.add_papers([f"p{index}"], vector)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(50)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    state = manager.namespaces["papers"]
    assert state.index.count == 50
    assert len(state.entity_to_int) == 50
    assert len(state.int_to_entity) == 50
    assert sorted(state.entity_to_int.values()) == list(range(50))


def test_hnsw_add_empty_ids_is_noop() -> None:
    index = HnswVectorIndex(dim=2, initial_capacity=2, ef_search=20)
    index.add([], np.empty((0, 2), dtype=np.float32))

    assert index.count == 0


def test_hnsw_add_rejects_mismatched_ids_and_vectors() -> None:
    index = HnswVectorIndex(dim=2, initial_capacity=2, ef_search=20)
    with pytest.raises(ValueError, match="same length"):
        index.add([1, 2], np.zeros((1, 2), dtype=np.float32))


def test_hnsw_add_rejects_dimension_mismatch() -> None:
    index = HnswVectorIndex(dim=2, initial_capacity=2, ef_search=20)
    index.add([1], np.asarray([[1.0, 0.0]], dtype=np.float32))

    with pytest.raises(ValueError, match="expected vectors with dim 2"):
        index.add([2], np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32))


def test_hnsw_add_rejects_non_2d_vectors() -> None:
    index = HnswVectorIndex(dim=2, initial_capacity=2, ef_search=20)
    with pytest.raises(ValueError, match="2D array"):
        index.add([1], np.asarray([1.0, 0.0], dtype=np.float32))


def test_hnsw_search_rejects_query_dimension_mismatch() -> None:
    index = HnswVectorIndex(dim=2, initial_capacity=2, ef_search=20)
    index.add([1], np.asarray([[1.0, 0.0]], dtype=np.float32))

    with pytest.raises(ValueError, match="expected query dim 2"):
        index.search(np.asarray([1.0, 0.0, 0.0], dtype=np.float32), k=1)


def test_hnsw_filtered_search_returns_empty_when_nothing_matches() -> None:
    rng = np.random.default_rng(3)
    dim = 4
    vectors = _normalized(rng.standard_normal((20, dim)).astype(np.float32))
    index = HnswVectorIndex(dim=dim, initial_capacity=8, ef_search=20)
    index.add(list(range(20)), vectors)

    results = index.search(vectors[0], k=5, allow=lambda _label: False)

    assert results == []
    assert index._index is not None
    assert index._index.ef == index.ef_search


def test_hnsw_get_vectors_edge_cases() -> None:
    index = HnswVectorIndex(dim=2, initial_capacity=2, ef_search=20)
    assert index.get_vectors([1, 2]) == {}  # empty index

    index.add([1], np.asarray([[1.0, 0.0]], dtype=np.float32))
    assert index.get_vectors([]) == {}
    assert index.get_vectors([99]) == {}  # id not present


def test_hnsw_save_load_empty_index_round_trip(tmp_path: Path) -> None:
    index = HnswVectorIndex(dim=3, initial_capacity=2, ef_search=20)
    index.save(tmp_path / "empty.bin")

    reloaded = HnswVectorIndex()
    reloaded.load(tmp_path / "empty.bin")

    assert reloaded.count == 0
    assert reloaded.dim == 3
    reloaded.add([1], np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32))
    assert reloaded.search(np.asarray([1.0, 0.0, 0.0], dtype=np.float32), k=1)[0][0] == 1


def test_hnsw_save_load_never_used_index_stays_uninitialized(tmp_path: Path) -> None:
    # An index constructed with no dim and never added to (e.g. an empty
    # namespace) persists and reloads as a still-uninitialized index.
    index = HnswVectorIndex()
    index.save(tmp_path / "unused.bin")

    reloaded = HnswVectorIndex()
    reloaded.load(tmp_path / "unused.bin")

    assert reloaded.dim is None
    assert reloaded.count == 0
    assert reloaded.search(np.zeros(3, dtype=np.float32), k=1) == []


def test_hnsw_load_rejects_corrupt_metadata_missing_dim_with_nonzero_count(
    tmp_path: Path,
) -> None:
    index = HnswVectorIndex(dim=2, initial_capacity=2, ef_search=20)
    index.add([1], np.asarray([[1.0, 0.0]], dtype=np.float32))
    index.save(tmp_path / "hnsw.bin")

    metadata_path = tmp_path / "hnsw.bin.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["dim"] = None
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="missing vector dimension"):
        HnswVectorIndex().load(tmp_path / "hnsw.bin")


def test_manager_load_all_skips_incomplete_namespace_directory(tmp_path: Path) -> None:
    # A crash mid-write can leave a namespace directory on disk without its
    # id_map; load_all must skip it (empty namespace) rather than crash.
    vectors = _normalized(np.asarray([[1.0, 0.0]], dtype=np.float32))
    manager = IndexManager(dim=2, initial_capacity=2, ef_search=20)
    manager.add_papers(["p1"], vectors)
    manager.save_all(tmp_path / "indexes")
    (tmp_path / "indexes" / "papers" / "id_map.json").unlink()

    reloaded = IndexManager(dim=2, initial_capacity=2, ef_search=20)
    reloaded.load_all(tmp_path / "indexes")

    assert reloaded.search_papers(vectors[0], k=1) == []


def test_manager_rebuild_requires_ids_and_vectors_together() -> None:
    manager = IndexManager(dim=2, initial_capacity=1)
    with pytest.raises(ValueError, match="provided together"):
        manager.rebuild("papers", ids=["p1"])
    with pytest.raises(ValueError, match="provided together"):
        manager.rebuild("papers", vectors=np.zeros((1, 2), dtype=np.float32))


def test_manager_add_rejects_non_2d_and_mismatched_vectors() -> None:
    manager = IndexManager(dim=2, initial_capacity=2)
    with pytest.raises(ValueError, match="2D array"):
        manager.add_papers(["p1"], np.asarray([1.0, 0.0], dtype=np.float32))
    with pytest.raises(ValueError, match="same length"):
        manager.add_papers(["p1", "p2"], np.zeros((1, 2), dtype=np.float32))


def test_manager_search_non_positive_k_returns_empty() -> None:
    manager = IndexManager(dim=2, initial_capacity=2)
    manager.add_papers(["p1"], np.asarray([[1.0, 0.0]], dtype=np.float32))

    assert manager.search_papers(np.asarray([1.0, 0.0], dtype=np.float32), k=0) == []


def test_manager_filters_reject_on_year_max_venue_and_source() -> None:
    vectors = _normalized(np.asarray([[1.0, 0.0], [0.9, 0.1]], dtype=np.float32))
    metadata = {
        "p1": {"year": 2024, "venue": "SIGIR", "source": "arxiv"},
        "p2": {"year": 2024, "venue": "KDD", "source": "crossref"},
    }
    manager = IndexManager(dim=2, metadata_lookup=metadata.get, initial_capacity=2, ef_search=20)
    manager.add_papers(["p1", "p2"], vectors)

    assert manager.search_papers(vectors[0], k=2, filters={"year_max": 2023}) == []
    assert [pid for pid, _ in manager.search_papers(vectors[0], k=2, filters={"venue": "KDD"})] == [
        "p2"
    ]
    assert [
        pid for pid, _ in manager.search_papers(vectors[0], k=2, filters={"source": "crossref"})
    ] == ["p2"]


def test_manager_get_vectors_rejects_unknown_namespace() -> None:
    manager = IndexManager(dim=2, initial_capacity=2)
    with pytest.raises(ValueError, match="unknown namespace"):
        manager.get_vectors("not-a-namespace", ["p1"])


def _normalized(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def test_hnsw_remove_retires_ids_and_frees_the_k_slot() -> None:
    vectors = _normalized(np.asarray([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32))
    index = HnswVectorIndex(dim=2, initial_capacity=3, ef_search=20)
    index.add([1, 2, 3], vectors)

    index.remove([2, 99])  # 99 was never held: removal is idempotent

    assert index.count == 2
    # The retired node no longer eats one of the two slots asked for.
    assert [label for label, _score in index.search(vectors[0], k=2)] == [1, 3]


def test_hnsw_remove_survives_persistence_and_leaves_room_to_grow(tmp_path: Path) -> None:
    vectors = _normalized(np.asarray([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32))
    index = HnswVectorIndex(dim=2, initial_capacity=3, ef_search=20)
    index.add([1, 2, 3], vectors)
    index.remove([2])
    # A retired node still occupies its slot, so a later add must resize rather
    # than overflow the declared capacity.
    index.add([4], _normalized(np.asarray([[0.5, 0.5]], dtype=np.float32)))
    index.save(tmp_path / "vector")

    reloaded = HnswVectorIndex(ef_search=20)
    reloaded.load(tmp_path / "vector")

    assert reloaded.count == 3
    assert [label for label, _score in reloaded.search(vectors[0], k=3)] == [1, 4, 3]


def test_manager_remove_unmaps_notes_and_persists_only_that_namespace(tmp_path: Path) -> None:
    vectors = _normalized(np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    index_dir = tmp_path / "indexes"
    manager = IndexManager(initial_capacity=2, ef_search=20)
    manager.add_chunks(["c1"], vectors[:1])
    manager.add_notes(["n1", "n2"], vectors)
    manager.save_namespace(index_dir, "notes")

    # Only the notes namespace was asked for, so only it is on disk.
    assert (index_dir / "notes" / "id_map.json").exists()
    assert not (index_dir / "chunks").exists()

    manager.remove("notes", ["n1"])
    manager.save_namespace(index_dir, "notes")

    assert manager.search_notes(vectors[0], k=2) == [("n2", pytest.approx(0.0, abs=1e-6))]
    assert "n1" not in manager.namespaces["notes"].entity_to_int
    reloaded = IndexManager(initial_capacity=2, ef_search=20)
    reloaded.load_all(index_dir)
    assert [note_id for note_id, _score in reloaded.search_notes(vectors[1], k=2)] == ["n2"]
