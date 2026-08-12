from __future__ import annotations

import csv
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import scripts.run_beir_eval as run_beir_eval_module
from scripts.run_beir_eval import build_isolated_settings

from sciquery.evaluation.base import EvalResult
from sciquery.retrieval import RetrievalMode


def test_beir_eval_uses_isolated_workdir(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "scifact"
    dataset_dir.mkdir()

    settings = build_isolated_settings("scifact", dataset_dir=dataset_dir)

    workdir = dataset_dir / "workdir"
    assert Path(settings.data_dir) == workdir / "data"
    assert Path(settings.index_dir) == workdir / "index"
    assert settings.db_url == f"sqlite:///{workdir / 'db' / 'sciquery.db'}"
    assert (workdir / "data").is_dir()
    assert (workdir / "index").is_dir()
    assert (workdir / "db").is_dir()


@pytest.mark.parametrize(
    ("subdir", "label"),
    [("index", "index"), ("db", "database")],
)
def test_beir_eval_rejects_non_empty_workdir_without_reuse(
    tmp_path: Path, subdir: str, label: str
) -> None:
    dataset_dir = tmp_path / "scifact"
    target_dir = dataset_dir / "workdir" / subdir
    target_dir.mkdir(parents=True)
    (target_dir / "existing.bin").write_bytes(b"content")

    with pytest.raises(RuntimeError, match=f"non-empty {label} directory"):
        build_isolated_settings("scifact", dataset_dir=dataset_dir)


def test_beir_eval_allows_non_empty_workdir_with_reuse(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "scifact"
    index_dir = dataset_dir / "workdir" / "index"
    index_dir.mkdir(parents=True)
    (index_dir / "existing.bin").write_bytes(b"index")

    settings = build_isolated_settings("scifact", dataset_dir=dataset_dir, reuse=True)

    assert Path(settings.index_dir) == index_dir


def test_beir_dataset_hash_covers_corpus_queries_and_qrels(tmp_path: Path) -> None:
    (tmp_path / "qrels").mkdir()
    files = {
        "corpus.jsonl": '{"_id":"d1","text":"first"}\n',
        "queries.jsonl": '{"_id":"q1","text":"query"}\n',
        "qrels/test.tsv": "query-id\tcorpus-id\tscore\nq1\td1\t1\n",
    }
    for relative_path, content in files.items():
        (tmp_path / relative_path).write_text(content, encoding="utf-8")

    original = run_beir_eval_module._hash_beir_dataset(tmp_path)
    (tmp_path / "queries.jsonl").write_text('{"_id":"q1","text":"changed"}\n', encoding="utf-8")

    assert run_beir_eval_module._hash_beir_dataset(tmp_path) != original


def test_reuse_discards_cache_when_dataset_content_changes(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "scifact"
    dataset_dir.mkdir()
    settings = build_isolated_settings("scifact", dataset_dir=dataset_dir)
    index_file = Path(settings.index_dir) / "old-index"
    db_file = Path(settings.db_url.removeprefix("sqlite:///"))
    index_file.write_text("stale", encoding="utf-8")
    db_file.write_text("stale", encoding="utf-8")
    hash_path = Path(settings.data_dir) / run_beir_eval_module._CACHE_FINGERPRINT_FILE
    hash_path.write_text("old-hash\n", encoding="utf-8")

    run_beir_eval_module._prepare_dataset_cache(settings, "new-hash", reuse=True)

    assert not index_file.exists()
    assert not db_file.exists()
    assert Path(settings.index_dir).is_dir()
    assert db_file.parent.is_dir()


def test_index_cache_fingerprint_changes_with_index_settings(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "scifact"
    dataset_dir.mkdir()
    settings = build_isolated_settings("scifact", dataset_dir=dataset_dir)
    changed = settings.model_copy(update={"hnsw_m": settings.hnsw_m + 1})

    assert run_beir_eval_module._index_cache_fingerprint(
        settings, "dataset-hash"
    ) != run_beir_eval_module._index_cache_fingerprint(changed, "dataset-hash")


def test_evaluation_config_includes_retrieval_models(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "scifact"
    dataset_dir.mkdir()
    settings = build_isolated_settings("scifact", dataset_dir=dataset_dir).model_copy(
        update={"model_device": "cpu"}
    )

    retriever = SimpleNamespace(
        fusion_weights={"semantic": 0.5, "bm25": 0.2, "graph": 0.3},
        overfetch_factor=4,
        max_per_paper=2,
        current_year=2026,
        parallel_channels=True,
    )
    config = run_beir_eval_module._evaluation_config(
        settings, retriever, "scifact", RetrievalMode.hybrid, 10, 42
    )

    assert config["paper_embedding_model"] == settings.paper_embedding_model
    assert config["cross_encoder_model"] == settings.cross_encoder_model
    assert config["model_device"] == settings.model_device
    assert config["resolved_model_device"] == "cpu"
    assert config["resolved_cross_encoder_device"] == "cpu"
    assert config["hnsw_ef_search"] == settings.hnsw_ef_search
    assert config["fusion_weights"] == retriever.fusion_weights


def test_run_beir_eval_rejects_non_positive_k(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        run_beir_eval_module.run_beir_evals(
            "scifact", [RetrievalMode.hybrid], 0, tmp_path / "reports"
        )


def test_run_beir_eval_threads_seed_into_beir_benchmark_ci_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression test: run_beir_eval recorded --seed in config_hash/random_seed
    # but never passed it to BeirBenchmark, so the CI it claimed to control
    # always used the benchmark's own fixed default seed.
    captured: dict[str, object] = {}

    class RecordingBenchmark:
        def __init__(self, dataset_dir: Path, id_mapper: object = None, ci_seed: int = 13) -> None:
            del dataset_dir, id_mapper
            self.queries: dict[str, str] = {}
            self.progress_callback = None
            captured["ci_seed"] = ci_seed

        def run(self, retriever: object, mode: object, k: int = 10) -> EvalResult:
            del retriever, k
            return EvalResult(
                benchmark_name="beir", retrieval_mode=str(mode), metrics={}, per_query={}
            )

    class _FakeSession:
        def commit(self) -> None:
            pass

    class _FakeSessionCtx:
        def __enter__(self) -> _FakeSession:
            return _FakeSession()

        def __exit__(self, *exc_info: object) -> bool:
            return False

    fake_embedder = SimpleNamespace(model_name="fake", embed_query=lambda query: [query])
    fake_state = SimpleNamespace(
        session_factory=lambda: _FakeSessionCtx(),
        retriever=SimpleNamespace(embedder=fake_embedder, graph=None),
        embedder=fake_embedder,
    )

    dataset_dir = tmp_path / "scifact"
    dataset_dir.mkdir()

    monkeypatch.setattr(run_beir_eval_module, "resolve_beir_dataset", lambda name: dataset_dir)
    monkeypatch.setattr(
        run_beir_eval_module,
        "build_isolated_settings",
        lambda name, *, dataset_dir, workdir, reuse: object(),
    )
    monkeypatch.setattr(run_beir_eval_module, "init_db", lambda settings: object())
    monkeypatch.setattr(run_beir_eval_module, "AppState", lambda *, settings, engine: fake_state)
    monkeypatch.setattr(
        run_beir_eval_module,
        "ingest_beir_corpus",
        lambda state, dataset_dir, modes: {"p1": "b1"},
    )
    monkeypatch.setattr(run_beir_eval_module, "_stored_beir_mapping", lambda state: {})
    monkeypatch.setattr(
        run_beir_eval_module, "beir_id_mapper", lambda session_factory: lambda paper_id: paper_id
    )
    monkeypatch.setattr(run_beir_eval_module, "BeirBenchmark", RecordingBenchmark)
    monkeypatch.setattr(run_beir_eval_module, "_hash_beir_dataset", lambda dataset_dir: "hash")
    monkeypatch.setattr(run_beir_eval_module, "_index_cache_fingerprint", lambda *a: "cache")
    monkeypatch.setattr(run_beir_eval_module, "_prepare_dataset_cache", lambda *a, **k: None)
    monkeypatch.setattr(run_beir_eval_module, "_write_cache_fingerprint", lambda *a, **k: None)
    monkeypatch.setattr(run_beir_eval_module, "_evaluation_config", lambda *a, **k: {})
    monkeypatch.setattr(
        run_beir_eval_module,
        "save_run",
        lambda *args, **kwargs: SimpleNamespace(run_id="run-1"),
    )

    run_beir_eval_module.run_beir_eval(
        "scifact", RetrievalMode.hybrid, 10, tmp_path / "reports", seed=99
    )

    assert captured["ci_seed"] == 99


def test_reuse_rejects_duplicate_beir_documents() -> None:
    class _FakeResult:
        def all(self) -> list[tuple[str, dict[str, str]]]:
            return [("p1", {"beir_id": "b1"}), ("p2", {"beir_id": "b1"})]

    class _FakeSession:
        def execute(self, statement: object) -> _FakeResult:
            del statement
            return _FakeResult()

        def scalar(self, statement: object) -> int:
            del statement
            return 2

    class _FakeSessionCtx:
        def __enter__(self) -> _FakeSession:
            return _FakeSession()

        def __exit__(self, *exc_info: object) -> bool:
            return False

    state = SimpleNamespace(session_factory=lambda: _FakeSessionCtx())

    with pytest.raises(RuntimeError, match="duplicate documents"):
        run_beir_eval_module._stored_beir_mapping(cast(Any, state))


def test_index_requirements_include_dense_citation_seeding() -> None:
    assert RetrievalMode.citation_only in run_beir_eval_module._DENSE_MODES


def test_index_readiness_checks_document_ids() -> None:
    namespace = SimpleNamespace(
        index=SimpleNamespace(count=1),
        entity_to_int={"wrong-paper": 0},
    )
    state = SimpleNamespace(index_manager=SimpleNamespace(namespaces={"papers": namespace}))

    assert not run_beir_eval_module._indexes_ready(
        cast(Any, state), [RetrievalMode.semantic_only], {"expected-paper"}
    )


def test_run_beir_evals_reuses_prepared_indexes_for_multiple_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs: list[RetrievalMode] = []

    class RecordingBenchmark:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.queries: dict[str, str] = {}
            self.progress_callback = None

        def run(self, retriever: object, mode: RetrievalMode, k: int = 10) -> EvalResult:
            del retriever, k
            runs.append(mode)
            return EvalResult(
                benchmark_name="beir", retrieval_mode=str(mode), metrics={}, per_query={}
            )

    class _FakeSession:
        def commit(self) -> None:
            pass

    class _FakeSessionCtx:
        def __enter__(self) -> _FakeSession:
            return _FakeSession()

        def __exit__(self, *exc_info: object) -> bool:
            return False

    fake_embedder = SimpleNamespace(model_name="fake", embed_query=lambda query: [query])
    fake_state = SimpleNamespace(
        session_factory=lambda: _FakeSessionCtx(),
        retriever=SimpleNamespace(embedder=fake_embedder, graph=None),
        embedder=fake_embedder,
    )
    dataset_dir = tmp_path / "trec-covid"
    dataset_dir.mkdir()
    modes = [RetrievalMode.semantic_only, RetrievalMode.baseline_bm25]

    monkeypatch.setattr(run_beir_eval_module, "resolve_beir_dataset", lambda name: dataset_dir)
    monkeypatch.setattr(run_beir_eval_module, "build_isolated_settings", lambda *a, **k: object())
    monkeypatch.setattr(run_beir_eval_module, "init_db", lambda settings: object())
    monkeypatch.setattr(run_beir_eval_module, "AppState", lambda **kwargs: fake_state)
    monkeypatch.setattr(run_beir_eval_module, "_stored_beir_mapping", lambda state: {"p1": "b1"})
    monkeypatch.setattr(
        run_beir_eval_module,
        "load_corpus",
        lambda dataset_dir: [SimpleNamespace(external_ids={"beir_id": "b1"})],
    )
    monkeypatch.setattr(
        run_beir_eval_module, "_indexes_ready", lambda state, modes, expected_ids: True
    )
    monkeypatch.setattr(
        run_beir_eval_module,
        "ingest_beir_corpus",
        lambda *args: pytest.fail("reuse should not rebuild the corpus"),
    )
    monkeypatch.setattr(
        run_beir_eval_module, "beir_id_mapper", lambda session_factory: lambda paper_id: paper_id
    )
    monkeypatch.setattr(run_beir_eval_module, "BeirBenchmark", RecordingBenchmark)
    monkeypatch.setattr(run_beir_eval_module, "_hash_beir_dataset", lambda dataset_dir: "hash")
    monkeypatch.setattr(run_beir_eval_module, "_index_cache_fingerprint", lambda *a: "cache")
    monkeypatch.setattr(run_beir_eval_module, "_prepare_dataset_cache", lambda *a, **k: None)
    monkeypatch.setattr(run_beir_eval_module, "_write_cache_fingerprint", lambda *a, **k: None)
    monkeypatch.setattr(run_beir_eval_module, "_evaluation_config", lambda *a, **k: {})
    run_ids = iter(["run-1", "run-2"])
    monkeypatch.setattr(
        run_beir_eval_module,
        "save_run",
        lambda *args, **kwargs: SimpleNamespace(run_id=next(run_ids)),
    )

    paths = run_beir_eval_module.run_beir_evals(
        "trec-covid", modes, 10, tmp_path / "reports", reuse=True
    )

    assert runs == modes
    assert [path.name for path in paths] == [
        "beir_trec-covid_semantic_only_run-1.md",
        "beir_trec-covid_baseline_bm25_run-2.md",
        "beir_trec-covid_comparison.md",
    ]
    assert (tmp_path / "reports" / "beir_trec-covid_semantic_only_run-1.html").is_file()
    assert (tmp_path / "reports" / "beir_trec-covid_comparison.html").is_file()
    assert (tmp_path / "reports" / "raw" / "beir_trec-covid_semantic_only_run-1.json").is_file()


def test_write_beir_csv_exports_paired_holm_results(tmp_path: Path) -> None:
    def result(mode: RetrievalMode, offset: float) -> EvalResult:
        rows = {
            "q1": {
                "ndcg_at_k": 0.2 + offset,
                "mrr": 0.3 + offset,
                "recall_at_k": 0.4 + offset,
                "ranked_doc_ids": ["d1"],
            },
            "q2": {
                "ndcg_at_k": 0.4 + offset,
                "mrr": 0.5 + offset,
                "recall_at_k": 0.6 + offset,
                "ranked_doc_ids": ["d2"],
            },
        }
        return EvalResult(
            benchmark_name="fixture",
            retrieval_mode=str(mode),
            metrics={
                metric: sum(float(row[metric]) for row in rows.values()) / len(rows)
                for metric in ("ndcg_at_k", "mrr", "recall_at_k")
            },
            per_query=rows,
        )

    by_dataset = {
        dataset: {
            str(RetrievalMode.baseline_bm25): result(RetrievalMode.baseline_bm25, 0.0),
            str(RetrievalMode.ablation_no_reranker): result(
                RetrievalMode.ablation_no_reranker, 0.05
            ),
            str(RetrievalMode.hybrid): result(RetrievalMode.hybrid, 0.1),
        }
        for dataset in ("scidocs", "scifact", "trec-covid")
    }

    query_path, summary_path = run_beir_eval_module.write_beir_csv(
        by_dataset,
        tmp_path,
        k=10,
        seed=17,
        bootstrap_samples=100,
        permutations=100,
    )

    with query_path.open(newline="", encoding="utf-8") as handle:
        query_rows = list(csv.DictReader(handle))
    with summary_path.open(newline="", encoding="utf-8") as handle:
        summary_rows = list(csv.DictReader(handle))
    paired = [row for row in summary_rows if row["row_type"] == "hybrid_minus_bm25"]

    assert len(query_rows) == 18
    assert len(paired) == 9
    assert {row["holm_family_size"] for row in paired} == {"3"}
    assert {row["seed"] for row in paired} == {"17"}
    assert all(float(row["paired_difference"]) == pytest.approx(0.1) for row in paired)


def test_main_converts_runtime_error_into_argparse_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A non-empty workdir with --fresh raises RuntimeError deep inside
    # run_beir_eval; main() must surface that as a clean argparse error exit
    # rather than an uncaught traceback.
    def _raise(*args: object, **kwargs: object) -> Path:
        del args, kwargs
        msg = "Refusing to run BEIR evaluation with non-empty index directory"
        raise RuntimeError(msg)

    monkeypatch.setattr(run_beir_eval_module, "run_beir_evals", _raise)
    monkeypatch.setattr(sys, "argv", ["run_beir_eval.py", "scifact", "--fresh"])

    with pytest.raises(SystemExit) as exc_info:
        run_beir_eval_module.main()
    assert exc_info.value.code == 2


def test_main_parses_args_and_prints_report_path(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_beir_evals(name, modes, k, reports_dir, *, reuse, workdir, seed):
        captured.update(
            name=name,
            modes=modes,
            k=k,
            reports_dir=reports_dir,
            reuse=reuse,
            workdir=workdir,
            seed=seed,
        )
        return [reports_dir / "out.md"]

    monkeypatch.setattr(run_beir_eval_module, "run_beir_evals", _fake_run_beir_evals)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_beir_eval.py", "scidocs", "--k", "5"],
    )

    run_beir_eval_module.main()

    assert captured == {
        "name": "scidocs",
        "modes": [
            RetrievalMode.baseline_bm25,
            RetrievalMode.ablation_no_reranker,
            RetrievalMode.hybrid,
        ],
        "k": 5,
        "reports_dir": Path("evals"),
        "reuse": True,
        "workdir": None,
        "seed": 42,
    }
    assert "out.md" in capsys.readouterr().out


def test_main_runs_all_downloaded_datasets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    downloaded = tmp_path / "benchmarks"
    scidocs = downloaded / "scidocs"
    scifact = downloaded / "scifact"
    scidocs.mkdir(parents=True)
    scifact.mkdir()
    monkeypatch.setattr(
        run_beir_eval_module,
        "DATASET_REGISTRY",
        {
            "scidocs": scidocs,
            "scifact": scifact,
            "trec-covid": downloaded / "trec-covid",
        },
    )
    calls: list[tuple[str, Path | None]] = []

    def _fake_run_beir_evals(name, modes, k, reports_dir, *, reuse, workdir, seed):
        del modes, k, reuse, seed
        calls.append((name, workdir))
        return [reports_dir / f"beir_{name}_hybrid.md"]

    monkeypatch.setattr(run_beir_eval_module, "run_beir_evals", _fake_run_beir_evals)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_beir_eval.py", "--workdir", str(tmp_path / "work")],
    )

    run_beir_eval_module.main()

    assert calls == [
        ("scidocs", tmp_path / "work" / "scidocs"),
        ("scifact", tmp_path / "work" / "scifact"),
    ]


def test_main_rejects_mode_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_beir_eval.py", "scifact", "--mode", "baseline_bm25"],
    )

    with pytest.raises(SystemExit) as exc_info:
        run_beir_eval_module.main()

    assert exc_info.value.code == 2


def test_main_rejects_unknown_dataset_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["run_beir_eval.py", "not-a-real-dataset"])
    with pytest.raises(SystemExit) as exc_info:
        run_beir_eval_module.main()
    assert exc_info.value.code == 2
