from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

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


def test_beir_eval_rejects_non_empty_index_without_reuse(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "scifact"
    index_dir = dataset_dir / "workdir" / "index"
    index_dir.mkdir(parents=True)
    (index_dir / "existing.bin").write_bytes(b"index")

    with pytest.raises(RuntimeError, match="non-empty index directory"):
        build_isolated_settings("scifact", dataset_dir=dataset_dir)


def test_beir_eval_rejects_non_empty_database_without_reuse(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "scifact"
    db_dir = dataset_dir / "workdir" / "db"
    db_dir.mkdir(parents=True)
    (db_dir / "sciquery.db").write_bytes(b"sqlite")

    with pytest.raises(RuntimeError, match="non-empty database directory"):
        build_isolated_settings("scifact", dataset_dir=dataset_dir)


def test_beir_eval_allows_non_empty_workdir_with_reuse(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "scifact"
    index_dir = dataset_dir / "workdir" / "index"
    index_dir.mkdir(parents=True)
    (index_dir / "existing.bin").write_bytes(b"index")

    settings = build_isolated_settings("scifact", dataset_dir=dataset_dir, reuse=True)

    assert Path(settings.index_dir) == index_dir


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

    fake_state = SimpleNamespace(
        session_factory=lambda: _FakeSessionCtx(),
        retriever=object(),
        embedder=SimpleNamespace(model_name="fake"),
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
        run_beir_eval_module, "ingest_beir_corpus", lambda state, dataset_dir: {"p1": "b1"}
    )
    monkeypatch.setattr(
        run_beir_eval_module, "beir_id_mapper", lambda session_factory: (lambda paper_id: paper_id)
    )
    monkeypatch.setattr(run_beir_eval_module, "BeirBenchmark", RecordingBenchmark)
    monkeypatch.setattr(run_beir_eval_module, "save_run", lambda *args, **kwargs: None)

    run_beir_eval_module.run_beir_eval(
        "scifact", RetrievalMode.hybrid, 10, tmp_path / "reports", seed=99
    )

    assert captured["ci_seed"] == 99
