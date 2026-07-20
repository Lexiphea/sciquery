from __future__ import annotations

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
        run_beir_eval_module,
        "ingest_beir_corpus",
        lambda state, dataset_dir, modes: {"p1": "b1"},
    )
    monkeypatch.setattr(run_beir_eval_module, "_stored_beir_mapping", lambda state: {})
    monkeypatch.setattr(
        run_beir_eval_module, "beir_id_mapper", lambda session_factory: lambda paper_id: paper_id
    )
    monkeypatch.setattr(run_beir_eval_module, "BeirBenchmark", RecordingBenchmark)
    monkeypatch.setattr(run_beir_eval_module, "save_run", lambda *args, **kwargs: None)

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
            pass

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

    fake_state = SimpleNamespace(
        session_factory=lambda: _FakeSessionCtx(),
        retriever=object(),
        embedder=SimpleNamespace(model_name="fake"),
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
    monkeypatch.setattr(run_beir_eval_module, "save_run", lambda *args, **kwargs: None)

    paths = run_beir_eval_module.run_beir_evals(
        "trec-covid", modes, 10, tmp_path / "reports", reuse=True
    )

    assert runs == modes
    assert [path.name for path in paths] == [
        "beir_trec-covid_semantic_only.md",
        "beir_trec-covid_baseline_bm25.md",
    ]
    assert (tmp_path / "reports" / "beir_trec-covid_semantic_only.html").is_file()
    assert (tmp_path / "reports" / "raw" / "beir_trec-covid_semantic_only.json").is_file()


def test_main_converts_runtime_error_into_argparse_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A non-empty workdir without --reuse raises RuntimeError deep inside
    # run_beir_eval; main() must surface that as a clean argparse error exit
    # rather than an uncaught traceback.
    def _raise(*args: object, **kwargs: object) -> Path:
        del args, kwargs
        msg = "Refusing to run BEIR evaluation with non-empty index directory"
        raise RuntimeError(msg)

    monkeypatch.setattr(run_beir_eval_module, "run_beir_evals", _raise)
    monkeypatch.setattr(sys, "argv", ["run_beir_eval.py", "scifact"])

    with pytest.raises(SystemExit) as exc_info:
        run_beir_eval_module.main()
    assert exc_info.value.code == 2


def test_main_parses_args_and_prints_report_path(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_beir_evals(name, modes, k, reports_dir, *, reuse, workdir):
        captured.update(
            name=name, modes=modes, k=k, reports_dir=reports_dir, reuse=reuse, workdir=workdir
        )
        return [reports_dir / "out.md"]

    monkeypatch.setattr(run_beir_eval_module, "run_beir_evals", _fake_run_beir_evals)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_beir_eval.py", "trec-covid", "--mode", "baseline_bm25", "--k", "5", "--reuse"],
    )

    run_beir_eval_module.main()

    assert captured == {
        "name": "trec-covid",
        "modes": [RetrievalMode.baseline_bm25],
        "k": 5,
        "reports_dir": Path("evals"),
        "reuse": True,
        "workdir": None,
    }
    assert "out.md" in capsys.readouterr().out


def test_main_accepts_repeated_modes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, object] = {}

    def _fake_run_beir_evals(name, modes, k, reports_dir, *, reuse, workdir):
        del name, k, reuse, workdir
        captured["modes"] = modes
        return [reports_dir / f"{mode}.md" for mode in modes]

    monkeypatch.setattr(run_beir_eval_module, "run_beir_evals", _fake_run_beir_evals)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_beir_eval.py",
            "trec-covid",
            "--mode",
            "semantic_only",
            "--mode",
            "baseline_bm25",
        ],
    )

    run_beir_eval_module.main()

    assert captured["modes"] == [
        RetrievalMode.semantic_only,
        RetrievalMode.baseline_bm25,
    ]
    assert len(capsys.readouterr().out.splitlines()) == 2


def test_main_rejects_unknown_dataset_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["run_beir_eval.py", "not-a-real-dataset"])
    with pytest.raises(SystemExit) as exc_info:
        run_beir_eval_module.main()
    assert exc_info.value.code == 2
