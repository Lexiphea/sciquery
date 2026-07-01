from __future__ import annotations

from pathlib import Path

import pytest
from scripts.run_beir_eval import build_isolated_settings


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
