"""Shared pytest fixtures."""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from pathlib import Path

import pytest

import sciquery.db as db_module
from sciquery.config import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings pointing at an isolated temp SQLite DB and data dirs."""
    return Settings(
        db_url=f"sqlite:///{tmp_path / 'test.db'}",
        data_dir=str(tmp_path),
        index_dir=str(tmp_path / "index"),
    )


@pytest.fixture
def fresh_db(settings: Settings) -> Iterator[Settings]:
    """Reset the module-level engine so each test gets a clean database."""
    db_module._engine = None
    db_module._SessionLocal = None
    importlib.reload(db_module)
    db_module._engine = None
    db_module._SessionLocal = None
    yield settings
    db_module._engine = None
    db_module._SessionLocal = None
