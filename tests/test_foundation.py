"""Foundation smoke tests: config, DB, API, and interface imports."""

from __future__ import annotations

import importlib

from fastapi.testclient import TestClient
from sqlalchemy import inspect

import sciquery.db as db_module
from sciquery.api.app import create_app
from sciquery.config import Settings, get_settings

EXPECTED_TABLES = {
    "papers",
    "chunks",
    "citations",
    "graph_edges",
    "ingestion_jobs",
    "evaluation_runs",
}

BASE_MODULES = [
    "sciquery.ingestion.base",
    "sciquery.parsing.base",
    "sciquery.embedding.base",
    "sciquery.index.base",
    "sciquery.graph.base",
    "sciquery.retrieval.base",
    "sciquery.synthesis.base",
    "sciquery.evaluation.base",
]


def test_settings_load() -> None:
    settings = get_settings()
    assert settings.chunk_size_tokens == 450
    assert settings.hnsw_m == 16
    assert settings.llm_provider in {"anthropic", "mock"}


def test_init_db_creates_tables(fresh_db: Settings) -> None:
    engine = db_module.init_db(fresh_db)
    tables = set(inspect(engine).get_table_names())
    assert EXPECTED_TABLES.issubset(tables)


def test_health_endpoint() -> None:
    client = TestClient(create_app())
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_base_modules_import() -> None:
    for name in BASE_MODULES:
        importlib.import_module(name)
