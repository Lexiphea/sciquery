from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from sciquery.api.app import create_app
from sciquery.api.container import AppState
from sciquery.config import Settings
from sciquery.db import init_db
from sciquery.models import Base, Highlight, Paper


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as session:
        session.add_all(
            [
                Paper(paper_id="p1", title="Neural Retrieval"),
                Paper(paper_id="p2", title="Citation Graphs"),
            ]
        )
        session.commit()
    state = AppState(
        settings=Settings(
            db_url="sqlite:///:memory:",
            data_dir=str(tmp_path),
            index_dir=str(tmp_path / "index"),
            llm_provider="mock",
        ),
        session_factory=factory,
    )
    return TestClient(create_app(state))


BODY = {
    "page": 3,
    "quote": "attention is all you need",
    "prefix": "we show ",
    "suffix": ".",
    "tag": "claim",
}


def test_highlights_table_is_created_by_create_all(tmp_path: Path) -> None:
    # New tables ride in on ``create_all``; only new *columns* on existing tables
    # need db.py's additive list.
    engine = init_db(
        Settings(
            db_url=f"sqlite:///{tmp_path / 'fresh.db'}",
            data_dir=str(tmp_path),
            index_dir=str(tmp_path / "index"),
        )
    )
    assert "highlights" in inspect(engine).get_table_names()


def test_create_list_and_delete_highlight(client: TestClient) -> None:
    created = client.post("/papers/p1/highlights", json=BODY)
    assert created.status_code == 201
    highlight = created.json()
    assert highlight["paper_id"] == "p1"
    assert highlight["page"] == 3
    assert highlight["quote"] == "attention is all you need"
    assert highlight["prefix"] == "we show "
    assert highlight["suffix"] == "."
    assert highlight["tag"] == "claim"
    assert highlight["created_at"]

    listed = client.get("/papers/p1/highlights")
    assert listed.status_code == 200
    assert [item["id"] for item in listed.json()] == [highlight["id"]]

    deleted = client.delete(f"/papers/p1/highlights/{highlight['id']}")
    assert deleted.status_code == 200
    assert deleted.json() == {"status": "deleted"}
    assert client.get("/papers/p1/highlights").json() == []


def test_highlights_are_listed_in_reading_order(client: TestClient) -> None:
    for page in (7, 2, 4):
        assert client.post("/papers/p1/highlights", json={**BODY, "page": page}).status_code == 201
    assert [item["page"] for item in client.get("/papers/p1/highlights").json()] == [2, 4, 7]


def test_highlights_are_scoped_to_their_paper(client: TestClient) -> None:
    created = client.post("/papers/p1/highlights", json=BODY).json()
    assert client.get("/papers/p2/highlights").json() == []
    # The id exists, but not under this paper — the URL must not address it.
    assert client.delete(f"/papers/p2/highlights/{created['id']}").status_code == 404
    assert (
        client.patch(f"/papers/p2/highlights/{created['id']}", json={"tag": "todo"}).status_code
        == 404
    )
    assert client.get("/papers/p1/highlights").json()[0]["id"] == created["id"]


def test_retagging_a_highlight_keeps_its_passage(client: TestClient) -> None:
    created = client.post("/papers/p1/highlights", json=BODY).json()
    patched = client.patch(f"/papers/p1/highlights/{created['id']}", json={"tag": "result"})
    assert patched.status_code == 200
    assert patched.json()["tag"] == "result"
    # A re-tag is a change of mind about the passage, not a new passage.
    assert patched.json()["id"] == created["id"]
    assert patched.json()["quote"] == created["quote"]
    assert patched.json()["page"] == created["page"]
    assert client.get("/papers/p1/highlights").json()[0]["tag"] == "result"


@pytest.mark.parametrize("body", [{"tag": "important"}, {"tag": ""}, {}, {"quote": "elsewhere"}])
def test_invalid_retags_are_rejected(client: TestClient, body: dict[str, object]) -> None:
    created = client.post("/papers/p1/highlights", json=BODY).json()
    assert client.patch(f"/papers/p1/highlights/{created['id']}", json=body).status_code == 422
    assert client.get("/papers/p1/highlights").json()[0]["tag"] == "claim"


def test_unknown_paper_is_not_found(client: TestClient) -> None:
    assert client.get("/papers/nope/highlights").status_code == 404
    assert client.post("/papers/nope/highlights", json=BODY).status_code == 404


def test_unknown_highlight_is_not_found(client: TestClient) -> None:
    assert client.delete("/papers/p1/highlights/nope").status_code == 404
    assert client.patch("/papers/p1/highlights/nope", json={"tag": "todo"}).status_code == 404


@pytest.mark.parametrize(
    "patch",
    [
        {"quote": ""},
        {"quote": "   \n  "},
        {"tag": "important"},
        {"tag": ""},
        {"page": 0},
        {"prefix": "x" * 33},
    ],
)
def test_invalid_highlight_bodies_are_rejected(
    client: TestClient, patch: dict[str, object]
) -> None:
    response = client.post("/papers/p1/highlights", json={**BODY, **patch})
    assert response.status_code == 422
    assert client.get("/papers/p1/highlights").json() == []


def test_quote_is_stored_stripped(client: TestClient) -> None:
    created = client.post("/papers/p1/highlights", json={**BODY, "quote": "  spaced out \n"}).json()
    assert created["quote"] == "spaced out"


def test_highlight_persists_without_context(client: TestClient) -> None:
    created = client.post(
        "/papers/p1/highlights",
        json={"page": 1, "quote": "a lone quote", "tag": "todo"},
    )
    assert created.status_code == 201
    assert created.json()["prefix"] is None
    assert created.json()["suffix"] is None


def test_versioned_prefix_serves_highlights(client: TestClient) -> None:
    created = client.post("/v1/papers/p1/highlights", json=BODY)
    assert created.status_code == 201
    assert [item["id"] for item in client.get("/v1/papers/p1/highlights").json()] == [
        created.json()["id"]
    ]


def test_model_defaults_fill_id_and_created_at(tmp_path: Path) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'model.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as session:
        session.add(Paper(paper_id="p1"))
        highlight = Highlight(paper_id="p1", page=1, quote="q", tag="method")
        session.add(highlight)
        session.commit()
        assert highlight.id
        assert highlight.created_at is not None
