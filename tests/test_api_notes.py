"""Notes (F14): CRUD, the separate index namespace, and the provenance guarantee.

The load-bearing test in this file is
``test_notes_namespace_is_unreachable_from_search_and_synthesize``. Everything
else is ordinary endpoint behaviour; that one is the product promise -- chat may
cite the reader's notes, a formal report may never.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from tests.test_api import ApiWorld, api_world  # noqa: F401

from sciquery.api.app import create_app
from sciquery.api.container import AppState
from sciquery.api.notes import search_notes
from sciquery.config import Settings
from sciquery.db import init_db
from sciquery.index import IndexManager
from sciquery.ingestion.pipeline import rebuild_ingestion_indexes
from sciquery.models import Base, Highlight, Note, Paper
from sciquery.schemas import NOTE_MAX_CHARS
from sciquery.synthesis.chat_sources import ChatSourceRegistry

HIGHLIGHT = {
    "page": 2,
    "quote": "attention is all you need",
    "prefix": "we show ",
    "suffix": ".",
    "tag": "claim",
}


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """A minimal app for endpoint behaviour: no embedder, so no index writes."""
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
        embedder=None,
    )
    return TestClient(create_app(state))


def test_notes_table_is_created_by_create_all(tmp_path: Path) -> None:
    # New tables ride in on ``create_all``; only new *columns* on existing tables
    # need db.py's additive list.
    engine = init_db(
        Settings(
            db_url=f"sqlite:///{tmp_path / 'fresh.db'}",
            data_dir=str(tmp_path),
            index_dir=str(tmp_path / "index"),
        )
    )
    assert "notes" in inspect(engine).get_table_names()


def test_create_list_update_and_delete_note(client: TestClient) -> None:
    created = client.post("/papers/p1/notes", json={"text": "  the trick is the prior  "})
    assert created.status_code == 201
    note = created.json()
    assert note["paper_id"] == "p1"
    assert note["highlight_id"] is None
    # Stored stripped: leading whitespace is typing, not content.
    assert note["text"] == "the trick is the prior"
    assert note["created_at"] and note["updated_at"]

    assert [item["id"] for item in client.get("/papers/p1/notes").json()] == [note["id"]]

    patched = client.patch(f"/papers/p1/notes/{note['id']}", json={"text": "the prior does it"})
    assert patched.status_code == 200
    assert patched.json()["text"] == "the prior does it"
    assert patched.json()["id"] == note["id"]

    deleted = client.delete(f"/papers/p1/notes/{note['id']}")
    assert deleted.status_code == 200
    assert deleted.json() == {"status": "deleted"}
    assert client.get("/papers/p1/notes").json() == []


def test_note_may_annotate_a_highlight_on_the_same_paper(client: TestClient) -> None:
    highlight = client.post("/papers/p1/highlights", json=HIGHLIGHT).json()
    created = client.post(
        "/papers/p1/notes", json={"text": "overstated", "highlight_id": highlight["id"]}
    )
    assert created.status_code == 201
    assert created.json()["highlight_id"] == highlight["id"]


def test_note_cannot_annotate_a_highlight_on_another_paper(client: TestClient) -> None:
    highlight = client.post("/papers/p1/highlights", json=HIGHLIGHT).json()
    # The paper is real and the highlight is real; the pairing is not.
    response = client.post(
        "/papers/p2/notes", json={"text": "overstated", "highlight_id": highlight["id"]}
    )
    assert response.status_code == 422
    assert client.get("/papers/p2/notes").json() == []


def test_unknown_highlight_id_is_rejected(client: TestClient) -> None:
    assert (
        client.post("/papers/p1/notes", json={"text": "x", "highlight_id": "nope"}).status_code
        == 422
    )


def test_notes_are_listed_in_the_order_they_were_written(client: TestClient) -> None:
    for text in ("first", "second", "third"):
        assert client.post("/papers/p1/notes", json={"text": text}).status_code == 201
    assert [item["text"] for item in client.get("/papers/p1/notes").json()] == [
        "first",
        "second",
        "third",
    ]


def test_notes_are_scoped_to_their_paper(client: TestClient) -> None:
    created = client.post("/papers/p1/notes", json={"text": "mine"}).json()
    assert client.get("/papers/p2/notes").json() == []
    assert client.patch(f"/papers/p2/notes/{created['id']}", json={"text": "x"}).status_code == 404
    assert client.delete(f"/papers/p2/notes/{created['id']}").status_code == 404
    assert client.get("/papers/p1/notes").json()[0]["text"] == "mine"


def test_unknown_paper_and_note_are_not_found(client: TestClient) -> None:
    assert client.get("/papers/nope/notes").status_code == 404
    assert client.post("/papers/nope/notes", json={"text": "x"}).status_code == 404
    assert client.patch("/papers/p1/notes/nope", json={"text": "x"}).status_code == 404
    assert client.delete("/papers/p1/notes/nope").status_code == 404


@pytest.mark.parametrize("body", [{"text": ""}, {"text": "   \n  "}, {"text": "x" * 4001}, {}])
def test_invalid_note_bodies_are_rejected(client: TestClient, body: dict[str, object]) -> None:
    assert client.post("/papers/p1/notes", json=body).status_code == 422
    assert client.get("/papers/p1/notes").json() == []


@pytest.mark.parametrize(
    "body", [{"text": ""}, {"text": " "}, {"text": "x" * (NOTE_MAX_CHARS + 1)}]
)
def test_invalid_note_updates_are_rejected(client: TestClient, body: dict[str, object]) -> None:
    created = client.post("/papers/p1/notes", json={"text": "kept"}).json()
    assert client.patch(f"/papers/p1/notes/{created['id']}", json=body).status_code == 422
    assert client.get("/papers/p1/notes").json()[0]["text"] == "kept"


# ---------------------------------------------------------------------------
# The separate namespace
# ---------------------------------------------------------------------------
def _note_count(world: ApiWorld) -> int:
    return world.state.index_manager.namespaces["notes"].index.count


def test_notes_are_embedded_on_create_reindexed_on_update_and_removed_on_delete(
    api_world: ApiWorld,  # noqa: F811
) -> None:
    assert _note_count(api_world) == 0
    created = api_world.client.post(
        "/papers/p1/notes", json={"text": "bayesian statistics reading"}
    ).json()
    assert _note_count(api_world) == 1
    assert [hit.note_id for hit in search_notes(api_world.state, "bayesian statistics", 5)] == [
        created["id"]
    ]

    # An update replaces the vector under the same id rather than adding a second.
    api_world.client.patch(
        f"/papers/p1/notes/{created['id']}", json={"text": "citation graph reading"}
    )
    assert _note_count(api_world) == 1
    assert [hit.text for hit in search_notes(api_world.state, "citation graph", 5)] == [
        "citation graph reading"
    ]

    api_world.client.delete(f"/papers/p1/notes/{created['id']}")
    assert _note_count(api_world) == 0
    assert search_notes(api_world.state, "citation graph", 5) == []


def test_a_corpus_rebuild_never_writes_over_the_notes_namespace(
    api_world: ApiWorld,  # noqa: F811
) -> None:
    """A rebuild persists from its own process' IndexManager, which has no reason
    to hold the note vectors the API process wrote on the request path.

    Saving every namespace pushed that snapshot over the notes files -- and a
    worker that had only just loaded them holds *nothing* there, so the note was
    deleted from disk and lost for every process that reloaded afterwards. The
    stale snapshot is simulated by emptying the namespace in memory after the note
    is durably written, which is exactly what a fresh worker holds.
    """
    note = api_world.client.post(
        "/papers/p1/notes", json={"text": "bayesian statistics reading"}
    ).json()
    index_dir = Path(api_world.state.settings.index_dir)
    assert (index_dir / "notes" / "id_map.json").exists()

    api_world.state.index_manager.rebuild("notes")
    rebuild_ingestion_indexes(api_world.state)

    reloaded = IndexManager()
    reloaded.load_all(index_dir)
    assert note["id"] in reloaded.namespaces["notes"].entity_to_int
    # The namespaces the rebuild owns were still written.
    for namespace in ("papers", "chunks"):
        assert reloaded.namespaces[namespace].index.count > 0


def test_notes_namespace_is_unreachable_from_search_and_synthesize(
    api_world: ApiWorld,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The provenance guarantee: chat may cite a note, a report may not.

    The note's text is written so the corpus embedder ranks it highly for the
    query -- if any retrieval path reached the ``notes`` namespace, this note
    would come back first. ``search_notes`` proves it really is indexed and
    findable, so the absence below is isolation rather than an empty index.
    """
    note = api_world.client.post(
        "/papers/p1/notes",
        json={"text": "bayesian bayesian bayesian statistics is the whole trick here"},
    ).json()
    query = "bayesian statistics"

    # Indexed and findable through the one door that opens onto it.
    assert [hit.note_id for hit in search_notes(api_world.state, query, 5)] == [note["id"]]
    # And nowhere else: the corpus namespaces never learned the note's id.
    for namespace in ("papers", "chunks", "citation_contexts", "general_papers"):
        state = api_world.state.index_manager.namespaces[namespace]
        assert note["id"] not in state.entity_to_int

    # Every ANN query either endpoint makes is recorded, so the guarantee is
    # checked at the namespace boundary and not only in the shape of the output.
    queried: list[str] = []
    manager = api_world.state.index_manager
    original = manager._search  # noqa: SLF001

    def recording_search(namespace: str, *args: object, **kwargs: object) -> object:
        queried.append(namespace)
        return original(namespace, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(manager, "_search", recording_search)

    searched = api_world.client.post("/search", json={"query": query, "top_k": 10})
    assert searched.status_code == 200
    results = searched.json()["results"]
    assert results, "the corpus itself must still answer the query"
    assert all(note["text"] not in str(item) for item in results)
    assert all(item.get("chunk_id") != note["id"] for item in results)

    synthesized = api_world.client.post(
        "/synthesize", json={"query": query, "retrieval_mode": "hybrid", "top_k": 10}
    )
    assert synthesized.status_code == 200
    sources = synthesized.json()["sources"]
    assert all(note["text"] not in str(source) for source in sources)
    assert all(source.get("chunk_id") != note["id"] for source in sources)

    assert queried, "both endpoints must have gone through the vector index"
    assert "notes" not in queried


# ---------------------------------------------------------------------------
# The chat tool
# ---------------------------------------------------------------------------
def test_search_my_notes_registers_each_note_as_its_own_source(
    api_world: ApiWorld,  # noqa: F811
) -> None:
    token = "notes-session"
    api_world.state.chat_source_registry.create(token)
    api_world.state.chat_source_registry.activate(token)
    # Two notes on one paper: neither has a chunk, so the registry must key them
    # by note id or they would collapse into a single [S#] marker.
    for text in ("bayesian statistics first reading", "bayesian statistics second reading"):
        api_world.client.post("/papers/p1/notes", json={"text": text})

    response = api_world.client.post(
        "/internal/chat-tools/search-notes",
        json={"query": "bayesian statistics", "top_k": 5},
        headers={"X-Internal-Token": api_world.state.internal_token},
    )

    assert response.status_code == 200
    notes = response.json()["notes"]
    assert len(notes) == 2
    assert {note["source_id"] for note in notes} == {"S1", "S2"}
    assert all(note["source_type"] == "note" for note in notes)
    assert all(note["paper_id"] == "p1" for note in notes)
    assert all(note["title"] == "Neural Retrieval" for note in notes)
    # A note is not a passage of a paper, so it never claims to be a chunk.
    assert all("chunk_id" not in note for note in notes)


def test_a_note_and_its_paper_never_share_a_marker() -> None:
    """A note has a paper_id and no chunk, exactly like a ``similar_papers`` hit.

    Without the note-id branch in the registry the two would be deduplicated
    into one [S#], and a cited paper would resolve to the reader's note.
    """
    registry = ChatSourceRegistry()
    registry.create("t")
    registry.activate("t")

    paper = registry.register_active([{"paper_id": "p1", "title": "Neural Retrieval"}])
    note = registry.register_active([{"source_type": "note", "note_id": "n1", "paper_id": "p1"}])
    again = registry.register_active([{"source_type": "note", "note_id": "n1", "paper_id": "p1"}])

    assert paper[0]["source_id"] != note[0]["source_id"]
    # The same note twice is still one source, though.
    assert again[0]["source_id"] == note[0]["source_id"]
    assert len(registry.entries["t"]) == 2


def test_search_my_notes_requires_the_shared_secret(api_world: ApiWorld) -> None:  # noqa: F811
    payload = {"query": "bayesian statistics"}
    assert (
        api_world.client.post("/internal/chat-tools/search-notes", json=payload).status_code == 403
    )
    assert (
        api_world.client.post(
            "/internal/chat-tools/search-notes",
            json=payload,
            headers={"X-Internal-Token": "wrong"},
        ).status_code
        == 403
    )


def test_search_my_notes_is_empty_when_nothing_has_been_written(
    api_world: ApiWorld,  # noqa: F811
) -> None:
    response = api_world.client.post(
        "/internal/chat-tools/search-notes",
        json={"query": "bayesian statistics"},
        headers={"X-Internal-Token": api_world.state.internal_token},
    )
    assert response.status_code == 200
    assert response.json()["notes"] == []


# ---------------------------------------------------------------------------
# The delete sweep
# ---------------------------------------------------------------------------
def test_deleting_a_paper_sweeps_its_highlights_and_notes(api_world: ApiWorld) -> None:  # noqa: F811
    api_world.client.post("/papers/p1/highlights", json=HIGHLIGHT)
    highlight = api_world.client.post("/papers/p1/highlights", json=HIGHLIGHT).json()
    api_world.client.post("/papers/p1/notes", json={"text": "bayesian statistics standalone"})
    api_world.client.post(
        "/papers/p1/notes",
        json={"text": "bayesian statistics on a highlight", "highlight_id": highlight["id"]},
    )
    # A second paper's annotations must survive the sweep.
    api_world.client.post("/papers/p2/highlights", json=HIGHLIGHT)
    kept = api_world.client.post("/papers/p2/notes", json={"text": "citation graph kept"}).json()
    assert _note_count(api_world) == 3

    assert api_world.client.delete("/papers/p1").status_code == 204

    with api_world.session_factory() as session:
        assert session.scalars(select(Note).where(Note.paper_id == "p1")).all() == []
        assert session.scalars(select(Highlight).where(Highlight.paper_id == "p1")).all() == []
        assert len(session.scalars(select(Note).where(Note.paper_id == "p2")).all()) == 1
        assert len(session.scalars(select(Highlight).where(Highlight.paper_id == "p2")).all()) == 1
    assert _note_count(api_world) == 1
    assert [hit.note_id for hit in search_notes(api_world.state, "citation graph", 5)] == [
        kept["id"]
    ]
