"""The reader's notes as a searchable, separate index (F14).

Notes get their own HNSW namespace, added exactly the way the paper-level
namespace behind "similar papers" was: a name in ``index.manager.NAMESPACES``, a
typed ``add``/``search`` pair on :class:`~sciquery.index.manager.IndexManager`,
and vectors written on the request path rather than during an ingestion rebuild.

The separation is the *point*, not an implementation detail. Nothing in
``retrieval/service.py`` — and therefore nothing behind ``/search`` or
``/synthesize`` — names the ``notes`` namespace, so a formal report can never
cite the reader back at themselves. Only ``search_my_notes`` queries it, and only
chat can call that.

Indexing is best effort: the ``notes`` row is the durable record, the vector is
what makes it findable. A vector that cannot be written (a model that is
unavailable, a dimension change since the last rebuild) costs the note its
discoverability in chat, never the note itself.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select

from sciquery.api.container import AppState
from sciquery.models import Note, Paper

logger = logging.getLogger(__name__)

NOTES_NAMESPACE = "notes"


@dataclass(frozen=True)
class NoteHit:
    """One note matched by ``search_my_notes``, with the paper it was written on."""

    note_id: str
    paper_id: str
    title: str | None
    text: str
    score: float


def index_note(state: AppState, note_id: str, text: str) -> None:
    """Embed a note under its own id. Re-indexing the same id replaces its vector."""
    try:
        vectors = state.embedder.embed_texts([text])
        with state.index_write_lock:
            state.index_manager.add_notes([note_id], vectors)
            _persist(state)
    except Exception:
        logger.exception("Note %s was saved, but it could not be indexed", note_id)


def unindex_notes(state: AppState, note_ids: list[str]) -> None:
    """Retire notes from the namespace. Ids that were never indexed are ignored."""
    if not note_ids:
        return
    try:
        with state.index_write_lock:
            state.index_manager.remove(NOTES_NAMESPACE, note_ids)
            _persist(state)
    except Exception:
        logger.exception("Notes %s were deleted, but the index still holds them", note_ids)


def search_notes(state: AppState, query: str, limit: int) -> list[NoteHit]:
    """Rank the reader's notes against ``query``, most similar first.

    Corpus-wide over the reader's own writing: each hit names the paper it was
    written on, which is how the model tells one reading from another.
    """
    manager = state.index_manager
    if limit <= 0 or manager.namespaces[NOTES_NAMESPACE].index.count == 0:
        return []
    matches = manager.search_notes(state.embedder.embed_query(query), limit)
    if not matches:
        return []
    scores = dict(matches)
    with state.session_factory() as session:
        rows = session.execute(
            select(Note.id, Note.paper_id, Note.text, Paper.title)
            .join(Paper, Paper.paper_id == Note.paper_id)
            .where(Note.id.in_(list(scores)))
        ).all()
    hits = [
        NoteHit(
            note_id=note_id,
            paper_id=paper_id,
            title=title,
            text=text,
            score=round(float(scores[note_id]), 6),
        )
        for note_id, paper_id, text, title in rows
    ]
    return sorted(hits, key=lambda hit: (-hit.score, hit.note_id))


def _persist(state: AppState) -> None:
    """Write just the notes namespace to disk. Call under ``index_write_lock``.

    A note is a single-row write on the request path, so it must not pay for a
    full-corpus save -- and it must not be lost when the process reloads indexes
    after some unrelated ingest bumps the generation token. The lock is the same
    one ingestion takes around ``save_all``, which shares these files.
    """
    state.index_manager.save_namespace(Path(state.settings.index_dir), NOTES_NAMESPACE)
    # Same contract as an ingest: sibling workers only reload from disk when the
    # generation token moves, so without the bump the note stays findable in the
    # one process that wrote it and nowhere else.
    state.bump_index_generation()
