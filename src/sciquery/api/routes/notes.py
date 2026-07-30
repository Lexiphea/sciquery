from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from sciquery.api.container import AppState
from sciquery.api.notes import index_note, unindex_notes
from sciquery.api.routes.deps import get_state
from sciquery.models import Highlight, Note, Paper
from sciquery.schemas import NoteCreate, NoteOut, NoteUpdate

# Notes (F14) are the reader's own writing kept beside the paper: either attached
# to one highlight or standing alone on the paper. They are embedded into a
# separate index namespace (see ``sciquery.api.notes``) so chat can find them and
# /synthesize cannot.
router = APIRouter(prefix="/papers", tags=["notes"])
StateDep = Annotated[AppState, Depends(get_state)]


def _out(note: Note) -> NoteOut:
    return NoteOut.model_validate(note, from_attributes=True)


@router.get("/{paper_id}/notes", response_model=list[NoteOut])
def list_notes(paper_id: str, state: StateDep) -> list[NoteOut]:
    with state.session_factory() as session:
        _require_paper(session, paper_id)
        # Oldest first: a paper's notes read as the order the reader thought them.
        notes = session.scalars(
            select(Note).where(Note.paper_id == paper_id).order_by(Note.created_at, Note.id)
        ).all()
        return [_out(note) for note in notes]


@router.post("/{paper_id}/notes", response_model=NoteOut, status_code=201)
def create_note(paper_id: str, request: NoteCreate, state: StateDep) -> NoteOut:
    with state.session_factory() as session:
        _require_paper(session, paper_id)
        if request.highlight_id is not None:
            highlight = session.get(Highlight, request.highlight_id)
            # A cross-paper anchor is a malformed request, not a missing one: the
            # paper in the path is real and so is the highlight, but a note may
            # not reach from one paper into another's passage.
            if highlight is None or highlight.paper_id != paper_id:
                raise HTTPException(
                    status_code=422, detail="highlight_id does not belong to this paper"
                )
        note = Note(paper_id=paper_id, highlight_id=request.highlight_id, text=request.text)
        session.add(note)
        session.commit()
        out = _out(note)
    index_note(state, out.id, out.text)
    return out


@router.patch("/{paper_id}/notes/{note_id}", response_model=NoteOut)
def update_note(paper_id: str, note_id: str, request: NoteUpdate, state: StateDep) -> NoteOut:
    with state.session_factory() as session:
        note = _require_note(session, paper_id, note_id)
        note.text = request.text
        session.commit()
        out = _out(note)
    # Same id, new vector: the note is still the same note.
    index_note(state, out.id, out.text)
    return out


@router.delete("/{paper_id}/notes/{note_id}")
def delete_note(paper_id: str, note_id: str, state: StateDep) -> dict[str, str]:
    with state.session_factory() as session:
        note = _require_note(session, paper_id, note_id)
        session.delete(note)
        session.commit()
    unindex_notes(state, [note_id])
    return {"status": "deleted"}


def _require_paper(session: Session, paper_id: str) -> None:
    if session.get(Paper, paper_id) is None:
        raise HTTPException(status_code=404, detail="Paper not found")


def _require_note(session: Session, paper_id: str, note_id: str) -> Note:
    note = session.get(Note, note_id)
    # Scoped to the paper in the path, like highlights: a note id from another
    # paper is not found here, so the URL never lies about what it addresses.
    if note is None or note.paper_id != paper_id:
        raise HTTPException(status_code=404, detail="Note not found")
    return note
