from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from sciquery.api.container import AppState
from sciquery.api.routes.deps import get_state
from sciquery.models import Highlight, Paper
from sciquery.schemas import HighlightCreate, HighlightOut, HighlightUpdate

# Highlights hang off a paper but own no metadata: they are reader state stored
# beside the PDF blob, never written into it. See ``Highlight`` for why the
# anchor is a text quote.
router = APIRouter(prefix="/papers", tags=["highlights"])
StateDep = Annotated[AppState, Depends(get_state)]


def _out(highlight: Highlight) -> HighlightOut:
    return HighlightOut.model_validate(highlight, from_attributes=True)


@router.get("/{paper_id}/highlights", response_model=list[HighlightOut])
def list_highlights(paper_id: str, state: StateDep) -> list[HighlightOut]:
    with state.session_factory() as session:
        if session.get(Paper, paper_id) is None:
            raise HTTPException(status_code=404, detail="Paper not found")
        # Reading order, then the order they were made: the list reads like a
        # pass through the paper rather than a reverse-chronological log.
        highlights = session.scalars(
            select(Highlight)
            .where(Highlight.paper_id == paper_id)
            .order_by(Highlight.page, Highlight.created_at, Highlight.id)
        ).all()
        return [_out(highlight) for highlight in highlights]


@router.post("/{paper_id}/highlights", response_model=HighlightOut, status_code=201)
def create_highlight(paper_id: str, request: HighlightCreate, state: StateDep) -> HighlightOut:
    with state.session_factory() as session:
        if session.get(Paper, paper_id) is None:
            raise HTTPException(status_code=404, detail="Paper not found")
        highlight = Highlight(
            paper_id=paper_id,
            page=request.page,
            quote=request.quote,
            prefix=request.prefix,
            suffix=request.suffix,
            tag=request.tag,
        )
        session.add(highlight)
        session.commit()
        return _out(highlight)


def _owned(session: Session, paper_id: str, highlight_id: str) -> Highlight:
    highlight = session.get(Highlight, highlight_id)
    # Scoped to the paper in the path: a highlight id from another paper is
    # not found here, so the URL never lies about what it addresses.
    if highlight is None or highlight.paper_id != paper_id:
        raise HTTPException(status_code=404, detail="Highlight not found")
    return highlight


@router.patch("/{paper_id}/highlights/{highlight_id}", response_model=HighlightOut)
def update_highlight(
    paper_id: str, highlight_id: str, request: HighlightUpdate, state: StateDep
) -> HighlightOut:
    with state.session_factory() as session:
        highlight = _owned(session, paper_id, highlight_id)
        highlight.tag = request.tag
        session.commit()
        return _out(highlight)


@router.delete("/{paper_id}/highlights/{highlight_id}")
def delete_highlight(paper_id: str, highlight_id: str, state: StateDep) -> dict[str, str]:
    with state.session_factory() as session:
        session.delete(_owned(session, paper_id, highlight_id))
        session.commit()
    return {"status": "deleted"}
