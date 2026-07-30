"""arXiv digest review queue (F15).

Four endpoints over one queue: read it, refill it, and give a candidate a
verdict. Accept is the only path into the library and it is always explicit --
there is no endpoint here that ingests anything on its own.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select

from sciquery.api.container import AppState
from sciquery.api.routes.deps import get_state
from sciquery.ingestion.digest import ACCEPTED, DISMISSED, PENDING, fetch_digest, ingest_accepted
from sciquery.models import DigestItem, Paper
from sciquery.schemas import (
    DigestFetchOut,
    DigestItemOut,
    DigestListOut,
    DigestStatus,
)

router = APIRouter(tags=["digest"])
StateDep = Annotated[AppState, Depends(get_state)]

# The queue is a review surface, not an archive: past ~50 rows a reader is
# skimming, not reviewing, and a fetch should be preferred to a deeper scroll.
MAX_ITEMS = 50


@router.get("/digest", response_model=DigestListOut)
def list_digest(
    state: StateDep,
    status: DigestStatus = "pending",
    limit: Annotated[int, Query(ge=1, le=MAX_ITEMS)] = MAX_ITEMS,
) -> DigestListOut:
    """One status' slice of the queue, closest-to-the-corpus first."""
    with state.session_factory() as session:
        items = session.scalars(
            select(DigestItem)
            .where(DigestItem.status == status)
            # Nulls sort last: an unscored candidate is not a close one.
            .order_by(DigestItem.score.is_(None), DigestItem.score.desc(), DigestItem.fetched_at)
            .limit(limit)
        ).all()
        counts = {
            str(row.status): int(row.total)
            for row in session.execute(
                select(DigestItem.status, func.count().label("total")).group_by(DigestItem.status)
            )
        }
        accepted_paper_ids = _accepted_paper_ids(state, items)
        return DigestListOut(
            items=[_item_out(item, accepted_paper_ids.get(item.arxiv_id)) for item in items],
            counts={status_name: counts.get(status_name, 0) for status_name in _STATUSES},
        )


@router.post("/digest/fetch", response_model=DigestFetchOut)
def fetch(state: StateDep) -> DigestFetchOut:
    """Refill the queue from one page of recent arXiv listings."""
    result = fetch_digest(state)
    return DigestFetchOut(
        categories=result.categories,
        fetched=result.fetched,
        added=result.added,
        skipped_in_corpus=result.skipped_in_corpus,
        skipped_seen=result.skipped_seen,
    )


@router.post("/digest/{item_id}/accept", response_model=DigestItemOut)
def accept(item_id: str, state: StateDep) -> DigestItemOut:
    """Ingest the candidate and mark it accepted. The only path into the library."""
    arxiv_id, already_accepted = _verdict_target(state, item_id)
    paper_id = (
        _paper_id_for(state, arxiv_id) if already_accepted else ingest_accepted(state, arxiv_id)
    )
    # A failed ingestion leaves the candidate pending rather than marking it
    # accepted: the row is still awaiting a verdict that took effect, so the
    # reader can try again.
    if paper_id is None and not already_accepted:
        raise HTTPException(
            status_code=502,
            detail="arXiv returned no record for this candidate; nothing was added.",
        )
    return _item_out(_set_status(state, item_id, ACCEPTED), paper_id)


@router.post("/digest/{item_id}/dismiss", response_model=DigestItemOut)
def dismiss(item_id: str, state: StateDep) -> DigestItemOut:
    """Retire the candidate. Later fetches never surface it again."""
    return _item_out(_set_status(state, item_id, DISMISSED), None)


_STATUSES = (PENDING, ACCEPTED, DISMISSED)


def _verdict_target(state: AppState, item_id: str) -> tuple[str, bool]:
    with state.session_factory() as session:
        item = session.get(DigestItem, item_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Digest item not found")
        return item.arxiv_id, item.status == ACCEPTED


def _set_status(state: AppState, item_id: str, status: str) -> DigestItem:
    with state.session_factory() as session:
        item = session.get(DigestItem, item_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Digest item not found")
        item.status = status
        session.commit()
        return item


def _paper_id_for(state: AppState, arxiv_id: str) -> str | None:
    with state.session_factory() as session:
        return session.scalar(select(Paper.paper_id).where(Paper.arxiv_id_key == arxiv_id))


def _accepted_paper_ids(state: AppState, items: Sequence[DigestItem]) -> dict[str, str]:
    """arXiv id -> paper id for the accepted rows in this slice."""
    arxiv_ids = [item.arxiv_id for item in items if item.status == ACCEPTED]
    if not arxiv_ids:
        return {}
    with state.session_factory() as session:
        rows = session.execute(
            select(Paper.arxiv_id_key, Paper.paper_id).where(Paper.arxiv_id_key.in_(arxiv_ids))
        )
        return {str(key): paper_id for key, paper_id in rows if key}


def _item_out(item: DigestItem, paper_id: str | None) -> DigestItemOut:
    return DigestItemOut(
        id=item.id,
        arxiv_id=item.arxiv_id,
        title=item.title,
        authors=list(item.authors or ()),
        year=item.year,
        abstract=item.abstract,
        categories=list(item.categories or ()),
        score=item.score,
        status=item.status,  # type: ignore[arg-type]
        fetched_at=item.fetched_at,
        paper_id=paper_id,
    )
