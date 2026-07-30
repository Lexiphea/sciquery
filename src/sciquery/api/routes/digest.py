"""arXiv digest review queue (F15).

Four endpoints over one queue: read it, refill it, and give a candidate a
verdict. Accept is the only path into the library and it is always explicit --
there is no endpoint here that ingests anything on its own.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select, update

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
    item = _load_item(state, item_id)
    # The status flip is the claim: it happens before the ingestion, conditional
    # on the row not already being accepted, so two concurrent accepts cannot both
    # reach the ingestion path. Whoever loses reads the accepted row back instead
    # of adding the paper a second time.
    if item.status == ACCEPTED or not _claim_for_accept(state, item_id):
        return _item_out(_load_item(state, item_id), _paper_id_for(state, item.arxiv_id))
    paper_id = ingest_accepted(state, item.arxiv_id)
    # A failed ingestion releases the claim rather than leaving the candidate
    # accepted: the row is still awaiting a verdict that took effect, so the
    # reader can try again. "Failed" is the job's verdict, not the absence of a
    # Paper row -- a run that stored metadata and then failed to parse the PDF
    # must land here too, or the candidate is stranded as accepted-but-unindexed.
    if paper_id is None:
        _set_status(state, item_id, item.status)
        raise HTTPException(
            status_code=502,
            detail="Ingesting this candidate failed; it is back in the queue to retry.",
        )
    return _item_out(_load_item(state, item_id), paper_id)


@router.post("/digest/{item_id}/dismiss", response_model=DigestItemOut)
def dismiss(item_id: str, state: StateDep) -> DigestItemOut:
    """Retire the candidate. Later fetches never surface it again."""
    if _load_item(state, item_id).status == ACCEPTED:
        # The paper is in the library. Calling it dismissed would describe a queue
        # the corpus no longer matches; removing the paper is DELETE /papers/{id}.
        raise HTTPException(
            status_code=409,
            detail="This candidate was already accepted; delete the paper to remove it.",
        )
    return _item_out(_set_status(state, item_id, DISMISSED), None)


_STATUSES = (PENDING, ACCEPTED, DISMISSED)


def _load_item(state: AppState, item_id: str) -> DigestItem:
    with state.session_factory() as session:
        item = session.get(DigestItem, item_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Digest item not found")
        return item


def _claim_for_accept(state: AppState, item_id: str) -> bool:
    """Compare-and-set the row to accepted. True only for the caller that moved it."""
    with state.session_factory() as session:
        result = session.execute(
            update(DigestItem)
            .where(DigestItem.id == item_id, DigestItem.status != ACCEPTED)
            .values(status=ACCEPTED)
        )
        session.commit()
        return result.rowcount == 1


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
