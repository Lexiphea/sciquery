from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from sciquery.api.container import AppState
from sciquery.api.routes.deps import get_state
from sciquery.models import Chunk, Citation, Paper
from sciquery.schemas import ChunkOut, PaperOut

router = APIRouter(prefix="/papers", tags=["papers"])
StateDep = Annotated[AppState, Depends(get_state)]

# Detail views list a paper's near neighbourhood, not its whole history; cap the
# rows so a heavily cited paper cannot return an unbounded payload.
CITATION_LIST_CAP = 200


@router.get("", response_model=list[PaperOut])
def list_papers(
    *,
    query: str | None = None,
    source: str | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    sort_by: Literal["added", "title", "published"] = "published",
    direction: Literal["asc", "desc"] = "desc",
    limit: Annotated[int, Query(ge=1, le=200)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    state: StateDep,
) -> list[PaperOut]:
    sort_columns = {
        "added": Paper.created_at,
        "title": func.lower(Paper.title),
        "published": Paper.year,
    }
    sort_column = sort_columns[sort_by]
    primary_order = (sort_column.asc() if direction == "asc" else sort_column.desc()).nullslast()
    statement = (
        select(Paper)
        .order_by(primary_order, func.lower(Paper.title).asc().nullslast(), Paper.paper_id)
        .limit(limit)
        .offset(offset)
    )
    if query:
        needle = f"%{query}%"
        statement = statement.where(or_(Paper.title.ilike(needle), Paper.abstract.ilike(needle)))
    if source:
        statement = statement.where(Paper.source == source)
    if year_min is not None:
        statement = statement.where(Paper.year >= year_min)
    if year_max is not None:
        statement = statement.where(Paper.year <= year_max)

    with state.session_factory() as session:
        return [_paper_out(paper) for paper in session.scalars(statement).all()]


@router.get("/{paper_id}", response_model=PaperOut)
def get_paper(paper_id: str, state: StateDep) -> PaperOut:
    with state.session_factory() as session:
        paper = session.get(Paper, paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail="Paper not found")
        return _paper_out(paper)


@router.get("/{paper_id}/pdf")
def get_paper_pdf(paper_id: str, state: StateDep) -> FileResponse:
    with state.session_factory() as session:
        paper = session.get(Paper, paper_id)
        pdf_hash = paper.pdf_hash if paper is not None else None
    try:
        if pdf_hash is None or not state.blob_store.exists(pdf_hash):
            raise HTTPException(status_code=404, detail="Paper PDF not found")
        pdf_path = state.blob_store.path_for(pdf_hash)
    except ValueError:
        raise HTTPException(status_code=404, detail="Paper PDF not found") from None
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        headers={"Content-Disposition": "inline"},
    )


@router.get("/{paper_id}/chunks", response_model=list[ChunkOut])
def get_chunks(paper_id: str, state: StateDep) -> list[ChunkOut]:
    _require_paper(state, paper_id)
    with state.session_factory() as session:
        chunks = session.scalars(
            select(Chunk).where(Chunk.paper_id == paper_id).order_by(Chunk.chunk_index)
        ).all()
        return [_chunk_out(chunk) for chunk in chunks]


@router.get("/{paper_id}/citations")
def get_citations(paper_id: str, state: StateDep) -> list[dict[str, object]]:
    """Outgoing references: the works ``paper_id`` cites.

    Each row carries the parsed reference, its resolution status/method, and the
    sentence in this paper that cites it. When a reference resolved to a corpus
    paper, ``cited_title`` is joined in and ``cited_paper_id`` links to it.
    """
    _require_paper(state, paper_id)
    with state.session_factory() as session:
        citations = session.scalars(
            select(Citation)
            .where(Citation.citing_paper_id == paper_id)
            .order_by(Citation.created_at, Citation.citation_id)
            .limit(CITATION_LIST_CAP)
        ).all()
        titles = _title_lookup(session, [c.cited_paper_id for c in citations])
        return [
            _outgoing_citation(c, titles.get(c.cited_paper_id) if c.cited_paper_id else None)
            for c in citations
        ]


@router.get("/{paper_id}/cited-by")
def get_cited_by(paper_id: str, state: StateDep) -> list[dict[str, object]]:
    """Incoming citations: the corpus papers that cite ``paper_id``.

    Each row carries the citing paper's title and the sentence in that paper
    that cites this one -- the citing context that makes the relationship legible.
    """
    _require_paper(state, paper_id)
    with state.session_factory() as session:
        citations = session.scalars(
            select(Citation)
            .where(Citation.cited_paper_id == paper_id)
            .order_by(Citation.created_at, Citation.citation_id)
            .limit(CITATION_LIST_CAP)
        ).all()
        titles = _title_lookup(session, [c.citing_paper_id for c in citations])
        return [_incoming_citation(c, titles.get(c.citing_paper_id)) for c in citations]


@router.get("/{paper_id}/neighbors")
def get_neighbors(
    paper_id: str,
    *,
    depth: Annotated[int, Query(ge=1, le=5)] = 1,
    edge_types: str | None = None,
    state: StateDep,
) -> list[dict[str, object]]:
    _require_paper(state, paper_id)
    graph = state.active_graph
    if graph is None:
        return []

    edge_type_list = (
        [item.strip() for item in edge_types.split(",") if item.strip()] if edge_types else None
    )
    neighbors = graph.neighbors(paper_id, edge_types=edge_type_list, depth=depth)
    return [
        {
            "paper_id": neighbor,
            "metadata": state.metadata_lookup(neighbor),
        }
        for neighbor in neighbors
    ]


def _require_paper(state: AppState, paper_id: str) -> None:
    with state.session_factory() as session:
        if session.get(Paper, paper_id) is None:
            raise HTTPException(status_code=404, detail="Paper not found")


def _paper_out(paper: Paper) -> PaperOut:
    return PaperOut(
        paper_id=paper.paper_id,
        title=paper.title,
        abstract=paper.abstract,
        authors=paper.authors or [],
        venue=paper.venue,
        year=paper.year,
        doi=paper.doi,
        arxiv_id=paper.arxiv_id,
        source=paper.source,
        field_of_study=paper.field_of_study,
        external_ids=paper.external_ids or {},
        keywords=paper.keywords or [],
        version=paper.version,
        content_hash=paper.content_hash,
    )


def _chunk_out(chunk: Chunk) -> ChunkOut:
    return ChunkOut(
        chunk_id=chunk.chunk_id,
        paper_id=chunk.paper_id,
        section_name=chunk.section_name,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        chunk_index=chunk.chunk_index,
        text=chunk.text,
        token_count=chunk.token_count,
    )


def _title_lookup(session: Session, paper_ids: list[str | None]) -> dict[str, str | None]:
    """Map the resolved ``paper_ids`` to their titles in a single query."""
    ids = {paper_id for paper_id in paper_ids if paper_id}
    if not ids:
        return {}
    rows = session.execute(select(Paper.paper_id, Paper.title).where(Paper.paper_id.in_(ids))).all()
    return {paper_id: title for paper_id, title in rows}


def _outgoing_citation(citation: Citation, cited_title: str | None) -> dict[str, object]:
    return {
        "citation_id": citation.citation_id,
        "citing_paper_id": citation.citing_paper_id,
        "cited_paper_id": citation.cited_paper_id,
        "cited_title": cited_title,
        "raw_reference": citation.raw_reference,
        "normalized_title": citation.normalized_title,
        "year": citation.year,
        "doi": citation.doi,
        "venue": citation.venue,
        "citation_marker": citation.citation_marker,
        "context_sentence": citation.context_sentence,
        "context_paragraph": citation.context_paragraph,
        "section_name": citation.section_name,
        "intent": citation.intent,
        "resolution_method": citation.resolution_method,
        "resolution_confidence": citation.resolution_confidence,
    }


def _incoming_citation(citation: Citation, citing_title: str | None) -> dict[str, object]:
    return {
        "citation_id": citation.citation_id,
        "citing_paper_id": citation.citing_paper_id,
        "citing_title": citing_title,
        "cited_paper_id": citation.cited_paper_id,
        "raw_reference": citation.raw_reference,
        "citation_marker": citation.citation_marker,
        "context_sentence": citation.context_sentence,
        "context_paragraph": citation.context_paragraph,
        "section_name": citation.section_name,
        "intent": citation.intent,
        "resolution_method": citation.resolution_method,
        "resolution_confidence": citation.resolution_confidence,
        "year": citation.year,
        "doi": citation.doi,
        "venue": citation.venue,
    }
