from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import or_, select

from sciquery.api.container import AppState
from sciquery.api.routes.deps import get_state
from sciquery.models import Chunk, Citation, Paper
from sciquery.schemas import ChunkOut, CitationOut, PaperOut

router = APIRouter(prefix="/papers", tags=["papers"])
StateDep = Annotated[AppState, Depends(get_state)]


@router.get("", response_model=list[PaperOut])
def list_papers(
    *,
    query: str | None = None,
    source: str | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    state: StateDep,
) -> list[PaperOut]:
    statement = select(Paper).order_by(Paper.year.desc().nullslast(), Paper.title).limit(limit)
    statement = statement.offset(offset)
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


@router.get("/{paper_id}/chunks", response_model=list[ChunkOut])
def get_chunks(paper_id: str, state: StateDep) -> list[ChunkOut]:
    _require_paper(state, paper_id)
    with state.session_factory() as session:
        chunks = session.scalars(
            select(Chunk).where(Chunk.paper_id == paper_id).order_by(Chunk.chunk_index)
        ).all()
        return [_chunk_out(chunk) for chunk in chunks]


@router.get("/{paper_id}/citations", response_model=list[CitationOut])
def get_citations(paper_id: str, state: StateDep) -> list[CitationOut]:
    _require_paper(state, paper_id)
    with state.session_factory() as session:
        citations = session.scalars(
            select(Citation)
            .where(Citation.citing_paper_id == paper_id)
            .order_by(Citation.created_at, Citation.citation_id)
        ).all()
        return [_citation_out(citation) for citation in citations]


@router.get("/{paper_id}/cited-by", response_model=list[CitationOut])
def get_cited_by(paper_id: str, state: StateDep) -> list[CitationOut]:
    _require_paper(state, paper_id)
    with state.session_factory() as session:
        citations = session.scalars(
            select(Citation)
            .where(Citation.cited_paper_id == paper_id)
            .order_by(Citation.created_at, Citation.citation_id)
        ).all()
        return [_citation_out(citation) for citation in citations]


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


def _citation_out(citation: Citation) -> CitationOut:
    return CitationOut(
        citation_id=citation.citation_id,
        citing_paper_id=citation.citing_paper_id,
        cited_paper_id=citation.cited_paper_id,
        raw_reference=citation.raw_reference,
        normalized_title=citation.normalized_title,
        year=citation.year,
        doi=citation.doi,
        venue=citation.venue,
        citation_marker=citation.citation_marker,
        context_sentence=citation.context_sentence,
        section_name=citation.section_name,
        intent=citation.intent,
        resolution_confidence=citation.resolution_confidence,
    )
