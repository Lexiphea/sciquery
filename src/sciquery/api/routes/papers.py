from __future__ import annotations

import logging
from typing import Annotated, Literal, cast

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, Response
from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from sciquery.api.container import AppState
from sciquery.api.notes import unindex_notes
from sciquery.api.routes.deps import get_state
from sciquery.api.similar import find_similar_papers
from sciquery.identifiers import normalize_arxiv, normalize_doi
from sciquery.ingestion.enrich import enrich_metadata
from sciquery.ingestion.pipeline import rebuild_ingestion_indexes
from sciquery.ingestion.store import (
    _apply_identifiers,
    _apply_metadata,
    _record_source,
    _record_source_version,
)
from sciquery.models import (
    Chunk,
    Citation,
    Conversation,
    ConversationMessage,
    Highlight,
    Note,
    Paper,
    PaperVersion,
    ParserRun,
    SourceRecord,
)
from sciquery.parsing.references import extract_arxiv_id
from sciquery.schemas import (
    ChunkOut,
    PaperMetadata,
    PaperOut,
    PaperUpdate,
    ReadingStatus,
    SimilarPaperOut,
)

router = APIRouter(prefix="/papers", tags=["papers"])
StateDep = Annotated[AppState, Depends(get_state)]
logger = logging.getLogger(__name__)

# Detail views list a paper's near neighbourhood, not its whole history; cap the
# rows so a heavily cited paper cannot return an unbounded payload.
CITATION_LIST_CAP = 200

# Enough of a chunk to recognise it in an outline without shipping the body.
CHUNK_PREVIEW_CHARS = 240

# Reader-owned PATCH fields. They are not source metadata, so they must stay out
# of the ``protected_fields`` set that tells enrichment which values a user
# edited by hand.
READING_FIELDS = frozenset({"reading_status", "last_page"})


@router.get("", response_model=list[PaperOut])
def list_papers(
    *,
    query: str | None = None,
    source: str | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    reading_status: ReadingStatus | None = None,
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
    if reading_status is not None:
        statement = statement.where(Paper.reading_status == reading_status)

    with state.session_factory() as session:
        return [_paper_out(paper) for paper in session.scalars(statement).all()]


@router.get("/{paper_id}", response_model=PaperOut)
def get_paper(paper_id: str, state: StateDep) -> PaperOut:
    with state.session_factory() as session:
        paper = session.get(Paper, paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail="Paper not found")
        return _paper_out(paper, _cited_by_count(session, paper_id))


@router.patch("/{paper_id}", response_model=PaperOut)
def update_paper(paper_id: str, update: PaperUpdate, state: StateDep) -> PaperOut:
    fields = update.model_fields_set
    if not fields:
        raise HTTPException(status_code=422, detail="No paper details were provided")
    if "title" in fields and (update.title is None or not update.title.strip()):
        raise HTTPException(status_code=422, detail="Paper title cannot be blank")
    with state.session_factory() as session:
        paper = session.get(Paper, paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail="Paper not found")
        doi_changed = False
        arxiv_id_changed = False
        if "title" in fields and update.title is not None:
            paper.title = update.title.strip()
        if "authors" in fields:
            paper.authors = [author.strip() for author in (update.authors or []) if author.strip()]
        if "year" in fields:
            paper.year = update.year
        if "venue" in fields:
            paper.venue = update.venue.strip() if update.venue and update.venue.strip() else None
        if "doi" in fields:
            doi = update.doi.strip() if update.doi and update.doi.strip() else None
            doi_key = normalize_doi(doi) if doi else None
            if doi_key is not None:
                conflict = session.scalar(
                    select(Paper.paper_id).where(
                        Paper.doi_key == doi_key,
                        Paper.paper_id != paper_id,
                    )
                )
                if conflict is not None:
                    raise HTTPException(
                        status_code=409,
                        detail="DOI is already assigned to another paper",
                    )
            doi_changed = doi_key is not None and doi_key != paper.doi_key
            paper.doi = doi if doi_key is not None else None
            paper.doi_key = doi_key
        if "arxiv_id" in fields:
            arxiv_id = (
                update.arxiv_id.strip() if update.arxiv_id and update.arxiv_id.strip() else None
            )
            arxiv_id_key = normalize_arxiv(arxiv_id) if arxiv_id else None
            if arxiv_id_key is not None:
                conflict = session.scalar(
                    select(Paper.paper_id).where(
                        Paper.arxiv_id_key == arxiv_id_key,
                        Paper.paper_id != paper_id,
                    )
                )
                if conflict is not None:
                    raise HTTPException(
                        status_code=409,
                        detail="arXiv ID is already assigned to another paper",
                    )
            arxiv_id_changed = arxiv_id_key is not None and arxiv_id_key != paper.arxiv_id_key
            paper.arxiv_id = arxiv_id if arxiv_id_key is not None else None
            paper.arxiv_id_key = arxiv_id_key
        if update.reading_status is not None:
            paper.reading_status = update.reading_status
        if "last_page" in fields:
            paper.last_page = update.last_page
        session.commit()
        session.refresh(paper)
        if state.active_graph is not None:
            state.active_graph.add_paper_node(
                paper_id,
                title=paper.title,
                year=paper.year,
                venue=paper.venue,
                doi=paper.doi,
            )
        patched = _paper_out(paper, _cited_by_count(session, paper_id))
        current = _paper_metadata(paper)

    # The flag gates automatic enrichment (upload and this PATCH); the explicit
    # POST /papers/{id}/enrich always runs.
    if not state.settings.enrich_metadata_on_upload or not (doi_changed or arxiv_id_changed):
        return patched
    if doi_changed and not arxiv_id_changed:
        current = current.model_copy(update={"arxiv_id": None})
    # The patch is already committed, so nothing below may fail the request.
    try:
        metadata = enrich_metadata(
            current,
            state.adapter_for,
            protected_fields=fields - READING_FIELDS,
        )
        if metadata is None:
            logger.warning("Metadata enrichment failed after updating paper %s", paper_id)
            return patched
        return _apply_enrichment(state, paper_id, metadata)
    except Exception:
        logger.exception("Applying enrichment after updating paper %s failed", paper_id)
        return patched


@router.post("/{paper_id}/enrich", response_model=PaperOut)
def enrich_paper(paper_id: str, state: StateDep) -> PaperOut:
    # The lookup runs between two short sessions so no connection is held open
    # across the network round-trip.
    with state.session_factory() as session:
        paper = session.get(Paper, paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail="Paper not found")
        if not paper.arxiv_id and not paper.doi and not (paper.title and paper.title.strip()):
            raise HTTPException(
                status_code=422,
                detail="Paper needs an arXiv ID, DOI, or title before it can be enriched",
            )
        current = _paper_metadata(paper)

    metadata = enrich_metadata(current, state.adapter_for)
    if metadata is None:
        raise HTTPException(
            status_code=502,
            detail="No metadata could be fetched for this paper",
        )
    return _apply_enrichment(state, paper_id, metadata)


def _apply_enrichment(
    state: AppState,
    paper_id: str,
    metadata: PaperMetadata,
) -> PaperOut:
    with state.session_factory() as session:
        paper = session.get(Paper, paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail="Paper not found")
        _raise_identifier_conflict(session, paper_id, metadata)
        title_before = paper.title
        _apply_metadata(paper, metadata)
        _apply_identifiers(paper, metadata, None)
        _record_source_version(paper, metadata)
        _record_source(session, paper, metadata)
        try:
            session.commit()
        except IntegrityError:
            session.rollback()
            _raise_identifier_conflict(session, paper_id, metadata)
            raise
        session.refresh(paper)
        if title_before != paper.title and state.active_graph is not None:
            state.active_graph.add_paper_node(
                paper_id,
                title=paper.title,
                year=paper.year,
                venue=paper.venue,
                doi=paper.doi,
            )
        return _paper_out(paper, _cited_by_count(session, paper_id))


@router.delete("/{paper_id}", status_code=204, response_class=Response)
def delete_paper(paper_id: str, state: StateDep) -> Response:
    with state.session_factory() as session:
        paper = session.get(Paper, paper_id)
        if paper is None:
            return Response(status_code=204)
        pdf_hash = paper.pdf_hash
        # Every conversation whose scope named this paper goes with it. A
        # comparison carries its scope in ``paper_ids``, and it was validated
        # against all of them: dropping the deleted one would leave it comparing
        # fewer papers than the reader asked for, and an emptied roster reads
        # downstream as corpus scope. Both forms are matched in Python -- the
        # roster is a JSON column, and this runs once per deletion.
        doomed_conversation_ids = [
            conversation_id
            for conversation_id, scope_paper_id, scope_paper_ids in session.execute(
                select(Conversation.id, Conversation.paper_id, Conversation.paper_ids)
            )
            if scope_paper_id == paper_id or paper_id in (scope_paper_ids or ())
        ]
        session.execute(
            delete(ConversationMessage).where(
                ConversationMessage.conversation_id.in_(doomed_conversation_ids)
            )
        )
        session.execute(delete(Conversation).where(Conversation.id.in_(doomed_conversation_ids)))
        # Reader-owned annotations (F13/F14). Notes go before highlights: a note
        # may reference one. Their ids are kept so the notes namespace can be
        # cleaned up after the transaction commits.
        note_ids = list(session.scalars(select(Note.id).where(Note.paper_id == paper_id)))
        session.execute(delete(Note).where(Note.paper_id == paper_id))
        session.execute(delete(Highlight).where(Highlight.paper_id == paper_id))
        session.execute(delete(PaperVersion).where(PaperVersion.paper_id == paper_id))
        session.execute(delete(SourceRecord).where(SourceRecord.paper_id == paper_id))
        session.execute(delete(ParserRun).where(ParserRun.paper_id == paper_id))
        session.execute(delete(Chunk).where(Chunk.paper_id == paper_id))
        session.execute(delete(Citation).where(Citation.citing_paper_id == paper_id))
        session.execute(
            update(Citation).where(Citation.cited_paper_id == paper_id).values(cited_paper_id=None)
        )
        session.delete(paper)
        session.flush()
        pdf_still_used = bool(
            pdf_hash
            and session.scalar(
                select(func.count()).select_from(Paper).where(Paper.pdf_hash == pdf_hash)
            )
        )
        session.commit()

    unindex_notes(state, note_ids)
    try:
        if pdf_hash and not pdf_still_used:
            state.blob_store.path_for(pdf_hash).unlink(missing_ok=True)
    except Exception:
        logger.exception("Paper %s was deleted, but its PDF cleanup failed", paper_id)
    try:
        rebuild_ingestion_indexes(state)
    except Exception:
        logger.exception("Paper %s was deleted, but its index rebuild failed", paper_id)
    try:
        state.rebuild_graph()
    except Exception:
        logger.exception("Paper %s was deleted, but its graph rebuild failed", paper_id)
    return Response(status_code=204)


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
def get_chunks(paper_id: str, *, full: bool = False, state: StateDep) -> list[ChunkOut]:
    """This paper's chunks in reading order -- the backbone of the section outline.

    Previews only by default; ``?full=true`` adds each chunk's full text. Papers
    run to a few dozen chunks, so the list is returned whole.
    """
    _require_paper(state, paper_id)
    with state.session_factory() as session:
        chunks = session.scalars(
            select(Chunk)
            .where(Chunk.paper_id == paper_id)
            .order_by(Chunk.chunk_index, Chunk.chunk_id)
        ).all()
        return [_chunk_out(chunk, full=full) for chunk in chunks]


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


@router.get("/{paper_id}/similar", response_model=list[SimilarPaperOut])
def get_similar_papers(
    paper_id: str,
    *,
    limit: Annotated[int, Query(ge=1, le=50)] = 8,
    state: StateDep,
) -> list[SimilarPaperOut]:
    """Papers related to ``paper_id`` by vector similarity or graph adjacency."""
    return find_similar_papers(state, paper_id, limit)


def _require_paper(state: AppState, paper_id: str) -> None:
    with state.session_factory() as session:
        if session.get(Paper, paper_id) is None:
            raise HTTPException(status_code=404, detail="Paper not found")


def _paper_out(paper: Paper, cited_by_count: int | None = None) -> PaperOut:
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
        source_url=paper.source_url,
        pdf_url=paper.pdf_url,
        field_of_study=paper.field_of_study,
        external_ids=paper.external_ids or {},
        keywords=paper.keywords or [],
        version=paper.version,
        content_hash=paper.content_hash,
        license=paper.license,
        arxiv_version=paper.arxiv_version,
        version_history=paper.version_history or [],
        cited_by_count=cited_by_count,
        reading_status=cast(ReadingStatus, paper.reading_status or "unread"),
        last_page=paper.last_page,
    )


def _cited_by_count(session: Session, paper_id: str) -> int | None:
    """Provider-reported citation count from this paper's newest source payload.

    Enrichment already stores the complete provider response on ``SourceRecord``
    (OpenAlex reports ``cited_by_count``), so the count is read back on demand
    rather than denormalised onto ``Paper``.
    """
    payloads = session.scalars(
        select(SourceRecord.raw_payload)
        .where(SourceRecord.paper_id == paper_id)
        .order_by(SourceRecord.fetched_at.desc())
        .limit(10)
    ).all()
    for payload in payloads:
        count = payload.get("cited_by_count") if isinstance(payload, dict) else None
        if isinstance(count, int):
            return count
    return None


def _paper_metadata(paper: Paper) -> PaperMetadata:
    return PaperMetadata(
        title=paper.title or paper.paper_id,
        abstract=paper.abstract,
        authors=paper.authors or [],
        venue=paper.venue,
        year=paper.year,
        doi=paper.doi,
        arxiv_id=paper.arxiv_id,
        source=paper.source,
        source_url=paper.source_url,
        pdf_url=paper.pdf_url,
        external_ids=paper.external_ids or {},
        keywords=paper.keywords or [],
        arxiv_version=paper.arxiv_version,
        license=paper.license,
        source_updated_at=paper.source_updated_at,
    )


def _raise_identifier_conflict(
    session: Session,
    paper_id: str,
    metadata: PaperMetadata,
) -> None:
    identifiers = (
        ("DOI", Paper.doi_key, normalize_doi(metadata.doi) if metadata.doi else None),
        (
            "arXiv ID",
            Paper.arxiv_id_key,
            normalize_arxiv(metadata.arxiv_id) if metadata.arxiv_id else None,
        ),
    )
    for label, column, key in identifiers:
        if key is None:
            continue
        conflict = session.scalar(
            select(Paper.paper_id).where(column == key, Paper.paper_id != paper_id)
        )
        if conflict is not None:
            raise HTTPException(
                status_code=409,
                detail=f"Fetched {label} is already assigned to another paper",
            )


def _chunk_out(chunk: Chunk, *, full: bool = False) -> ChunkOut:
    return ChunkOut(
        chunk_id=chunk.chunk_id,
        paper_id=chunk.paper_id,
        section_name=chunk.section_name,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        chunk_index=chunk.chunk_index,
        preview=_chunk_preview(chunk.text),
        text=chunk.text if full else None,
        token_count=chunk.token_count,
    )


def _chunk_preview(text: str) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= CHUNK_PREVIEW_CHARS:
        return collapsed
    return collapsed[:CHUNK_PREVIEW_CHARS].rstrip() + "…"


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
        "arxiv_id": _citation_arxiv_id(citation),
        "venue": citation.venue,
        "citation_marker": citation.citation_marker,
        "context_sentence": citation.context_sentence,
        "context_paragraph": citation.context_paragraph,
        "section_name": citation.section_name,
        "intent": citation.intent,
        "resolution_method": citation.resolution_method,
        "resolution_confidence": citation.resolution_confidence,
    }


# A ``Citation`` row has no arXiv column -- ingestion stores the DOI and the raw
# reference text and nothing else -- so the arXiv id of an *unresolved* reference
# has to be recovered from what is there. Same recovery corpus expansion does
# (``discover_expansion_candidates``), plus the arXiv DOI form, which the shared
# text extractor skips because its bare-id guard rejects DOI substrings. Returns
# None whenever there is nothing solid; a guess here becomes a broken "add from
# arXiv" button in the graph panel.
_ARXIV_DOI_PREFIX = "10.48550/arxiv."


def _citation_arxiv_id(citation: Citation) -> str | None:
    doi = (citation.doi or "").strip().casefold()
    if doi.startswith(_ARXIV_DOI_PREFIX):
        return normalize_arxiv(doi.removeprefix(_ARXIV_DOI_PREFIX))
    return extract_arxiv_id(citation.raw_reference or "")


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
