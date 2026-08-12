from __future__ import annotations

import base64
import logging
import secrets
from pathlib import Path
from typing import Annotated

import fitz
from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field

from sciquery.api.container import AppState
from sciquery.api.notes import NoteHit, search_notes
from sciquery.api.routes.deps import get_state
from sciquery.api.similar import find_similar_papers
from sciquery.models import Conversation, Paper
from sciquery.retrieval.base import RetrievalMode, RetrievedItem, policy_for
from sciquery.synthesis.chat import deduplicate_corpus_results
from sciquery.synthesis.paper_text import find_section_run, load_section_runs, render_outline

router = APIRouter(prefix="/internal/chat-tools", tags=["internal-chat-tools"])
StateDep = Annotated[AppState, Depends(get_state)]
InternalToken = Annotated[str | None, Header(alias="X-Internal-Token")]
ChatWorkerId = Annotated[str | None, Header(alias="X-Chat-Worker-Id")]
logger = logging.getLogger(__name__)
SIMILAR_PAPERS_LIMIT = 8
READ_SECTION_MAX_CHARS = 40_000
# pi forwards extension-tool images to the provider untouched, so the clamp has
# to happen here: a page wider than this, or a payload past the request budget,
# is re-rendered smaller rather than rejected downstream.
VIEW_PAGE_MAX_DIMENSION = 2000
VIEW_PAGE_MAX_BASE64_BYTES = 4_500_000
VIEW_PAGE_RENDER_SCALE = 2.0

# An out-of-scope call is answered, not refused: the pi extension turns a non-2xx
# into a thrown tool error, so a 403 would cost the reader the turn over a
# recoverable mistake. An empty result with a reason is something the model can
# act on -- and it carries no passage the answer could cite.
_OUT_OF_SCOPE_PAPER = (
    "That paper is outside this comparison's scope. Only the papers named in the "
    "comparison can be searched."
)
_OUT_OF_SCOPE_CORPUS = (
    "search_corpus is out of scope in a comparison. Use search_paper on each of the "
    "papers named in the comparison instead."
)


class SearchPaperRequest(BaseModel):
    paper_id: str
    query: str
    top_k: int = Field(default=6, ge=1, le=100)


class SearchCorpusRequest(BaseModel):
    query: str
    top_k: int = Field(default=10, ge=1, le=100)


class SimilarPapersRequest(BaseModel):
    paper_id: str


class SearchMyNotesRequest(BaseModel):
    query: str
    top_k: int = Field(default=6, ge=1, le=50)


class ReadSectionRequest(BaseModel):
    paper_id: str
    section_index: int | None = None
    section_name: str | None = None


class ViewPageRequest(BaseModel):
    paper_id: str
    # Unvalidated on purpose: a page out of range is answered with a note like
    # every other recoverable mistake, never a 422 the extension would throw on.
    page: int


@router.post("/search-paper")
def search_paper(
    request: SearchPaperRequest,
    state: StateDep,
    internal_token: InternalToken = None,
    chat_worker_id: ChatWorkerId = None,
) -> dict[str, object]:
    _require_internal_token(state, internal_token)
    roster = _comparison_roster(state, chat_worker_id)
    if roster is not None and request.paper_id not in roster:
        return {"passages": [], "note": _OUT_OF_SCOPE_PAPER}
    metadata = _require_metadata(state, request.paper_id)
    results = state.retriever.retrieve(
        request.query,
        mode=RetrievalMode.ablation_no_graph,
        top_k=request.top_k,
        filters={"paper_id": request.paper_id},
        policy=policy_for("fast"),
        include_citation_contexts=False,
    )
    passages = [
        _passage_source(result, metadata) for result in results if result.chunk_id is not None
    ]
    passages = state.chat_source_registry.register_active(passages, worker_id=chat_worker_id)
    return {"passages": passages}


@router.post("/search-corpus")
def search_corpus(
    request: SearchCorpusRequest,
    state: StateDep,
    internal_token: InternalToken = None,
    chat_worker_id: ChatWorkerId = None,
) -> dict[str, object]:
    _require_internal_token(state, internal_token)
    if _comparison_roster(state, chat_worker_id) is not None:
        return {"papers": [], "note": _OUT_OF_SCOPE_CORPUS}
    results = state.retriever.retrieve(
        request.query,
        mode=RetrievalMode.hybrid,
        top_k=min(request.top_k, 5),
        policy=policy_for("fast"),
    )
    corpus_results = deduplicate_corpus_results(results)
    metadata = state.metadata_batch_lookup([result.paper_id for result in corpus_results])
    papers = [
        _passage_source(result, metadata.get(result.paper_id, {})) for result in corpus_results
    ]
    papers = state.chat_source_registry.register_active(papers, worker_id=chat_worker_id)
    return {"papers": papers}


@router.post("/similar-papers")
def similar_papers(
    request: SimilarPapersRequest,
    state: StateDep,
    internal_token: InternalToken = None,
    chat_worker_id: ChatWorkerId = None,
) -> dict[str, object]:
    _require_internal_token(state, internal_token)
    # Not roster-gated, unlike search_paper/search_corpus: this returns titles and
    # relations, never passage text, so it cannot put out-of-scope evidence behind
    # a claim -- and "what else is like this" is a corpus question even mid-comparison.
    # The harness contract names the fused score ``similarity`` and carries no venue.
    papers: list[dict[str, object]] = [
        {
            "paper_id": item.paper_id,
            "similarity": item.score,
            "relation": item.relation,
            "title": item.title,
            "authors": item.authors,
            "year": item.year,
        }
        for item in find_similar_papers(state, request.paper_id, SIMILAR_PAPERS_LIMIT)
    ]
    return {"papers": state.chat_source_registry.register_active(papers, worker_id=chat_worker_id)}


@router.post("/search-notes")
def search_my_notes(
    request: SearchMyNotesRequest,
    state: StateDep,
    internal_token: InternalToken = None,
    chat_worker_id: ChatWorkerId = None,
) -> dict[str, object]:
    """The reader's own notes, from the namespace only chat can reach.

    Registered in the same [S#] registry as passages and papers, so a cited note
    resolves like any other source -- carrying ``source_type: "note"`` rather than
    a fabricated ``chunk_id``, because a note is not a passage of a paper.
    """
    _require_internal_token(state, internal_token)
    notes = [_note_source(hit) for hit in search_notes(state, request.query, request.top_k)]
    return {"notes": state.chat_source_registry.register_active(notes, worker_id=chat_worker_id)}


@router.post("/read-section")
def read_section(
    request: ReadSectionRequest,
    state: StateDep,
    internal_token: InternalToken = None,
    chat_worker_id: ChatWorkerId = None,
) -> dict[str, object]:
    """One section of a paper, verbatim and overlap-stripped.

    Deliberately registers no source: this is the same text the first turn
    inlines, and a section is far too long to stand behind an [S#] the reader
    would click. ``search_paper`` remains the way to earn a citable passage.
    """
    _require_internal_token(state, internal_token)
    roster = _comparison_roster(state, chat_worker_id)
    if roster is not None and request.paper_id not in roster:
        return {"text": "", "note": _OUT_OF_SCOPE_PAPER}
    _require_metadata(state, request.paper_id)
    runs = load_section_runs(state.session_factory, request.paper_id)
    if not runs:
        return {"text": "", "note": "No parsed text is stored for this paper."}
    run = find_section_run(runs, index=request.section_index, name=request.section_name)
    if run is None:
        return {
            "text": "",
            "note": f"No such section. This paper's sections are:\n{render_outline(runs)}",
        }
    notes: list[str] = []
    if request.section_index is not None and request.section_name:
        if " ".join(request.section_name.split()).casefold() != run.name.casefold():
            notes.append(
                f"section_index and section_name disagree; section_index won, so this is "
                f"“{run.name}” and not “{request.section_name}”."
            )
    text = run.text
    if len(text) > READ_SECTION_MAX_CHARS:
        text = text[:READ_SECTION_MAX_CHARS].rsplit(" ", 1)[0]
        notes.append(
            f"Truncated to the first {len(text)} characters of {run.char_count}; "
            "use search_paper to reach the rest."
        )
    result: dict[str, object] = {
        "section_index": run.index,
        "section_name": run.name,
        "page_start": run.page_start,
        "page_end": run.page_end,
        "text": text,
    }
    return {**result, "note": " ".join(notes)} if notes else result


@router.post("/view-page")
def view_page(
    request: ViewPageRequest,
    state: StateDep,
    internal_token: InternalToken = None,
    chat_worker_id: ChatWorkerId = None,
) -> dict[str, object]:
    """A rendered page image, for questions the extracted text cannot answer.

    Every failure -- no PDF, an unknown paper, a page past the end, a PDF that
    will not open -- comes back 200 with a ``note``, the same way an out-of-scope
    search does: the pi extension throws on a non-2xx, so a 4xx would cost the
    reader the turn over a mistake the model could simply correct.
    """
    _require_internal_token(state, internal_token)
    roster = _comparison_roster(state, chat_worker_id)
    if roster is not None and request.paper_id not in roster:
        return {"page": request.page, "note": _OUT_OF_SCOPE_PAPER}
    if request.page < 1:
        return {"page": request.page, "note": "Pages are numbered from 1."}
    with state.session_factory() as session:
        paper = session.get(Paper, request.paper_id)
        pdf_hash = paper.pdf_hash if paper is not None else None
    if paper is None:
        return {"page": request.page, "note": "No paper in the library has that paper_id."}
    try:
        if pdf_hash is None or not state.blob_store.exists(pdf_hash):
            raise ValueError
        pdf_path = state.blob_store.path_for(pdf_hash)
    except ValueError:
        return {"page": request.page, "note": "No PDF is stored for this paper."}
    return _render_page(pdf_path, request.page)


def _render_page(pdf_path: Path, page_number: int) -> dict[str, object]:
    try:
        return _render_page_unguarded(pdf_path, page_number)
    except Exception:  # noqa: BLE001 - a corrupt or encrypted PDF is a note, not a 500
        logger.exception("Rendering page %s of %s failed", page_number, pdf_path.name)
        return {"page": page_number, "note": "This PDF could not be opened or rendered."}


def _render_page_unguarded(pdf_path: Path, page_number: int) -> dict[str, object]:
    """Render one page small enough to survive the trip to the model.

    Over budget, JPEG comes before downscaling: the pages worth looking at are
    the scanned and photographic ones, and those cost far more as PNG pixels
    than as JPEG quality -- shrinking them is what would lose the detail the
    reader asked about.
    """
    with fitz.open(pdf_path) as document:
        page_count = document.page_count
        if page_number > page_count:
            return {
                "page": page_number,
                "page_count": page_count,
                "note": f"This PDF has {page_count} pages, so page {page_number} does not exist.",
            }
        page = document[page_number - 1]
        longest = max(page.rect.width, page.rect.height, 1.0)
        scale = min(VIEW_PAGE_RENDER_SCALE, VIEW_PAGE_MAX_DIMENSION / longest)
        for _ in range(4):
            pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
            for mime_type, encoder in (("image/png", "png"), ("image/jpeg", "jpeg")):
                encoded = base64.b64encode(pixmap.tobytes(encoder, jpg_quality=85)).decode("ascii")
                if len(encoded) <= VIEW_PAGE_MAX_BASE64_BYTES:
                    return {
                        "page": page_number,
                        "page_count": page_count,
                        "image_base64": encoded,
                        "mime_type": mime_type,
                    }
                del encoded
            del pixmap
            scale *= 0.6
    return {
        "page": page_number,
        "page_count": page_count,
        "note": "This page is too large to render as an image.",
    }


def _note_source(hit: NoteHit) -> dict[str, object]:
    return {
        "source_type": "note",
        "note_id": hit.note_id,
        "paper_id": hit.paper_id,
        "title": hit.title,
        "text": hit.text,
        "score": hit.score,
    }


def _passage_source(result: RetrievedItem, metadata: dict[str, object]) -> dict[str, object]:
    authors = metadata.get("authors")
    return {
        "paper_id": result.paper_id,
        "title": metadata.get("title"),
        "authors": list(authors) if isinstance(authors, list) else [],
        "year": metadata.get("year"),
        "chunk_id": result.chunk_id,
        "text": " ".join(result.text.split())[:1200],
        "score": round(float(result.score), 6),
        "page_start": result.page_start,
        "page_end": result.page_end,
    }


def _comparison_roster(state: AppState, worker_id: str | None = None) -> list[str] | None:
    """The papers the open turn is allowed to reach, or None when unrestricted.

    A comparison conversation declares a closed scope, and the system prompt
    alone cannot hold it: these tools take any ``paper_id``, so a model that
    ignored the instruction could pull out-of-scope passages into the answer.

    The conversation is recoverable because the per-turn source registry is
    activated under the pi lock with the conversation's own id as its token (see
    ``conversation_chat_events``), so the active token *is* the conversation id.
    Ad-hoc chat activates a random token that matches no conversation, and a
    focused or corpus conversation has no roster: both come back None.
    """
    token = state.chat_source_registry.active_token_for(worker_id)
    if token is None:
        return None
    with state.session_factory() as session:
        conversation = session.get(Conversation, token)
        paper_ids = conversation.paper_ids if conversation is not None else None
    return list(paper_ids) if paper_ids else None


def _require_metadata(state: AppState, paper_id: str) -> dict[str, object]:
    metadata = state.metadata_lookup(paper_id)
    if metadata is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    return metadata


def _require_internal_token(state: AppState, supplied: str | None) -> None:
    if supplied is None or not secrets.compare_digest(supplied, state.internal_token):
        raise HTTPException(status_code=403, detail="Forbidden")
