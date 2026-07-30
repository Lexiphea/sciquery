from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field

from sciquery.api.container import AppState
from sciquery.api.notes import NoteHit, search_notes
from sciquery.api.routes.deps import get_state
from sciquery.api.similar import find_similar_papers
from sciquery.models import Conversation
from sciquery.retrieval.base import RetrievalMode, RetrievedItem
from sciquery.synthesis.chat import deduplicate_corpus_results

router = APIRouter(prefix="/internal/chat-tools", tags=["internal-chat-tools"])
StateDep = Annotated[AppState, Depends(get_state)]
SIMILAR_PAPERS_LIMIT = 8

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


@router.post("/search-paper")
def search_paper(
    request: SearchPaperRequest,
    state: StateDep,
    internal_token: Annotated[str | None, Header(alias="X-Internal-Token")] = None,
) -> dict[str, object]:
    _require_internal_token(state, internal_token)
    roster = _comparison_roster(state)
    if roster is not None and request.paper_id not in roster:
        return {"passages": [], "note": _OUT_OF_SCOPE_PAPER}
    metadata = _require_metadata(state, request.paper_id)
    results = state.retriever.retrieve(
        request.query,
        mode=RetrievalMode.ablation_no_graph,
        top_k=request.top_k,
        filters={"paper_id": request.paper_id},
    )
    passages = [
        _passage_source(result, metadata) for result in results if result.chunk_id is not None
    ]
    passages = state.chat_source_registry.register_active(passages)
    return {"passages": passages}


@router.post("/search-corpus")
def search_corpus(
    request: SearchCorpusRequest,
    state: StateDep,
    internal_token: Annotated[str | None, Header(alias="X-Internal-Token")] = None,
) -> dict[str, object]:
    _require_internal_token(state, internal_token)
    if _comparison_roster(state) is not None:
        return {"papers": [], "note": _OUT_OF_SCOPE_CORPUS}
    results = state.retriever.retrieve(
        request.query,
        mode=RetrievalMode.hybrid,
        top_k=max(request.top_k, 10),
    )
    corpus_results = deduplicate_corpus_results(results)
    metadata = state.metadata_batch_lookup([result.paper_id for result in corpus_results])
    papers = [
        _passage_source(result, metadata.get(result.paper_id, {})) for result in corpus_results
    ]
    papers = state.chat_source_registry.register_active(papers)
    return {"papers": papers}


@router.post("/similar-papers")
def similar_papers(
    request: SimilarPapersRequest,
    state: StateDep,
    internal_token: Annotated[str | None, Header(alias="X-Internal-Token")] = None,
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
    return {"papers": state.chat_source_registry.register_active(papers)}


@router.post("/search-notes")
def search_my_notes(
    request: SearchMyNotesRequest,
    state: StateDep,
    internal_token: Annotated[str | None, Header(alias="X-Internal-Token")] = None,
) -> dict[str, object]:
    """The reader's own notes, from the namespace only chat can reach.

    Registered in the same [S#] registry as passages and papers, so a cited note
    resolves like any other source -- carrying ``source_type: "note"`` rather than
    a fabricated ``chunk_id``, because a note is not a passage of a paper.
    """
    _require_internal_token(state, internal_token)
    notes = [_note_source(hit) for hit in search_notes(state, request.query, request.top_k)]
    return {"notes": state.chat_source_registry.register_active(notes)}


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


def _comparison_roster(state: AppState) -> list[str] | None:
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
    token = state.chat_source_registry.active_token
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
