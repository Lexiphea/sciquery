from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator

from sciquery.api.container import AppState
from sciquery.api.routes.deps import get_state
from sciquery.api.sse import SSE_HEADERS, sse_event
from sciquery.config import Settings
from sciquery.models import Conversation, Paper
from sciquery.synthesis.chat import chat_events, conversation_chat_events, pi_chat_events
from sciquery.synthesis.llm import normalize_provider_name

router = APIRouter(prefix="/chat", tags=["chat"])
StateDep = Annotated[AppState, Depends(get_state)]


def _pi_chat_enabled(settings: Settings) -> bool:
    return normalize_provider_name(settings.llm_provider) == "pi" and settings.enable_pi_rpc_chat


def _paper_dict(paper: Paper) -> dict[str, object]:
    return {
        "paper_id": paper.paper_id,
        "title": paper.title,
        "authors": paper.authors or [],
        "year": paper.year,
        "abstract": paper.abstract,
    }


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    conversation_id: str | None = None
    message: str | None = Field(default=None, min_length=1)
    paper_id: str | None = None
    messages: list[ChatMessage] | None = Field(default=None, min_length=1)
    top_k: int = Field(default=8, ge=1, le=100)

    @model_validator(mode="after")
    def _last_message_is_user(self) -> ChatRequest:
        if self.conversation_id is not None:
            if self.message is None:
                raise ValueError("message is required with conversation_id")
            return self
        if self.paper_id is None or not self.messages:
            raise ValueError("paper_id and messages are required without conversation_id")
        if self.messages[-1].role != "user":
            raise ValueError("last message must have role=user")
        return self


@router.post("/stream")
def stream_chat(request: ChatRequest, state: StateDep) -> StreamingResponse:
    if request.conversation_id is not None:
        return _stream_conversation(request, state)

    assert request.paper_id is not None
    assert request.messages is not None
    with state.session_factory() as session:
        paper = session.get(Paper, request.paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail="Paper not found")
        focused_paper: dict[str, object] = _paper_dict(paper)

    messages = [message.model_dump() for message in request.messages]
    if _pi_chat_enabled(state.settings):
        events = pi_chat_events(
            paper=focused_paper,
            messages=messages,
            retriever=state.retriever,
            pi_chat=state.pi_rpc_chat,
            source_registry=state.chat_source_registry,
            session_factory=state.session_factory,
            inline_text_max_chars=state.settings.chat_inline_text_max_chars,
        )
        content = (sse_event(event, payload) async for event, payload in events)
    else:
        fallback_events = chat_events(
            paper=focused_paper,
            messages=messages,
            top_k=request.top_k,
            retriever=state.retriever,
            provider=state.llm_provider,
            metadata_lookup=state.metadata_lookup,
        )
        content = (sse_event(event, payload) async for event, payload in fallback_events)
    return StreamingResponse(content, media_type="text/event-stream", headers=SSE_HEADERS)


def _error_stream(message: str) -> StreamingResponse:
    """The SSE error idiom for a turn that cannot start.

    Deliberately not an HTTP status: the panel reads a 404 as "this conversation
    is gone, open a fresh one and retry", which for a broken comparison would
    swap the closed scope for a new corpus one -- the silent widening this exists
    to prevent. An error event leaves the question on screen with a retry.
    """

    async def content() -> AsyncGenerator[str, None]:
        yield sse_event("error", {"message": message})
        yield sse_event("done", {})

    return StreamingResponse(content(), media_type="text/event-stream", headers=SSE_HEADERS)


def _stream_conversation(request: ChatRequest, state: AppState) -> StreamingResponse:
    assert request.conversation_id is not None
    assert request.message is not None
    with state.session_factory() as session:
        conversation = session.get(Conversation, request.conversation_id)
        if conversation is None or conversation.archived:
            raise HTTPException(status_code=404, detail="Conversation not found")
        paper = session.get(Paper, conversation.paper_id) if conversation.paper_id else None
        focused_paper = _paper_dict(paper) if paper is not None else None
        # A comparison conversation names its papers up front and was validated
        # against all of them.
        scoped_paper_ids = list(conversation.paper_ids or ())
        compared_papers = [
            _paper_dict(compared)
            for paper_id in scoped_paper_ids
            if (compared := session.get(Paper, paper_id)) is not None
        ]
    if len(compared_papers) != len(scoped_paper_ids):
        # Deleting a paper takes its comparisons with it, so this is only
        # reachable for rows that predate that sweep. Dropping the missing paper
        # would answer a narrower comparison than the one on screen, and an
        # emptied roster would fall through to corpus scope -- the opposite of a
        # closed comparison. Say so instead.
        return _error_stream(
            "This comparison names a paper that is no longer in the library, so its "
            "scope can no longer be honoured. Start a new comparison."
        )
    if not _pi_chat_enabled(state.settings):
        raise HTTPException(status_code=400, detail="Persistent conversations require pi chat")

    events = conversation_chat_events(
        conversation_id=request.conversation_id,
        paper=focused_paper,
        message=request.message,
        retriever=state.retriever,
        pi_chat=state.pi_rpc_chat,
        source_registry=state.chat_source_registry,
        session_factory=state.session_factory,
        inline_text_max_chars=state.settings.chat_inline_text_max_chars,
        compared_papers=compared_papers or None,
    )
    return StreamingResponse(
        (sse_event(event, payload) async for event, payload in events),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )
