from __future__ import annotations

import json
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator
from starlette.types import Receive, Scope, Send

from sciquery.api.container import AppState
from sciquery.api.routes.deps import get_state
from sciquery.models import Paper
from sciquery.synthesis.chat import chat_events

router = APIRouter(prefix="/chat", tags=["chat"])
StateDep = Annotated[AppState, Depends(get_state)]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    paper_id: str
    messages: list[ChatMessage] = Field(min_length=1)
    top_k: int = Field(default=8, ge=1, le=100)

    @model_validator(mode="after")
    def _last_message_is_user(self) -> ChatRequest:
        if self.messages and self.messages[-1].role != "user":
            raise ValueError("last message must have role=user")
        return self


class ChatStreamingResponse(StreamingResponse):
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        del scope, receive
        await self.stream_response(send)
        if self.background is not None:
            await self.background()


@router.post("/stream")
def stream_chat(request: ChatRequest, state: StateDep) -> StreamingResponse:
    with state.session_factory() as session:
        paper = session.get(Paper, request.paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail="Paper not found")
        focused_paper: dict[str, object] = {
            "paper_id": paper.paper_id,
            "title": paper.title,
            "authors": paper.authors or [],
            "year": paper.year,
            "abstract": paper.abstract,
        }

    events = chat_events(
        paper=focused_paper,
        messages=[message.model_dump() for message in request.messages],
        top_k=request.top_k,
        retriever=state.retriever,
        provider=state.llm_provider,
        metadata_lookup=state.metadata_lookup,
    )
    return ChatStreamingResponse(
        (_sse(event, payload) for event, payload in events),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _sse(event: str, payload: dict[str, object]) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {data}\n\n"
