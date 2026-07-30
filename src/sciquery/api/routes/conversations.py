from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import JSON, and_, or_, select

from sciquery.api.container import AppState
from sciquery.api.routes.deps import get_state
from sciquery.models import Conversation, ConversationMessage, Paper
from sciquery.synthesis.chat import comparison_title

router = APIRouter(prefix="/conversations", tags=["conversations"])
StateDep = Annotated[AppState, Depends(get_state)]

# "Has no comparison scope". A JSON column persists a Python None as the JSON
# ``null`` value, not as SQL NULL, so both forms have to be named.
_NO_PAPER_IDS = or_(Conversation.paper_ids.is_(None), Conversation.paper_ids == JSON.NULL)


class ConversationCreate(BaseModel):
    paper_id: str | None = None
    # A comparison conversation is pinned to 2-3 papers. It is a scope, not a
    # filter: the same body cannot also name a single focused paper.
    paper_ids: list[str] | None = Field(default=None, min_length=2, max_length=3)

    @model_validator(mode="after")
    def _one_scope(self) -> ConversationCreate:
        if self.paper_ids is not None:
            if self.paper_id is not None:
                raise ValueError("paper_id and paper_ids are mutually exclusive")
            if len(set(self.paper_ids)) != len(self.paper_ids):
                raise ValueError("paper_ids must name distinct papers")
        return self


@router.post("")
def create_conversation(request: ConversationCreate, state: StateDep) -> dict[str, object]:
    with state.session_factory() as session:
        if request.paper_id is not None and session.get(Paper, request.paper_id) is None:
            raise HTTPException(status_code=404, detail="Paper not found")
        conversation = Conversation(paper_id=request.paper_id, paper_ids=request.paper_ids)
        if request.paper_ids is not None:
            papers = [session.get(Paper, paper_id) for paper_id in request.paper_ids]
            missing = [
                paper_id
                for paper_id, paper in zip(request.paper_ids, papers, strict=True)
                if paper is None
            ]
            if missing:
                # Unknown ids make the requested scope unsatisfiable, so the
                # whole body is rejected rather than silently narrowed.
                raise HTTPException(
                    status_code=422,
                    detail=f"Unknown paper_ids: {', '.join(missing)}",
                )
            # The panel labels a comparison by its title, so the papers are named
            # once here instead of being looked up per history row.
            conversation.title = comparison_title(
                [paper.title for paper in papers if paper is not None]
            )
        session.add(conversation)
        session.commit()
        return {"id": conversation.id, "paper_ids": conversation.paper_ids}


@router.get("")
def list_conversations(
    request: Request,
    state: StateDep,
    paper_id: str | None = Query(default=None),
) -> list[dict[str, object]]:
    statement = select(Conversation).where(Conversation.archived.is_(False))
    if "paper_id" in request.query_params:
        # An empty paper_id asks for the corpus scope, which a comparison is not:
        # it has no focused paper either, but it is pinned to its own papers, and
        # a corpus panel that adopted one would silently inherit that pin.
        statement = statement.where(
            Conversation.paper_id == paper_id
            if paper_id
            else and_(Conversation.paper_id.is_(None), _NO_PAPER_IDS)
        )
    with state.session_factory() as session:
        conversations = session.scalars(statement.order_by(Conversation.updated_at.desc())).all()
        return [
            {
                "id": conversation.id,
                "paper_id": conversation.paper_id,
                "paper_ids": conversation.paper_ids,
                "title": conversation.title,
                "updated_at": conversation.updated_at,
            }
            for conversation in conversations
        ]


@router.get("/{conversation_id}/messages")
def conversation_messages(
    conversation_id: str,
    state: StateDep,
) -> list[dict[str, object]]:
    with state.session_factory() as session:
        conversation = session.get(Conversation, conversation_id)
        if conversation is None or conversation.archived:
            raise HTTPException(status_code=404, detail="Conversation not found")
        messages = session.scalars(
            select(ConversationMessage)
            .where(ConversationMessage.conversation_id == conversation_id)
            .order_by(ConversationMessage.created_at, ConversationMessage.id)
        ).all()
        return [
            {
                "role": message.role,
                "text": message.text,
                "sources": message.sources,
                "steps_summary": message.steps_summary,
                "created_at": message.created_at,
            }
            for message in messages
        ]


@router.delete("/{conversation_id}")
def archive_conversation(conversation_id: str, state: StateDep) -> dict[str, str]:
    with state.session_factory() as session:
        conversation = session.get(Conversation, conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        conversation.archived = True
        conversation.updated_at = datetime.now(UTC)
        session.commit()
    return {"status": "archived"}
