from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel
from sqlalchemy import select

from sciquery.api.container import AppState
from sciquery.api.routes.deps import get_state
from sciquery.models import Conversation, ConversationMessage, Paper

router = APIRouter(prefix="/conversations", tags=["conversations"])
StateDep = Annotated[AppState, Depends(get_state)]


class ConversationCreate(BaseModel):
    paper_id: str | None = None


@router.post("")
def create_conversation(request: ConversationCreate, state: StateDep) -> dict[str, str]:
    with state.session_factory() as session:
        if request.paper_id is not None and session.get(Paper, request.paper_id) is None:
            raise HTTPException(status_code=404, detail="Paper not found")
        conversation = Conversation(paper_id=request.paper_id)
        session.add(conversation)
        session.commit()
        return {"id": conversation.id}


@router.get("")
def list_conversations(
    request: Request,
    state: StateDep,
    paper_id: str | None = Query(default=None),
) -> list[dict[str, object]]:
    statement = select(Conversation).where(Conversation.archived.is_(False))
    if "paper_id" in request.query_params:
        statement = statement.where(
            Conversation.paper_id.is_(None)
            if not paper_id
            else Conversation.paper_id == paper_id
        )
    with state.session_factory() as session:
        conversations = session.scalars(
            statement.order_by(Conversation.updated_at.desc())
        ).all()
        return [
            {
                "id": conversation.id,
                "paper_id": conversation.paper_id,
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
