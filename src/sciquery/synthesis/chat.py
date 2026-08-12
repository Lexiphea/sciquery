from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from datetime import UTC, datetime, timedelta
from functools import partial
from threading import Event
from typing import Any

from sqlalchemy import select, update

from sciquery.models import Conversation, ConversationMessage
from sciquery.retrieval.base import RetrievalMode, RetrievedItem, policy_for
from sciquery.synthesis.base import BaseLLMProvider
from sciquery.synthesis.chat_sources import ChatSourceRegistry
from sciquery.synthesis.paper_text import (
    SectionRun,
    load_section_runs,
    render_outline,
    render_runs,
)
from sciquery.synthesis.schema import extract_json_object

ChatEvent = tuple[str, dict[str, object]]
MetadataLookup = Callable[[str], dict[str, Any] | None]
logger = logging.getLogger(__name__)


async def conversation_chat_events(
    *,
    conversation_id: str,
    paper: dict[str, object] | None,
    message: str,
    retriever: Any,
    pi_chat: Any,
    source_registry: ChatSourceRegistry,
    session_factory: Any,
    inline_text_max_chars: int,
    compared_papers: list[dict[str, object]] | None = None,
) -> AsyncGenerator[ChatEvent, None]:
    steps: list[dict[str, object]] = []
    turn: dict[str, Any] = {}
    try:
        yield "status", {"stage": "thinking", "message": "Thinking about your question…"}

        async def prepare_turn() -> None:
            previous_messages, pi_session_id, prior_sources = await asyncio.to_thread(
                _load_conversation_state,
                session_factory,
                conversation_id,
            )
            first_turn = not previous_messages
            source_registry.create(conversation_id, prior_sources)
            paper_block = ""
            if paper is not None and not compared_papers:
                paper_block = await _focused_paper_block(
                    paper=paper,
                    message=message,
                    retriever=retriever,
                    source_registry=source_registry,
                    token=conversation_id,
                    session_factory=session_factory,
                    inline_text_max_chars=inline_text_max_chars,
                    first_turn=first_turn,
                )
            static_context = _conversation_static_context(paper, paper_block, compared_papers)
            turn.update(
                first_turn=first_turn,
                pi_session_id=pi_session_id,
                prompt=(
                    f"{static_context}\n\nNew user question:\n{message}" if first_turn else message
                ),
                recovery_prompt=(
                    _recovery_prompt(static_context, previous_messages, message)
                    if previous_messages
                    else None
                ),
            )
            source_registry.activate(conversation_id)

        async def on_session(session_id: str) -> None:
            await asyncio.to_thread(
                _persist_pi_session, session_factory, conversation_id, session_id
            )

        async def resolve_done(text: str) -> list[dict[str, object]]:
            registered_sources, sources = source_registry.snapshot_cited(conversation_id, text)
            await asyncio.to_thread(
                _persist_turn,
                session_factory,
                conversation_id,
                message,
                text,
                registered_sources,
                steps,
                first_turn=bool(turn["first_turn"]),
            )
            return sources

        def cleanup() -> None:
            source_registry.clear_active(conversation_id)
            source_registry.delete(conversation_id)

        stream = pi_chat.stream(
            lambda: str(turn["prompt"]),
            session_id=lambda: turn.get("pi_session_id"),
            recovery_prompt=lambda: turn.get("recovery_prompt"),
            on_acquired=prepare_turn,
        )
        async with aclosing(
            _dispatch_events(
                stream,
                resolve_done=resolve_done,
                on_session=on_session,
                on_step=steps.append,
                on_close=cleanup,
            )
        ) as events:
            async for out in events:
                yield out
    except GeneratorExit:
        raise
    except Exception as exc:  # noqa: BLE001 - errors after streaming become SSE events
        yield "error", {"message": str(exc) or "Chat failed"}
        yield "done", {}


def _load_conversation_state(
    session_factory: Any,
    conversation_id: str,
) -> tuple[list[dict[str, object]], str | None, list[dict[str, object]]]:
    with session_factory() as session:
        conversation = session.get(Conversation, conversation_id)
        if conversation is None or conversation.archived:
            raise ValueError("Conversation not found")
        messages = session.scalars(
            select(ConversationMessage)
            .where(ConversationMessage.conversation_id == conversation_id)
            .order_by(ConversationMessage.created_at, ConversationMessage.id)
        ).all()
        previous = [
            {"role": item.role, "text": item.text}
            for item in messages
            if item.role != "assistant" or item.text.strip()
        ]
        sources = [
            dict(source)
            for item in messages
            for source in (item.sources or [])
            if isinstance(source, dict)
        ]
        return previous, conversation.pi_session_id, sources


_CORPUS_INSTRUCTIONS = (
    "System instructions:\nAnswer research questions using grounded evidence. Cite claims "
    "with [S#] using source_id values returned by tools, and never write an [S#] marker no "
    "tool gave you. Use search_corpus for papers on a topic, similar_papers when asked about "
    "related or similar work, and search_my_notes to consult the reader's own notes on the "
    "papers they have read. Once a paper is named, go deeper into it with its paper_id: "
    "search_paper for citable passages, read_section for a whole section, view_page to see a "
    "page as an image. If web_search and fetch_content are available, reach for the corpus "
    "tools above for questions about papers, and use the web ones only for recent events, "
    "topics outside the corpus, or when the reader asks for the web."
)

_FOCUSED_PAPER_INSTRUCTIONS = (
    "The focused paper is laid out below: its full text when it fits, otherwise a section "
    "outline with a few excerpts. Answer directly from what is there rather than searching "
    "for what you can already read. Every section carries a section_index — pass it to "
    "read_section to pull in a section that was left out, such as the references. Use "
    "view_page when the question turns on a figure, diagram, equation or the layout of the "
    "page, and search_paper when a claim deserves a citable [S#] passage the reader can "
    "click, or to find material the outline only names."
)

# Turns after the first only feed the recovery prompt, which pi discards unless
# a session switch fails. Rebuilding the paper under the pi lock for a prompt
# that is almost always thrown away is not worth the latency, so the reseeded
# turn is pointed at the tools instead of handed the text.
_RECOVERED_PAPER_NOTE = (
    "The paper's text is not repeated here. Call read_section with this paper_id for the "
    "section list and any section's text, search_paper for citable passages, and view_page "
    "to see a page."
)


def _conversation_static_context(
    paper: dict[str, object] | None,
    paper_block: str,
    compared_papers: list[dict[str, object]] | None = None,
) -> str:
    if compared_papers:
        return _comparison_context(compared_papers)
    if paper is None:
        return (
            _CORPUS_INSTRUCTIONS
            + "\n\nThis is a corpus-wide conversation; there is no focused paper."
        )
    return f"{_CORPUS_INSTRUCTIONS} {_FOCUSED_PAPER_INSTRUCTIONS}\n\n{paper_block}"


def _comparison_context(papers: list[dict[str, object]]) -> str:
    """The system prompt for a comparison conversation.

    The scope is closed: exactly the listed papers, no corpus-wide broadening.
    ``search_paper`` takes an arbitrary ``paper_id``, so the model is told to
    call it once per paper instead of reaching for ``search_corpus``.
    """
    roster = "\n".join(
        f"- {paper['paper_id']} — “{paper.get('title') or 'Untitled'}” "
        f"({_paper_authors(paper)}; {paper.get('year') or 'year unknown'})"
        for paper in papers
    )
    return (
        "System instructions:\n"
        f"You are comparing exactly these {len(papers)} papers and no others. Ground every claim "
        "in retrieved evidence and cite it with [S#] using the source_id values in tool results.\n"
        "\nPapers under comparison:\n"
        f"{roster}\n\n"
        "Call search_paper once per paper you need evidence from, passing that paper's paper_id "
        "from the list above — one call per paper, not one call for the set. read_section and "
        "view_page also take a paper_id from that list, for a whole section or a page image. "
        "Do not use search_corpus, web_search or fetch_content: papers outside this list are "
        "out of scope, and so is the web. Answer point by point, name "
        "which of these papers each point comes from, and say plainly when a paper does not "
        "address a point rather than filling the gap from elsewhere."
    )


def comparison_title(titles: list[str | None], limit: int = 80) -> str:
    """Name a comparison conversation after the papers it compares.

    The stored title is what the history menu shows, so it is built once at
    creation rather than resolved per row on the client.
    """
    shortened = [_clip(title or "Untitled", 28) for title in titles]
    return _clip("Comparing: " + " vs ".join(shortened), limit)


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


async def _focused_paper_block(
    *,
    paper: dict[str, object],
    message: str,
    retriever: Any,
    source_registry: ChatSourceRegistry,
    token: str,
    session_factory: Any,
    inline_text_max_chars: int,
    first_turn: bool = True,
) -> str:
    """The focused paper as the model first sees it: whole text, or an outline.

    Inlining the paper replaces the keyhole a top-k prefetch offered, so the
    retrieval round trip is skipped entirely when the text fits -- excerpts are
    only preloaded for a paper too long to inline, where the outline alone would
    leave the first turn blind.
    """
    if not first_turn:
        return f"{_paper_header(paper)}\n\n{_RECOVERED_PAPER_NOTE}"
    runs = await asyncio.to_thread(load_section_runs, session_factory, str(paper["paper_id"]))
    body = [run for run in runs if not run.is_references]
    if body and sum(run.char_count for run in body) <= inline_text_max_chars:
        return (
            f"{_paper_header(paper)}\n\nFull text of the paper:\n"
            f"{render_runs(runs, omit_references=True)}"
        )
    prefetched = await _prefetch_paper_sources(source_registry, token, retriever, message, paper)
    return _paper_context_block(paper, runs, prefetched)


def _paper_header(paper: dict[str, object]) -> str:
    return (
        f"Focused paper id: {paper['paper_id']}\n"
        f"Title: {paper.get('title') or 'Untitled'}\n"
        f"Authors: {_paper_authors(paper)}\n"
        f"Year: {paper.get('year') or 'unknown'}\n"
        f"Abstract: {paper.get('abstract') or 'Not available'}"
    )


def _paper_context_block(
    paper: dict[str, object],
    runs: list[SectionRun],
    prefetched: list[dict[str, object]],
) -> str:
    """A paper too long to inline: its shape, plus a first look at the question."""
    outline = (
        f"Section outline — call read_section with a section_index to read any of these:\n"
        f"{render_outline(runs)}"
        if runs
        else "The full text of this paper is unavailable; only its abstract is on hand."
    )
    excerpts = "\n\n".join(
        f"[{source['source_id']}] {source.get('text') or ''}" for source in prefetched
    )
    block = f"{_paper_header(paper)}\n\n{outline}"
    if not excerpts:
        return block
    return f"{block}\n\nPreloaded excerpts from the current paper:\n{excerpts}"


def _recovery_prompt(
    static_context: str,
    previous_messages: list[dict[str, object]],
    message: str,
) -> str:
    transcript = "\n".join(
        f"{item['role']}: {str(item['text'])[:2000]}" for item in previous_messages
    )
    return (
        f"{static_context}\n\nRecovered conversation transcript:\n{transcript}\n\n"
        f"New user question:\n{message}"
    )


def _persist_pi_session(session_factory: Any, conversation_id: str, session_id: str) -> None:
    if not session_id:
        return
    with session_factory() as session:
        session.execute(
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(pi_session_id=session_id, updated_at=Conversation.updated_at)
        )
        session.commit()


def _reuse_unanswered_user_message(
    session: Any,
    conversation_id: str,
    user_text: str,
) -> bool:
    """Report whether the trailing user message already holds ``user_text``.

    A failed turn can leave the question unanswered (older builds also stored an
    empty assistant row for it). Retrying the same question must reuse that row
    instead of appending a duplicate; any empty assistant row is dropped so the
    retry's answer follows the question directly.
    """
    trailing = list(
        session.scalars(
            select(ConversationMessage)
            .where(ConversationMessage.conversation_id == conversation_id)
            .order_by(ConversationMessage.created_at.desc(), ConversationMessage.id.desc())
            .limit(2)
        )
    )
    empty_assistant = (
        trailing.pop(0)
        if trailing and trailing[0].role == "assistant" and not trailing[0].text.strip()
        else None
    )
    if not trailing or trailing[0].role != "user" or trailing[0].text != user_text:
        return False
    if empty_assistant is not None:
        session.delete(empty_assistant)
    return True


def _persist_turn(
    session_factory: Any,
    conversation_id: str,
    user_text: str,
    assistant_text: str,
    sources: list[dict[str, object]],
    steps: list[dict[str, object]],
    *,
    first_turn: bool,
) -> None:
    now = datetime.now(UTC)
    with session_factory() as session:
        conversation = session.get(Conversation, conversation_id)
        if conversation is None:
            return
        if not _reuse_unanswered_user_message(session, conversation_id, user_text):
            session.add(
                ConversationMessage(
                    conversation_id=conversation_id,
                    role="user",
                    text=user_text,
                    created_at=now,
                )
            )
        session.add(
            ConversationMessage(
                conversation_id=conversation_id,
                role="assistant",
                text=assistant_text,
                sources=sources or None,
                steps_summary=steps or None,
                created_at=now + timedelta(microseconds=1),
            )
        )
        # A comparison conversation is already named after the papers it compares;
        # that name is what identifies it in history, so the question never
        # overwrites it.
        if first_turn and not conversation.paper_ids:
            conversation.title = " ".join(user_text.split())[:80] or "New conversation"
        conversation.updated_at = now
        session.commit()


async def pi_chat_events(
    *,
    paper: dict[str, object],
    messages: list[dict[str, str]],
    retriever: Any,
    pi_chat: Any,
    source_registry: ChatSourceRegistry,
    session_factory: Any,
    inline_text_max_chars: int,
) -> AsyncGenerator[ChatEvent, None]:
    token = uuid.uuid4().hex
    source_registry.create(token)
    try:
        yield "status", {"stage": "searching_paper", "message": "Reading this paper…"}
        paper_block = await _focused_paper_block(
            paper=paper,
            message=messages[-1]["content"],
            retriever=retriever,
            source_registry=source_registry,
            token=token,
            session_factory=session_factory,
            inline_text_max_chars=inline_text_max_chars,
        )
        prompt = _pi_prompt(paper_block, messages)
        stream = pi_chat.stream(
            prompt,
            on_acquired=lambda: source_registry.activate(token),
            on_released=lambda: source_registry.clear_active(token),
        )

        async def resolve_done(text: str) -> list[dict[str, object]]:
            return source_registry.cited(token, text)

        async with aclosing(_dispatch_events(stream, resolve_done=resolve_done)) as events:
            async for out in events:
                yield out
    except GeneratorExit:
        raise
    except Exception as exc:  # noqa: BLE001 - errors after streaming become SSE events
        yield "error", {"message": str(exc) or "Chat failed"}
        yield "done", {}
    finally:
        source_registry.delete(token)


async def _prefetch_paper_sources(
    source_registry: ChatSourceRegistry,
    token: str,
    retriever: Any,
    query: str,
    paper: dict[str, object],
) -> list[dict[str, object]]:
    started_at = time.perf_counter()
    results: list[RetrievedItem] = []
    succeeded = False
    abandoned = False
    try:
        results = await _retrieve_async(
            retriever,
            query,
            mode=RetrievalMode.ablation_no_graph,
            top_k=4,
            filters={"paper_id": str(paper["paper_id"])},
        )
        succeeded = True
    except asyncio.CancelledError:
        abandoned = True
        raise
    finally:
        logger.info(
            "paper_chat_prefetch_abandoned" if abandoned else "paper_chat_prefetch_finished",
            extra={
                "duration_ms": round((time.perf_counter() - started_at) * 1000, 3),
                "result_count": len(results),
                "succeeded": succeeded,
                "abandoned": abandoned,
            },
        )
    return source_registry.register(
        token,
        [
            {
                "paper_id": item.paper_id,
                "title": paper.get("title"),
                "chunk_id": item.chunk_id,
                "text": item.text[:1200],
                "score": round(float(item.score), 6),
                "page_start": item.page_start,
                "page_end": item.page_end,
            }
            for item in results
            if item.chunk_id is not None
        ],
    )


async def _dispatch_events(
    stream: Any,
    *,
    resolve_done: Callable[[str], Any],
    on_session: Callable[[str], Any] | None = None,
    on_step: Callable[[dict[str, object]], None] | None = None,
    on_close: Callable[[], None] | None = None,
) -> AsyncGenerator[ChatEvent, None]:
    """Drive a pi chat stream into SSE-ready events.

    Hooks capture the differences between the persistent and stateless callers:
    ``on_session`` persists the pi session id, ``on_step`` records tool steps,
    ``resolve_done`` yields the cited sources (and runs any persistence),
    ``on_close`` runs registry cleanup while the stream is still open.
    """
    async with aclosing(stream):
        try:
            async for event in stream:
                event_type = event.get("type")
                if event_type == "session":
                    if on_session is not None:
                        await on_session(str(event.get("session_id") or ""))
                elif event_type == "text_delta":
                    yield "answer_delta", {"text": str(event.get("text") or "")}
                elif event_type == "tool_start":
                    args_summary = str(event.get("args_summary") or "{}")
                    payload: dict[str, object] = {
                        "tool": str(event.get("tool") or "tool"),
                        "query": _tool_query(args_summary),
                        "args_summary": args_summary,
                    }
                    if on_step is not None:
                        on_step({"type": "tool_start", **payload})
                    yield "tool_start", payload
                elif event_type == "tool_result":
                    payload = {
                        "tool": str(event.get("tool") or "tool"),
                        "summary": f"{event.get('tool') or 'tool'} completed",
                        "items": [],
                    }
                    if on_step is not None:
                        on_step({"type": "tool_result", **payload})
                    yield "tool_result", payload
                elif event_type == "done":
                    text = str(event.get("text") or "")
                    if not text.strip():
                        yield "error", {"message": "pi chat returned an empty answer"}
                        yield "done", {}
                        return
                    sources = await resolve_done(text)
                    yield (
                        "answer",
                        {
                            "text": text,
                            "sources": sources,
                            "citations": [_citation_from_source(source) for source in sources],
                        },
                    )
                    yield "done", {}
                    return
                elif event_type == "error":
                    yield "error", {"message": str(event.get("message") or "Chat failed")}
                    yield "done", {}
                    return
        finally:
            if on_close is not None:
                on_close()
    yield "error", {"message": "pi chat ended without an answer"}
    yield "done", {}


def _pi_prompt(paper_block: str, messages: list[dict[str, str]]) -> str:
    history = (
        "\n".join(f"{message['role']}: {message['content']}" for message in messages[:-1]) or "None"
    )
    return (
        f"{_CORPUS_INSTRUCTIONS} {_FOCUSED_PAPER_INSTRUCTIONS}\n\n"
        f"{paper_block}\n\n"
        "Prior conversation turns:\n"
        f"{history}\n\n"
        "New user question:\n"
        f"{messages[-1]['content']}"
    )


def _tool_query(args_summary: str) -> str:
    try:
        args = json.loads(args_summary)
    except json.JSONDecodeError:
        return ""
    return str(args.get("query") or "") if isinstance(args, dict) else ""


def _citation_from_source(source: dict[str, object]) -> dict[str, object]:
    text = str(source.get("text") or source.get("title") or "")
    return {
        "marker": source["source_id"],
        "chunk_id": source.get("chunk_id"),
        "paper_id": source.get("paper_id"),
        "page_start": source.get("page_start"),
        "page_end": source.get("page_end"),
        "quote": _snippet(text),
    }


async def chat_events(
    *,
    paper: dict[str, object],
    messages: list[dict[str, str]],
    top_k: int,
    retriever: Any,
    provider: BaseLLMProvider,
    metadata_lookup: MetadataLookup,
) -> AsyncGenerator[ChatEvent, None]:
    sources_by_chunk: dict[str, dict[str, object]] = {}
    sources_by_marker: dict[str, dict[str, object]] = {}
    tool_history: list[dict[str, object]] = []
    tool_rounds = 0

    try:
        yield "status", {"stage": "thinking", "message": "Thinking about your question…"}
        while True:
            force_answer = tool_rounds >= 4
            raw, action = await _complete_action(
                provider,
                _system_prompt(paper),
                _build_prompt(messages, tool_history, force_answer=force_answer),
            )
            if action is None:
                yield "status", {"stage": "drafting", "message": "Drafting an answer…"}
                yield "answer", {"text": raw, "citations": []}
                break

            action_name = action.get("action")
            if action_name == "answer":
                yield "status", {"stage": "drafting", "message": "Drafting an answer…"}
                yield (
                    "answer",
                    _answer_payload(
                        action,
                        str(paper["paper_id"]),
                        sources_by_chunk,
                        sources_by_marker,
                    ),
                )
                break

            if force_answer:
                raw, action = await _complete_action(
                    provider,
                    _system_prompt(paper),
                    _build_prompt(messages, tool_history, force_answer=True)
                    + "\nDo not call another tool. Return the answer action now.",
                )
                yield "status", {"stage": "drafting", "message": "Drafting an answer…"}
                if action is not None and action.get("action") == "answer":
                    yield (
                        "answer",
                        _answer_payload(
                            action,
                            str(paper["paper_id"]),
                            sources_by_chunk,
                            sources_by_marker,
                        ),
                    )
                else:
                    yield "answer", {"text": raw, "citations": []}
                break

            query = str(action.get("query") or "").strip()
            if not query:
                raise ValueError("The model requested a search without a query")
            if action_name == "search_paper":
                async for event in _search_paper(
                    query,
                    str(paper["paper_id"]),
                    top_k,
                    retriever,
                    tool_history,
                    sources_by_chunk,
                    sources_by_marker,
                ):
                    yield event
            elif action_name == "search_corpus":
                async for event in _search_corpus(
                    query,
                    top_k,
                    retriever,
                    metadata_lookup,
                    tool_history,
                ):
                    yield event
            else:
                raise ValueError(f"Unknown chat action: {action_name}")
            tool_rounds += 1
    except GeneratorExit:
        raise
    except Exception as exc:  # noqa: BLE001 - errors after streaming become SSE events
        yield "error", {"message": str(exc) or "Chat failed"}
    yield "done", {}


async def _complete_action(
    provider: BaseLLMProvider,
    system: str,
    prompt: str,
) -> tuple[str, dict[str, object] | None]:
    raw = await provider.acomplete(system, prompt, max_tokens=1400, temperature=0.1)
    action = extract_json_object(raw)
    if _valid_action(action):
        return raw, action

    retry_prompt = (
        prompt + "\nYour previous response did not follow the protocol. Return ONLY one valid JSON "
        "object with an action of search_paper, search_corpus, or answer."
    )
    retry_raw = await provider.acomplete(system, retry_prompt, max_tokens=1400, temperature=0.1)
    retry_action = extract_json_object(retry_raw)
    return (retry_raw, retry_action) if _valid_action(retry_action) else (retry_raw, None)


def _valid_action(value: dict | None) -> bool:
    return isinstance(value, dict) and value.get("action") in {
        "search_paper",
        "search_corpus",
        "answer",
    }


def _paper_authors(paper: dict[str, object]) -> str:
    authors = paper.get("authors")
    if not isinstance(authors, list):
        return "unknown"
    return ", ".join(str(author) for author in authors) or "unknown"


def _system_prompt(paper: dict[str, object]) -> str:
    authors = _paper_authors(paper)
    return (
        "You answer questions about one focused research paper. Ground claims in retrieved "
        "passages and cite them with [S1]-style markers.\n\n"
        f"Focused paper: {paper.get('title') or 'Untitled'}\n"
        f"Authors: {authors}\nYear: {paper.get('year') or 'unknown'}\n"
        f"Abstract: {paper.get('abstract') or 'Not available'}\n\n"
        "Respond with ONLY one JSON object using one of these forms:\n"
        '{"action":"search_paper","query":"..."}\n'
        '{"action":"search_corpus","query":"..."}\n'
        '{"action":"answer","text":"...","citations":[{"marker":"S1",'
        '"chunk_id":"...","page_start":1,"quote":"..."}]}'
    )


def _build_prompt(
    messages: list[dict[str, str]],
    tool_history: list[dict[str, object]],
    *,
    force_answer: bool,
) -> str:
    prompt = "Conversation:\n" + "\n".join(
        f"{message['role']}: {message['content']}" for message in messages
    )
    if tool_history:
        prompt += "\n\nTool results:\n" + "\n".join(
            json.dumps(result, ensure_ascii=False, separators=(",", ":")) for result in tool_history
        )
    if force_answer:
        prompt += "\n\nYou have reached the tool limit. Answer now with the evidence available."
    return prompt


async def _retrieve_async(
    retriever: Any,
    query: str,
    **kwargs: object,
) -> list[RetrievedItem]:
    cancel_event = Event()
    retrieve_cancellable = getattr(retriever, "retrieve_cancellable", None)
    operation = (
        partial(retrieve_cancellable, query, **kwargs, cancel_event=cancel_event)
        if callable(retrieve_cancellable)
        else partial(retriever.retrieve, query, **kwargs)
    )
    try:
        results = await asyncio.to_thread(operation)
        if not isinstance(results, list) or not all(
            isinstance(item, RetrievedItem) for item in results
        ):
            raise TypeError("retriever returned invalid items")
        return results
    except asyncio.CancelledError:
        cancel_event.set()
        raise


async def _search_paper(
    query: str,
    paper_id: str,
    top_k: int,
    retriever: Any,
    tool_history: list[dict[str, object]],
    sources_by_chunk: dict[str, dict[str, object]],
    sources_by_marker: dict[str, dict[str, object]],
) -> AsyncGenerator[ChatEvent, None]:
    yield (
        "status",
        {
            "stage": "searching_paper",
            "message": f'Searching this paper for "{query}"…',
        },
    )
    yield "tool_start", {"tool": "search_paper", "query": query}
    results = await _retrieve_async(
        retriever,
        query,
        mode=RetrievalMode.ablation_no_graph,
        top_k=top_k,
        filters={"paper_id": paper_id},
    )
    chunks = [item for item in results if item.chunk_id is not None]
    event_items: list[dict[str, object]] = []
    prompt_items: list[dict[str, object]] = []
    for item in chunks:
        chunk_id = str(item.chunk_id)
        source = sources_by_chunk.get(chunk_id)
        if source is None:
            marker = f"S{len(sources_by_marker) + 1}"
            source = _source_record(item, marker)
            sources_by_chunk[chunk_id] = source
            sources_by_marker[marker] = source
        event_items.append(
            {
                "chunk_id": chunk_id,
                "section": item.section,
                "page_start": item.page_start,
                "page_end": item.page_end,
                "snippet": _snippet(item.text),
            }
        )
        prompt_items.append(
            {
                "marker": source["marker"],
                "chunk_id": chunk_id,
                "section": item.section,
                "pages": _page_label(item.page_start, item.page_end),
                "text": item.text,
            }
        )
    summary = _passage_summary(chunks)
    tool_history.append(
        {"tool": "search_paper", "query": query, "summary": summary, "items": prompt_items}
    )
    yield (
        "tool_result",
        {
            "tool": "search_paper",
            "query": query,
            "summary": summary,
            "items": event_items,
        },
    )


async def _search_corpus(
    query: str,
    top_k: int,
    retriever: Any,
    metadata_lookup: MetadataLookup,
    tool_history: list[dict[str, object]],
) -> AsyncGenerator[ChatEvent, None]:
    yield (
        "status",
        {
            "stage": "searching_corpus",
            "message": f'Searching the corpus for "{query}"…',
        },
    )
    yield "tool_start", {"tool": "search_corpus", "query": query}
    results = await _retrieve_async(
        retriever,
        query,
        mode=RetrievalMode.hybrid,
        top_k=min(top_k, 5),
        policy=policy_for("fast"),
    )
    items: list[dict[str, object]] = []
    for result in deduplicate_corpus_results(results):
        metadata = await asyncio.to_thread(metadata_lookup, result.paper_id) or {}
        items.append(
            {
                "paper_id": result.paper_id,
                "title": metadata.get("title"),
                "year": metadata.get("year"),
                "authors": list(metadata.get("authors") or [])[:3],
                "score": round(float(result.score), 6),
            }
        )
    summary = f"{len(items)} related paper{'s' if len(items) != 1 else ''}"
    tool_history.append(
        {"tool": "search_corpus", "query": query, "summary": summary, "items": items}
    )
    yield (
        "tool_result",
        {
            "tool": "search_corpus",
            "query": query,
            "summary": summary,
            "items": items,
        },
    )


def deduplicate_corpus_results(results: list[RetrievedItem], limit: int = 5) -> list[RetrievedItem]:
    selected: list[RetrievedItem] = []
    seen: set[str] = set()
    for result in results:
        if result.paper_id in seen:
            continue
        seen.add(result.paper_id)
        selected.append(result)
        if len(selected) == limit:
            break
    return selected


def _source_record(item: RetrievedItem, marker: str) -> dict[str, object]:
    return {
        "marker": marker,
        "chunk_id": str(item.chunk_id),
        "paper_id": item.paper_id,
        "page_start": item.page_start,
        "page_end": item.page_end,
        "text": item.text,
    }


def _answer_payload(
    action: dict[str, object],
    focused_paper_id: str,
    sources_by_chunk: dict[str, dict[str, object]],
    sources_by_marker: dict[str, dict[str, object]],
) -> dict[str, object]:
    citations: list[dict[str, object]] = []
    raw_citations = action.get("citations")
    if isinstance(raw_citations, list):
        for raw_citation in raw_citations:
            if not isinstance(raw_citation, dict):
                continue
            marker = str(raw_citation.get("marker") or "").strip("[]")
            chunk_id = str(raw_citation.get("chunk_id") or "")
            source = sources_by_chunk.get(chunk_id) or sources_by_marker.get(marker)
            if source is None:
                continue
            citations.append(
                {
                    "marker": marker or str(source.get("marker") or ""),
                    "chunk_id": source["chunk_id"],
                    "paper_id": source.get("paper_id") or focused_paper_id,
                    "page_start": source.get("page_start"),
                    "page_end": source.get("page_end"),
                    "quote": str(raw_citation.get("quote") or _snippet(str(source["text"]))),
                }
            )
    return {"text": str(action.get("text") or ""), "citations": citations}


def _snippet(text: str, limit: int = 200) -> str:
    return " ".join(text.split())[:limit]


def _passage_summary(items: list[RetrievedItem]) -> str:
    pages = [
        page for item in items for page in (item.page_start, item.page_end) if page is not None
    ]
    base = f"{len(items)} passage{'s' if len(items) != 1 else ''}"
    if not pages:
        return base
    first, last = min(pages), max(pages)
    return f"{base} from page {first}" if first == last else f"{base} from pages {first}–{last}"


def _page_label(page_start: int | None, page_end: int | None) -> str:
    if page_start is None:
        return "unknown"
    if page_end is None or page_start == page_end:
        return str(page_start)
    return f"{page_start}–{page_end}"
