from __future__ import annotations

import json
from collections.abc import Callable, Generator
from typing import Any

from sciquery.retrieval.base import RetrievalMode, RetrievedItem
from sciquery.synthesis.base import BaseLLMProvider
from sciquery.synthesis.schema import extract_json_object

ChatEvent = tuple[str, dict[str, object]]
MetadataLookup = Callable[[str], dict[str, Any] | None]


def chat_events(
    *,
    paper: dict[str, object],
    messages: list[dict[str, str]],
    top_k: int,
    retriever: Any,
    provider: BaseLLMProvider,
    metadata_lookup: MetadataLookup,
) -> Generator[ChatEvent, None, None]:
    sources_by_chunk: dict[str, dict[str, object]] = {}
    sources_by_marker: dict[str, dict[str, object]] = {}
    tool_history: list[dict[str, object]] = []
    tool_rounds = 0

    try:
        yield "status", {"stage": "thinking", "message": "Thinking about your question…"}
        while True:
            force_answer = tool_rounds >= 4
            raw, action = _complete_action(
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
                raw, action = _complete_action(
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
                yield from _search_paper(
                    query,
                    str(paper["paper_id"]),
                    top_k,
                    retriever,
                    tool_history,
                    sources_by_chunk,
                    sources_by_marker,
                )
            elif action_name == "search_corpus":
                yield from _search_corpus(
                    query,
                    top_k,
                    retriever,
                    metadata_lookup,
                    tool_history,
                )
            else:
                raise ValueError(f"Unknown chat action: {action_name}")
            tool_rounds += 1
    except GeneratorExit:
        raise
    except Exception as exc:  # noqa: BLE001 - errors after streaming become SSE events
        yield "error", {"message": str(exc) or "Chat failed"}
    yield "done", {}


def _complete_action(
    provider: BaseLLMProvider,
    system: str,
    prompt: str,
) -> tuple[str, dict[str, object] | None]:
    raw = provider.complete(system, prompt, max_tokens=1400, temperature=0.1)
    action = extract_json_object(raw)
    if _valid_action(action):
        return raw, action

    retry_prompt = (
        prompt + "\nYour previous response did not follow the protocol. Return ONLY one valid JSON "
        "object with an action of search_paper, search_corpus, or answer."
    )
    retry_raw = provider.complete(system, retry_prompt, max_tokens=1400, temperature=0.1)
    retry_action = extract_json_object(retry_raw)
    return (retry_raw, retry_action) if _valid_action(retry_action) else (retry_raw, None)


def _valid_action(value: dict | None) -> bool:
    return isinstance(value, dict) and value.get("action") in {
        "search_paper",
        "search_corpus",
        "answer",
    }


def _system_prompt(paper: dict[str, object]) -> str:
    authors = ", ".join(str(author) for author in paper.get("authors") or []) or "unknown"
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


def _search_paper(
    query: str,
    paper_id: str,
    top_k: int,
    retriever: Any,
    tool_history: list[dict[str, object]],
    sources_by_chunk: dict[str, dict[str, object]],
    sources_by_marker: dict[str, dict[str, object]],
) -> Generator[ChatEvent, None, None]:
    yield (
        "status",
        {
            "stage": "searching_paper",
            "message": f'Searching this paper for "{query}"…',
        },
    )
    yield "tool_start", {"tool": "search_paper", "query": query}
    results = retriever.retrieve(
        query,
        mode=RetrievalMode.hybrid,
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


def _search_corpus(
    query: str,
    top_k: int,
    retriever: Any,
    metadata_lookup: MetadataLookup,
    tool_history: list[dict[str, object]],
) -> Generator[ChatEvent, None, None]:
    yield (
        "status",
        {
            "stage": "searching_corpus",
            "message": f'Searching the corpus for "{query}"…',
        },
    )
    yield "tool_start", {"tool": "search_corpus", "query": query}
    results = retriever.retrieve(
        query,
        mode=RetrievalMode.hybrid,
        top_k=max(top_k, 10),
    )
    items: list[dict[str, object]] = []
    seen: set[str] = set()
    for result in results:
        if result.paper_id in seen:
            continue
        seen.add(result.paper_id)
        metadata = metadata_lookup(result.paper_id) or {}
        items.append(
            {
                "paper_id": result.paper_id,
                "title": metadata.get("title"),
                "year": metadata.get("year"),
                "authors": list(metadata.get("authors") or [])[:3],
                "score": round(float(result.score), 6),
            }
        )
        if len(items) == 5:
            break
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
