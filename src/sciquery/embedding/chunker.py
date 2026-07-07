"""Section-aware text chunking utilities."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from sciquery.parsing.base import Section

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def chunk_sections(
    sections: list[Section],
    paper_id: str,
    chunk_size_tokens: int,
    overlap_tokens: int,
) -> list[dict[str, Any]]:
    """Chunk sections using whitespace token counts as a fast approximation."""
    if chunk_size_tokens <= 0:
        msg = "chunk_size_tokens must be positive"
        raise ValueError(msg)

    overlap = max(0, min(overlap_tokens, chunk_size_tokens - 1))
    chunks: list[dict[str, Any]] = []

    for section in sections:
        section_chunks = _chunk_text(section.text, chunk_size_tokens, overlap)
        for text in section_chunks:
            chunks.append(
                {
                    "paper_id": paper_id,
                    "section_name": section.name,
                    "page_start": section.page_start,
                    "page_end": section.page_end,
                    "chunk_index": len(chunks),
                    "text": text,
                    "token_count": _token_count(text),
                }
            )

    return chunks


def build_paper_text(
    title: str | None,
    abstract: str | None,
    key_sections: Iterable[Section | str],
) -> str:
    """Build weighted paper-level embedding text."""
    parts: list[str] = []
    clean_title = _clean(title)
    clean_abstract = _clean(abstract)

    if clean_title:
        parts.extend([clean_title, clean_title])
    if clean_abstract:
        parts.append(clean_abstract)

    for section in key_sections:
        if isinstance(section, Section):
            section_text = _clean(section.text)
            if section_text:
                parts.append(f"{section.name}\n{section_text}")
        else:
            section_text = _clean(section)
            if section_text:
                parts.append(section_text)

    return "\n\n".join(parts)


def _chunk_text(text: str, chunk_size_tokens: int, overlap_tokens: int) -> list[str]:
    words = _words(text)
    if not words:
        return []
    if len(words) <= chunk_size_tokens:
        return [" ".join(words)]

    segments = [_words(sentence) for sentence in _split_sentences(text)]
    chunks: list[list[str]] = []
    current: list[str] = []

    for segment in segments:
        if not segment:
            continue

        remaining = segment
        while remaining:
            if not current:
                take = min(len(remaining), chunk_size_tokens)
                current = remaining[:take]
                remaining = remaining[take:]
                if len(current) == chunk_size_tokens:
                    chunks.append(current)
                    current = _overlap_words(current, overlap_tokens) if remaining else []
                continue

            if len(current) + len(remaining) <= chunk_size_tokens:
                current.extend(remaining)
                remaining = []
                continue

            if len(remaining) <= chunk_size_tokens:
                if len(current) <= overlap_tokens:
                    room = chunk_size_tokens - len(current)
                    current.extend(remaining[:room])
                    remaining = remaining[room:]
                    continue
                chunks.append(current)
                current = _overlap_words(current, overlap_tokens)
                if len(current) + len(remaining) <= chunk_size_tokens:
                    current.extend(remaining)
                    remaining = []
                else:
                    room = chunk_size_tokens - len(current)
                    if room <= 0:
                        current = []
                    else:
                        current.extend(remaining[:room])
                        remaining = remaining[room:]
                continue

            room = chunk_size_tokens - len(current)
            if room > 0:
                current.extend(remaining[:room])
                remaining = remaining[room:]
            chunks.append(current)
            current = _overlap_words(current, overlap_tokens)

    if current:
        chunks.append(current)

    return [" ".join(chunk) for chunk in chunks if chunk]


def _split_sentences(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    return [sentence for sentence in _SENTENCE_SPLIT_RE.split(stripped) if sentence.strip()]


def _words(text: str) -> list[str]:
    return text.split()


def _token_count(text: str) -> int:
    return len(_words(text))


def _overlap_words(words: list[str], overlap_tokens: int) -> list[str]:
    if overlap_tokens <= 0:
        return []
    return words[-overlap_tokens:]


def _clean(text: str | None) -> str:
    return " ".join(text.split()) if text else ""
