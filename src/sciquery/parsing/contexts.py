"""Citation context extraction."""

from __future__ import annotations

import re

from sciquery.parsing.base import CitationContext, Section
from sciquery.parsing.references import CitationMarker


def extract_citation_contexts(
    sections: list[Section], markers: list[CitationMarker]
) -> list[CitationContext]:
    body_text, section_spans = _join_sections(sections)
    sentence_spans = _spans(body_text, r"[^.!?]+[.!?]?")
    paragraph_spans = _paragraph_spans(body_text)

    contexts: list[CitationContext] = []
    for marker in markers:
        start, end = _locate_marker(body_text, marker)
        sentence = _containing_text(body_text, sentence_spans, start, end)
        paragraph = _containing_text(body_text, paragraph_spans, start, end)
        section_name = _section_name(section_spans, start, end)
        context = CitationContext(
            marker=marker.marker,
            sentence=sentence,
            paragraph=paragraph,
            section_name=section_name,
        )
        contexts.append(context.model_copy(update={"intent": classify_intent(sentence or "")}))
    return contexts


def classify_intent(sentence: str) -> str:
    text = sentence.lower()
    if re.search(r"\b(however|in contrast|contrary|unlike|whereas)\b", text):
        return "contradiction"
    if re.search(r"\b(limitation|limited|fails?|cannot|unable|weakness)\b", text):
        return "limitation"
    if re.search(r"\b(extend|extends|extended|builds? on|based on)\b", text):
        return "extension"
    if re.search(r"\b(outperform|compared|versus|vs\.?|baseline|better than)\b", text):
        return "comparison"
    if re.search(r"\b(we use|we follow|following|adopt|use the|used the|employ)\b", text):
        return "method"
    return "background"


def _join_sections(sections: list[Section]) -> tuple[str, list[tuple[int, int, str]]]:
    parts: list[str] = []
    spans: list[tuple[int, int, str]] = []
    cursor = 0
    for section in sections:
        if parts:
            parts.append("\n\n")
            cursor += 2
        text = section.text
        start = cursor
        parts.append(text)
        cursor += len(text)
        spans.append((start, cursor, section.name))
    return "".join(parts), spans


def _spans(text: str, pattern: str) -> list[tuple[int, int]]:
    return [
        (match.start(), match.end())
        for match in re.finditer(pattern, text)
        if match.group(0).strip()
    ]


def _paragraph_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = 0
    for part in re.split(r"(\n\s*\n)", text):
        if not part:
            continue
        start = cursor
        cursor += len(part)
        if not re.fullmatch(r"\n\s*\n", part) and part.strip():
            spans.append((start, cursor))
    return spans


def _locate_marker(text: str, marker: CitationMarker) -> tuple[int, int]:
    if 0 <= marker.start < marker.end <= len(text):
        raw = marker.raw_marker or marker.marker
        if text[marker.start : marker.end] == raw:
            return marker.start, marker.end

    raw = marker.raw_marker or marker.marker
    index = text.find(raw)
    if index >= 0:
        return index, index + len(raw)
    index = text.find(marker.marker)
    if index >= 0:
        return index, index + len(marker.marker)
    return marker.start, marker.end


def _containing_text(text: str, spans: list[tuple[int, int]], start: int, end: int) -> str | None:
    for span_start, span_end in spans:
        if span_start <= start and end <= span_end:
            return text[span_start:span_end].strip()
    return None


def _section_name(spans: list[tuple[int, int, str]], start: int, end: int) -> str | None:
    for span_start, span_end, name in spans:
        if span_start <= start and end <= span_end:
            return name
    return None
