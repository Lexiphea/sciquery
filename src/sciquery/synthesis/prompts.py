"""Prompt templates for grounded synthesis."""

from __future__ import annotations

SYSTEM_PROMPT = (
    "Answer only from the provided sources. Cite every factual claim with [S#] markers. "
    'If the sources do not cover the question, say "insufficient evidence". Do not use '
    "outside knowledge."
)

_TEMPLATES = {
    "direct_answer": "Answer the question directly using only the sources.\n\nQuestion: {query}",
    "literature_summary": (
        "Summarize the literature relevant to the question using only the sources.\n\n"
        "Question: {query}"
    ),
    "related_work": (
        "Write a related-work style synthesis using only the sources.\n\nQuestion: {query}"
    ),
    "trend_summary": "Identify trends over time using only the sources.\n\nQuestion: {query}",
    "contradiction_summary": (
        "Identify agreements, contradictions, and uncertainty using only the sources.\n\n"
        "Question: {query}"
    ),
    "method_comparison": ("Compare the methods discussed in the sources.\n\nQuestion: {query}"),
    "foundational_papers": (
        "Identify foundational papers and explain their role using only the sources.\n\n"
        "Question: {query}"
    ),
    "research_gap_summary": (
        "Summarize research gaps supported by the sources.\n\nQuestion: {query}"
    ),
    "citation_lineage": (
        "Explain the citation lineage and influence patterns supported by the sources.\n\n"
        "Question: {query}"
    ),
}
_TEMPLATES["markdown"] = _TEMPLATES["literature_summary"]


def build_prompt(query: str, context_str: str, output_format: str) -> str:
    template = _TEMPLATES.get(output_format, _TEMPLATES["literature_summary"])
    return f"{template.format(query=query)}\n\nSources:\n{context_str}"
