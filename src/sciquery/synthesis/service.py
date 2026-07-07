"""Synthesis service pipeline."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from sciquery.retrieval.base import RetrievedItem
from sciquery.synthesis.base import BaseLLMProvider, BaseSynthesizer, SynthesisResult
from sciquery.synthesis.context import ContextAssembler
from sciquery.synthesis.enforcement import CitationEnforcer
from sciquery.synthesis.prompts import SYSTEM_PROMPT, build_prompt

_REFUSAL = "insufficient grounded evidence in the retrieved sources"
_CORRECTION = (
    "\n\nRevise the answer. Every sentence must carry a valid [S#] citation from the provided "
    "sources, and every cited claim must be directly supported by the cited source text."
)


class Synthesizer(BaseSynthesizer):
    def __init__(
        self,
        provider: BaseLLMProvider,
        metadata_lookup: Callable[[str], dict[str, Any] | None],
        *,
        token_budget: int = 8000,
        hallucination_threshold: float = 0.05,
    ) -> None:
        self.provider = provider
        self.assembler = ContextAssembler(metadata_lookup, token_budget=token_budget)
        self.enforcer = CitationEnforcer()
        self.hallucination_threshold = hallucination_threshold

    def synthesize(
        self, query: str, items: list[RetrievedItem], output_format: str
    ) -> SynthesisResult:
        if not items:
            return SynthesisResult(
                answer=_REFUSAL,
                retrieval_debug={"input_items": 0, "sources": 0, "retried": False},
                hallucination_rate=0.0,
                unverified_rate=0.0,
            )

        context_str, sources, id_map, source_texts = self.assembler.assemble(items)
        if not sources:
            return SynthesisResult(
                answer=_REFUSAL,
                retrieval_debug={
                    "input_items": len(items),
                    "sources": 0,
                    "retried": False,
                },
                hallucination_rate=0.0,
                unverified_rate=0.0,
            )

        prompt = build_prompt(query, context_str, output_format)
        answer = self.provider.complete(SYSTEM_PROMPT, prompt, max_tokens=1500, temperature=0.0)
        report = self.enforcer.validate(answer, id_map, source_texts)
        retried = False

        if self._needs_retry(report):
            retried = True
            answer = self.provider.complete(
                SYSTEM_PROMPT,
                prompt + _CORRECTION,
                max_tokens=1500,
                temperature=0.0,
            )
            report = self.enforcer.validate(answer, id_map, source_texts)

        if (
            report.hallucination_rate > 0.5
            or (report.hallucination_rate + report.unverified_rate) > 0.5
        ):
            answer = _REFUSAL

        return SynthesisResult(
            answer=answer,
            claims=report.claims,
            sources=sources,
            source_map=id_map,
            retrieval_debug={
                "input_items": len(items),
                "sources": len(sources),
                "citation_ids": len(id_map),
                "claims": len(report.claims),
                "invalid_citation_ids": report.invalid_citation_ids,
                "unverified_rate": report.unverified_rate,
                "retried": retried,
            },
            hallucination_rate=report.hallucination_rate,
            unverified_rate=report.unverified_rate,
        )

    def _needs_retry(self, report: object) -> bool:
        return (
            report.hallucination_rate + report.unverified_rate
        ) > self.hallucination_threshold or bool(report.invalid_citation_ids)
