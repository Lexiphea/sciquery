from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from sciquery.retrieval.base import RetrievedItem
from sciquery.synthesis.base import BaseLLMProvider, BaseSynthesizer, SourceRef, SynthesisResult
from sciquery.synthesis.context import ContextAssembler
from sciquery.synthesis.enforcement import CitationEnforcer, EnforcementReport
from sciquery.synthesis.evidence import (
    EvidencePackage,
    build_evidence_package,
    render_evidence_envelope,
)
from sciquery.synthesis.nli import NliScorer
from sciquery.synthesis.prompts import (
    SYNTHESIS_SYSTEM_PROMPT,
    build_synthesis_prompt,
)
from sciquery.synthesis.schema import SCHEMA_VERSION, SynthesisDocument, extract_json_object
from sciquery.synthesis.verification import (
    FAILED,
    build_claim_support,
    classify_overall,
    status_from_legacy,
    verify_document,
)

_REFUSAL = "insufficient grounded evidence in the retrieved sources"
_CORRECTION = (
    "\n\nRevise the answer. Every sentence must carry a valid [S#] citation from the provided "
    "sources, and every cited claim must be directly supported by the cited source text."
)

EvidenceSink = Callable[[EvidencePackage], None]


class Synthesizer(BaseSynthesizer):
    def __init__(
        self,
        provider: BaseLLMProvider,
        metadata_lookup: Callable[[str], dict[str, Any] | None],
        *,
        chunk_lookup: Callable[[str], dict[str, Any] | None] | None = None,
        metadata_batch_lookup: Callable[[Sequence[str]], Mapping[str, dict[str, Any]]]
        | None = None,
        token_budget: int = 8000,
        hallucination_threshold: float = 0.05,
        evidence_sink: EvidenceSink | None = None,
        max_sources: int = 10,
        max_spans_per_source: int = 3,
        max_evidence_tokens: int = 12000,
        output_tokens: int = 1500,
        nli_enabled: bool = False,
        nli_scorer: NliScorer | None = None,
        nli_entailment_threshold: float = 0.6,
        nli_partial_threshold: float = 0.3,
    ) -> None:
        self.provider = provider
        self.chunk_lookup = chunk_lookup
        self.assembler = ContextAssembler(
            metadata_lookup,
            token_budget=token_budget,
            metadata_batch_lookup=metadata_batch_lookup,
            max_evidence_tokens=max_evidence_tokens,
        )
        self.enforcer = CitationEnforcer()
        self.hallucination_threshold = hallucination_threshold
        self.evidence_sink = evidence_sink
        self.max_sources = max_sources
        self.max_spans_per_source = max_spans_per_source
        self.max_evidence_tokens = max_evidence_tokens
        self.output_tokens = output_tokens
        self.nli_enabled = nli_enabled
        self.nli_scorer = nli_scorer
        self.nli_entailment_threshold = nli_entailment_threshold
        self.nli_partial_threshold = nli_partial_threshold

    def synthesize(
        self,
        query: str,
        items: list[RetrievedItem],
        output_format: str,
        *,
        search_run_id: str | None = None,
    ) -> SynthesisResult:
        if not items:
            return _empty_refusal(input_items=0)

        groups = self.assembler.prepare(items)
        if type(self.assembler).to_context is ContextAssembler.to_context:
            sources, id_map, source_texts = self.assembler.source_data(groups)
        else:
            _context, sources, id_map, source_texts = self.assembler.to_context(groups)
        if not sources:
            return _empty_refusal(input_items=len(items))

        # FR-032: freeze and persist the evidence package BEFORE any provider call.
        package = build_evidence_package(
            query,
            groups,
            intent=output_format,
            search_run_id=search_run_id,
            max_sources=self.max_sources,
            max_spans_per_source=self.max_spans_per_source,
            max_evidence_tokens=self.max_evidence_tokens,
            chunk_lookup=self.chunk_lookup,
        )
        if self.evidence_sink is not None:
            self.evidence_sink(package)

        prompt = build_synthesis_prompt(query, render_evidence_envelope(package), output_format)
        answer = self.provider.complete(
            SYNTHESIS_SYSTEM_PROMPT,
            prompt,
            max_tokens=self.output_tokens,
            temperature=0.0,
        )

        document_obj = extract_json_object(answer)
        if document_obj is not None:
            return self._finish_versioned(
                document_obj, prompt, package, sources, id_map, input_items=len(items)
            )
        return self._finish_legacy(
            answer, prompt, package, sources, id_map, source_texts, input_items=len(items)
        )

    def _finish_versioned(
        self,
        document_obj: dict,
        prompt: str,
        package: EvidencePackage,
        sources: list[SourceRef],
        id_map: dict[str, str],
        *,
        input_items: int,
    ) -> SynthesisResult:
        document, error = _validate_document(document_obj)
        retried = False
        if document is None:
            # PROVIDER-FAILURE-POLICY.md: one retry with the validation error
            # appended, then fail closed.
            retried = True
            retry_prompt = f"{prompt}\n\nThe previous response was invalid: {error}\n" + (
                "Return a single JSON object that validates against the schema."
            )
            retry_answer = self.provider.complete(
                SYNTHESIS_SYSTEM_PROMPT,
                retry_prompt,
                max_tokens=self.output_tokens,
                temperature=0.0,
            )
            retry_obj = extract_json_object(retry_answer)
            document, error = (
                _validate_document(retry_obj) if retry_obj is not None else (None, error)
            )
            if document is None:
                return SynthesisResult(
                    answer=_REFUSAL,
                    sources=sources,
                    source_map=id_map,
                    schema_version=SCHEMA_VERSION,
                    verification_status=FAILED,
                    hallucination_rate=0.0,
                    unverified_rate=0.0,
                    evidence_package_id=package.evidence_package_id,
                    retrieval_debug={
                        "input_items": input_items,
                        "sources": len(sources),
                        "path": "versioned",
                        "schema_valid": False,
                        "retried": retried,
                    },
                )

        support = build_claim_support(
            nli_enabled=self.nli_enabled,
            scorer=self.nli_scorer,
            entailment_threshold=self.nli_entailment_threshold,
            partial_threshold=self.nli_partial_threshold,
        )
        claims, overall, unsupported_ratio, unverified_ratio, unknown_ids = verify_document(
            document, package, support
        )
        answer = _REFUSAL if overall == FAILED else document.answer
        return SynthesisResult(
            answer=answer,
            claims=claims,
            sources=sources,
            source_map=id_map,
            schema_version=SCHEMA_VERSION,
            verification_status=overall,
            document=document.model_dump(mode="json"),
            hallucination_rate=unsupported_ratio,
            unverified_rate=unverified_ratio,
            evidence_package_id=package.evidence_package_id,
            retrieval_debug={
                "input_items": input_items,
                "sources": len(sources),
                "claims": len(claims),
                "path": "versioned",
                "schema_valid": True,
                "unknown_citation_ids": unknown_ids,
                "retried": retried,
                "verification_mode": support.mode,
                "verification_degraded": support.degraded,
            },
        )

    def _finish_legacy(
        self,
        answer: str,
        prompt: str,
        package: EvidencePackage,
        sources: list[SourceRef],
        id_map: dict[str, str],
        source_texts: dict[str, str],
        *,
        input_items: int,
    ) -> SynthesisResult:
        report = self.enforcer.validate(answer, id_map, source_texts)
        retried = False
        if self._needs_retry(report):
            retried = True
            answer = self.provider.complete(
                SYNTHESIS_SYSTEM_PROMPT,
                prompt + _CORRECTION,
                max_tokens=self.output_tokens,
                temperature=0.0,
            )
            report = self.enforcer.validate(answer, id_map, source_texts)

        if (
            report.hallucination_rate > 0.5
            or (report.hallucination_rate + report.unverified_rate) > 0.5
        ):
            answer = _REFUSAL

        verification_status = status_from_legacy(
            total_claims=len(report.claims),
            hallucination_rate=report.hallucination_rate,
            unverified_rate=report.unverified_rate,
            invalid_citation_ids=report.invalid_citation_ids,
        )
        return SynthesisResult(
            answer=answer,
            claims=report.claims,
            sources=sources,
            source_map=id_map,
            schema_version=None,
            verification_status=verification_status,
            evidence_package_id=package.evidence_package_id,
            retrieval_debug={
                "input_items": input_items,
                "sources": len(sources),
                "citation_ids": len(id_map),
                "claims": len(report.claims),
                "invalid_citation_ids": report.invalid_citation_ids,
                "unverified_rate": report.unverified_rate,
                "path": "legacy",
                "retried": retried,
            },
            hallucination_rate=report.hallucination_rate,
            unverified_rate=report.unverified_rate,
        )

    def _needs_retry(self, report: EnforcementReport) -> bool:
        return (
            report.hallucination_rate + report.unverified_rate
        ) > self.hallucination_threshold or bool(report.invalid_citation_ids)


def _validate_document(obj: dict | None) -> tuple[SynthesisDocument | None, str | None]:
    if obj is None:
        return None, "no JSON object found"
    try:
        return SynthesisDocument.model_validate(obj), None
    except ValidationError as exc:
        return None, "; ".join(_summarize_error(error) for error in exc.errors()[:6])


def _summarize_error(error: Mapping[str, Any]) -> str:
    location = ".".join(str(part) for part in error.get("loc", ()))
    return f"{location}: {error.get('msg', 'invalid')}"


def _empty_refusal(*, input_items: int) -> SynthesisResult:
    return SynthesisResult(
        answer=_REFUSAL,
        retrieval_debug={"input_items": input_items, "sources": 0, "retried": False},
        hallucination_rate=0.0,
        unverified_rate=0.0,
        verification_status=classify_overall(
            total_claims=0, unsupported=0, unverified=0, has_unknown_citations=False
        ),
    )
