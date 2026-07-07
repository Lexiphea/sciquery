"""Citation enforcement for synthesized answers."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from sciquery.synthesis.base import Claim

_CITATION_RE = re.compile(r"\[(S\d+)\]")
_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]*")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+")
_BOILERPLATE = {"in summary", "overall", "in conclusion"}
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "into",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "with",
}


class EnforcementReport(BaseModel):
    claims: list[Claim] = Field(default_factory=list)
    hallucination_rate: float = 0.0
    unverified_rate: float = 0.0
    invalid_citation_ids: list[str] = Field(default_factory=list)


class CitationEnforcer:
    def __init__(self, overlap_threshold: float = 0.15) -> None:
        self.overlap_threshold = overlap_threshold

    def split_claims(self, answer: str) -> list[str]:
        claims: list[str] = []
        for line in answer.splitlines():
            stripped = line.strip()
            if not stripped or _HEADING_RE.match(stripped) or _is_plain_heading(stripped):
                continue
            for sentence in _sentences(stripped):
                sentence = sentence.strip()
                if not sentence or sentence.endswith("?") or _is_boilerplate(sentence):
                    continue
                claims.append(sentence)
        return claims

    def extract_citations(self, sentence: str) -> list[str]:
        return _CITATION_RE.findall(sentence)

    def validate(
        self,
        answer: str,
        id_map: dict[str, str],
        sources_texts: dict[str, str],
    ) -> EnforcementReport:
        claims = self.split_claims(answer)
        invalid_ids: list[str] = []
        claim_models: list[Claim] = []
        unsupported = 0
        cited_unverified = 0
        for claim in claims:
            citation_ids = self.extract_citations(claim)
            invalid_for_claim = [
                citation_id for citation_id in citation_ids if citation_id not in id_map
            ]
            for citation_id in invalid_for_claim:
                if citation_id not in invalid_ids:
                    invalid_ids.append(citation_id)
            if not citation_ids or invalid_for_claim:
                status = "unsupported"
            elif self._has_overlap(claim, citation_ids, sources_texts):
                status = "direct"
            else:
                status = "cited_unverified"
            if status == "unsupported":
                unsupported += 1
            elif status == "cited_unverified":
                cited_unverified += 1
            claim_models.append(Claim(claim=claim, source_ids=citation_ids, support_status=status))

        rate = unsupported / len(claims) if claims else 0.0
        unverified_rate = cited_unverified / len(claims) if claims else 0.0
        return EnforcementReport(
            claims=claim_models,
            hallucination_rate=rate,
            unverified_rate=unverified_rate,
            invalid_citation_ids=invalid_ids,
        )

    def _has_overlap(
        self,
        claim: str,
        citation_ids: list[str],
        sources_texts: dict[str, str],
    ) -> bool:
        claim_tokens = _content_words(_CITATION_RE.sub("", claim))
        if not claim_tokens:
            return False
        for citation_id in citation_ids:
            source_tokens = _content_words(sources_texts.get(citation_id, ""))
            if not source_tokens:
                continue
            if len(claim_tokens & source_tokens) / len(claim_tokens | source_tokens) >= (
                self.overlap_threshold
            ):
                return True
        return False


def _sentences(line: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", line)
    return [part.strip() for part in parts if part.strip()]


def _is_plain_heading(line: str) -> bool:
    return line.endswith(":") and len(line.split()) <= 8


def _is_boilerplate(sentence: str) -> bool:
    normalized = sentence.strip().rstrip(".:").lower()
    return normalized in _BOILERPLATE


def _content_words(text: str) -> set[str]:
    return {
        word
        for word in (match.group(0).lower() for match in _WORD_RE.finditer(text))
        if len(word) > 2 and word not in _STOPWORDS
    }
