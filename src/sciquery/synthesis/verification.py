"""Tri-state claim verification (FR-036).

Replaces the previous binary refusal with ``verified`` / ``partial`` / ``failed``
per CLAIM-VERIFICATION.md. The overall state is derived from per-claim support:

- ``verified``: every material claim is supported (no unsupported, no merely
  cited-but-unverified claims, and no unknown citation ids);
- ``failed``: the unsupported (or unsupported+unverified) ratio exceeds the fail
  threshold, or there are no material claims to publish, or the verifier itself
  fails (fail closed);
- ``partial``: otherwise (some weak/uncited support below the fail threshold).

The versioned verifier also enforces V2 referential integrity: every cited
``source_id``/``span_id`` must exist in the frozen evidence package.
"""

from __future__ import annotations

from sciquery.synthesis.base import Claim
from sciquery.synthesis.enforcement import _content_words
from sciquery.synthesis.evidence import EvidencePackage
from sciquery.synthesis.schema import SynthesisDocument

VERIFIED = "verified"
PARTIAL = "partial"
FAILED = "failed"

# Fail when more than half the material claims are unsupported, or when the
# combined unsupported+unverified share exceeds half (mirrors the legacy refusal
# gate so behaviour is continuous with the text path).
FAIL_RATIO = 0.5
_SUPPORT_OVERLAP_THRESHOLD = 0.15


def classify_overall(
    *,
    total_claims: int,
    unsupported: int,
    unverified: int,
    has_unknown_citations: bool,
) -> str:
    """Aggregate per-claim outcomes into a tri-state overall status."""

    if total_claims == 0:
        return FAILED
    unsupported_ratio = unsupported / total_claims
    combined_ratio = (unsupported + unverified) / total_claims
    if unsupported_ratio > FAIL_RATIO or combined_ratio > FAIL_RATIO:
        return FAILED
    if unsupported == 0 and unverified == 0 and not has_unknown_citations:
        return VERIFIED
    return PARTIAL


def verify_document(
    document: SynthesisDocument,
    package: EvidencePackage,
) -> tuple[list[Claim], str, float, float, list[str]]:
    """Verify a versioned document against the frozen evidence package.

    Returns ``(claims, overall_status, unsupported_ratio, unverified_ratio,
    unknown_ids)``. Claims reuse the shared support vocabulary
    (``direct`` / ``cited_unverified`` / ``unsupported``) so downstream metrics
    and the UI treat both provider paths uniformly.
    """

    valid_spans = package.valid_span_ids()
    claims: list[Claim] = []
    unknown_ids: list[str] = []
    unsupported = 0
    unverified = 0

    for claim in document.claims:
        source_ids: list[str] = []
        claim_unknown = False
        supported_pairs: list[tuple[str, str]] = []
        for citation in claim.citations:
            source_ids.append(citation.source_id)
            known_spans = valid_spans.get(citation.source_id)
            if known_spans is None:
                claim_unknown = True
                if citation.source_id not in unknown_ids:
                    unknown_ids.append(citation.source_id)
                continue
            for span_id in citation.span_ids:
                if span_id in known_spans:
                    supported_pairs.append((citation.source_id, span_id))
                else:
                    claim_unknown = True
                    if span_id not in unknown_ids:
                        unknown_ids.append(span_id)

        if claim_unknown or not supported_pairs:
            status = "unsupported"
            unsupported += 1
        elif _has_span_overlap(claim.text, supported_pairs, package):
            status = "direct"
        else:
            status = "cited_unverified"
            unverified += 1

        claims.append(
            Claim(claim=claim.text, source_ids=sorted(set(source_ids)), support_status=status)
        )

    total = len(claims)
    overall = classify_overall(
        total_claims=total,
        unsupported=unsupported,
        unverified=unverified,
        has_unknown_citations=bool(unknown_ids),
    )
    unsupported_ratio = unsupported / total if total else 0.0
    unverified_ratio = unverified / total if total else 0.0
    return claims, overall, unsupported_ratio, unverified_ratio, unknown_ids


def _has_span_overlap(
    text: str,
    pairs: list[tuple[str, str]],
    package: EvidencePackage,
) -> bool:
    claim_tokens = _content_words(text)
    if not claim_tokens:
        return False
    for source_id, span_id in pairs:
        span_text = package.span_text(source_id, span_id)
        if not span_text:
            continue
        span_tokens = _content_words(span_text)
        if not span_tokens:
            continue
        overlap = len(claim_tokens & span_tokens) / len(claim_tokens | span_tokens)
        if overlap >= _SUPPORT_OVERLAP_THRESHOLD:
            return True
    return False


def status_from_legacy(
    *,
    total_claims: int,
    hallucination_rate: float,
    unverified_rate: float,
    invalid_citation_ids: list[str],
) -> str:
    """Map the legacy text-path enforcement report onto the tri-state status."""

    unsupported = round(hallucination_rate * total_claims)
    unverified = round(unverified_rate * total_claims)
    return classify_overall(
        total_claims=total_claims,
        unsupported=unsupported,
        unverified=unverified,
        has_unknown_citations=bool(invalid_citation_ids),
    )
