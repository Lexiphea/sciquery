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

import logging

from sciquery.synthesis.base import Claim
from sciquery.synthesis.enforcement import _content_words
from sciquery.synthesis.evidence import EvidencePackage
from sciquery.synthesis.nli import NliScorer
from sciquery.synthesis.schema import SynthesisDocument

_logger = logging.getLogger(__name__)

VERIFIED = "verified"
PARTIAL = "partial"
FAILED = "failed"

# Fail when more than half the material claims are unsupported, or when the
# combined unsupported+unverified share exceeds half (mirrors the legacy refusal
# gate so behaviour is continuous with the text path).
FAIL_RATIO = 0.5
_SUPPORT_OVERLAP_THRESHOLD = 0.15

# Per-claim support vocabulary (shared with the legacy path).
_DIRECT = "direct"
_CITED_UNVERIFIED = "cited_unverified"
_UNSUPPORTED = "unsupported"


class LexicalSupport:
    """Conservative lexical (Jaccard content-word) per-claim support scorer.

    Any cited span whose content words overlap the claim above the threshold
    yields ``direct`` support; otherwise the claim is ``cited_unverified``. This
    is the default scorer and the fallback when NLI is unavailable, so a cited
    claim is never demoted to ``unsupported`` by the lexical path alone.
    """

    mode = "lexical"

    def __init__(self, threshold: float = _SUPPORT_OVERLAP_THRESHOLD) -> None:
        self.threshold = threshold
        self.degraded = False

    def classify(self, claim_text: str, span_texts: list[str]) -> str:
        return _DIRECT if self._has_overlap(claim_text, span_texts) else _CITED_UNVERIFIED

    def _has_overlap(self, claim_text: str, span_texts: list[str]) -> bool:
        claim_tokens = _content_words(claim_text)
        if not claim_tokens:
            return False
        for span_text in span_texts:
            span_tokens = _content_words(span_text)
            if not span_tokens:
                continue
            overlap = len(claim_tokens & span_tokens) / len(claim_tokens | span_tokens)
            if overlap >= self.threshold:
                return True
        return False


class NliSupport:
    """NLI entailment per-claim support scorer (CLAIM-VERIFICATION.md V4).

    Each claim (hypothesis) is scored against every cited span (premise) and the
    span with the highest entailment probability decides the outcome. Max-over-
    spans mirrors the lexical OR-semantics (one span may fully support a claim)
    and prevents an unrelated low-entailment span from masking a well-supported
    one, while bounding premise length for the cross-encoder.

    Bands: ``>= entailment_threshold`` -> ``direct``; within
    ``[partial_threshold, entailment_threshold)`` -> ``cited_unverified``; below
    ``partial_threshold`` -> ``unsupported`` (contradicted / insufficient). Any
    model load or scoring error degrades that claim to the lexical scorer and
    sets :attr:`degraded` so the result can flag the downgrade; NLI never crashes
    synthesis.
    """

    mode = "nli"

    def __init__(
        self,
        scorer: NliScorer,
        *,
        entailment_threshold: float,
        partial_threshold: float,
    ) -> None:
        self.scorer = scorer
        self.entailment_threshold = entailment_threshold
        self.partial_threshold = partial_threshold
        self._lexical = LexicalSupport()
        self.degraded = False

    def classify(self, claim_text: str, span_texts: list[str]) -> str:
        return self.classify_many([(claim_text, span_texts)])[0]

    def classify_many(self, claims: list[tuple[str, list[str]]]) -> list[str]:
        try:
            return self._classify_batch(claims)
        except Exception:  # noqa: BLE001 - retry claims separately before degrading.
            if not self.degraded:
                _logger.warning("NLI batch scoring failed; retrying per claim", exc_info=True)
            self.degraded = True
        classified = []
        for claim, spans in claims:
            try:
                classified.append(self._classify_batch([(claim, spans)])[0])
            except Exception:  # noqa: BLE001 - never crash synthesis; degrade this claim.
                classified.append(self._lexical.classify(claim, spans))
        return classified

    def _classify_batch(self, claims: list[tuple[str, list[str]]]) -> list[str]:
        pairs = [
            (span_text, claim_text)
            for claim_text, span_texts in claims
            for span_text in span_texts
        ]
        raw_scores = self.scorer.score_many(pairs)
        if len(raw_scores) != len(pairs):
            raise ValueError("NLI scorer returned the wrong number of scores")
        scores = iter(raw_scores)
        best_scores = [
            max((next(scores) for _span in span_texts), default=None)
            for _claim, span_texts in claims
        ]
        return [
            self._classify_score(best, claim, spans)
            for (claim, spans), best in zip(claims, best_scores, strict=True)
        ]

    def _classify_score(self, best: float | None, claim: str, spans: list[str]) -> str:
        if best is None:
            return self._lexical.classify(claim, spans)
        if best >= self.entailment_threshold:
            return _DIRECT
        if best >= self.partial_threshold:
            return _CITED_UNVERIFIED
        return _UNSUPPORTED


def build_claim_support(
    *,
    nli_enabled: bool,
    scorer: NliScorer | None,
    entailment_threshold: float,
    partial_threshold: float,
) -> LexicalSupport | NliSupport:
    if nli_enabled and scorer is not None:
        return NliSupport(
            scorer,
            entailment_threshold=entailment_threshold,
            partial_threshold=partial_threshold,
        )
    return LexicalSupport()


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
    support: LexicalSupport | NliSupport | None = None,
) -> tuple[list[Claim], str, float, float, list[str]]:
    """Verify a versioned document against the frozen evidence package.

    Returns ``(claims, overall_status, unsupported_ratio, unverified_ratio,
    unknown_ids)``. Claims reuse the shared support vocabulary
    (``direct`` / ``cited_unverified`` / ``unsupported``) so downstream metrics
    and the UI treat both provider paths uniformly.

    ``support`` is the per-claim support scorer; it defaults to the conservative
    lexical scorer so direct callers (and callers with NLI disabled) keep the
    original behaviour. An :class:`NliSupport` may be injected to score support
    via entailment. Referential integrity (V2) is always enforced here first:
    unknown/missing citation ids are ``unsupported`` before any scorer runs.
    """

    if support is None:
        support = LexicalSupport()
    valid_spans = package.valid_span_ids()
    unknown_ids: list[str] = []
    prepared: list[tuple[str, list[str], bool, bool, list[str]]] = []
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
        span_texts = [
            text
            for source_id, span_id in supported_pairs
            if (text := package.span_text(source_id, span_id))
        ]
        prepared.append(
            (claim.text, source_ids, claim_unknown, bool(supported_pairs), span_texts)
        )

    statuses = [_UNSUPPORTED] * len(prepared)
    eligible = [
        (index, claim_text, span_texts)
        for index, (claim_text, _source_ids, unknown, has_valid_span, span_texts) in enumerate(
            prepared
        )
        if not unknown and has_valid_span
    ]
    if isinstance(support, NliSupport):
        classified = support.classify_many(
            [(claim_text, span_texts) for _index, claim_text, span_texts in eligible]
        )
    else:
        classified = [support.classify(claim_text, spans) for _index, claim_text, spans in eligible]
    for (index, _claim_text, _span_texts), status in zip(eligible, classified, strict=True):
        statuses[index] = status

    unsupported = statuses.count(_UNSUPPORTED)
    unverified = statuses.count(_CITED_UNVERIFIED)
    claims = [
        Claim(claim=text, source_ids=sorted(set(source_ids)), support_status=status)
        for (text, source_ids, _unknown, _valid, _spans), status in zip(
            prepared, statuses, strict=True
        )
    ]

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
