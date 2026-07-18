from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from sciquery.synthesis.base import SynthesisResult


def _support_bucket(status: str) -> str:
    normalized = status.strip().lower()
    if normalized in {"direct", "supported", "directly_supported"}:
        return "direct"
    if normalized in {"partial", "cited", "cited_unverified", "weak"}:
        return "cited_unverified"
    return "unsupported"


def _is_refused(answer: str) -> bool:
    normalized = answer.strip().lower()
    refusal_markers = (
        "cannot answer",
        "can't answer",
        "insufficient evidence",
        "not enough evidence",
    )
    return any(marker in normalized for marker in refusal_markers)


def evaluate_synthesis(results: list[SynthesisResult]) -> dict:
    if not results:
        return {
            "hallucination_rate": 0.0,
            "citation_validity_rate": 0.0,
            "support_distribution": {"direct": 0.0, "cited_unverified": 0.0, "unsupported": 0.0},
            "answers_refused": 0,
            "citation_completeness": 0.0,
            "source_coverage": 0.0,
        }

    hallucination_rates: list[float] = []
    valid_claims = 0
    claim_count = 0
    claims_with_citation = 0
    sources_total = 0
    sources_cited = 0
    support_counts: Counter[str] = Counter()
    refused = 0

    for result in results:
        valid_sources = _valid_source_ids(result)
        cited_ids: set[str] = set()
        unsupported = 0
        for claim in result.claims:
            claim_count += 1
            cited_ids.update(claim.source_ids)
            if claim.source_ids and all(
                source_id in valid_sources for source_id in claim.source_ids
            ):
                valid_claims += 1
            # Citation completeness (spec dimension 4): a material claim has
            # adequate support when at least one of its citations resolves to a
            # real source, even if it carries other invalid ids.
            if any(source_id in valid_sources for source_id in claim.source_ids):
                claims_with_citation += 1
            bucket = _support_bucket(claim.support_status)
            support_counts[bucket] += 1
            unsupported += int(bucket == "unsupported")
        # Source coverage (spec dimension 5): fraction of the provided evidence
        # sources actually cited by at least one claim.
        for index, source in enumerate(result.sources, start=1):
            sources_total += 1
            source_ids = {f"S{index}", source.paper_id}
            source_ids |= {
                alias
                for alias, paper_id in result.source_map.items()
                if paper_id == source.paper_id
            }
            if source_ids & cited_ids:
                sources_cited += 1
        if result.hallucination_rate is not None:
            hallucination_rates.append(result.hallucination_rate)
        elif result.claims:
            hallucination_rates.append(unsupported / len(result.claims))
        if _is_refused(result.answer) or (not result.claims and not result.sources):
            refused += 1

    total_support = sum(support_counts.values())
    return {
        "hallucination_rate": sum(hallucination_rates) / len(hallucination_rates)
        if hallucination_rates
        else 0.0,
        "citation_validity_rate": valid_claims / claim_count if claim_count else 0.0,
        "support_distribution": {
            bucket: support_counts[bucket] / total_support if total_support else 0.0
            for bucket in ("direct", "cited_unverified", "unsupported")
        },
        "answers_refused": refused,
        "citation_completeness": claims_with_citation / claim_count if claim_count else 0.0,
        "source_coverage": sources_cited / sources_total if sources_total else 0.0,
    }


def _valid_source_ids(result: SynthesisResult) -> set[str]:
    if result.source_map:
        return set(result.source_map) | set(result.source_map.values())
    citation_ids = {f"S{index}" for index, _source in enumerate(result.sources, start=1)}
    paper_ids = {source.paper_id for source in result.sources}
    return citation_ids | paper_ids


def fleiss_kappa(ratings_matrix: Sequence[Sequence[int]]) -> float:
    if not ratings_matrix:
        return 0.0
    rows = [list(row) for row in ratings_matrix]
    n_raters = sum(rows[0])
    if n_raters <= 1:
        return 0.0
    if any(sum(row) != n_raters for row in rows):
        msg = "each subject must have the same number of ratings"
        raise ValueError(msg)

    n_subjects = len(rows)
    n_categories = len(rows[0])
    p_j = [sum(row[j] for row in rows) / (n_subjects * n_raters) for j in range(n_categories)]
    p_i = [
        (sum(count * count for count in row) - n_raters) / (n_raters * (n_raters - 1))
        for row in rows
    ]
    p_bar = sum(p_i) / n_subjects
    p_e = sum(p * p for p in p_j)
    if p_e == 1.0:
        return 1.0
    return (p_bar - p_e) / (1.0 - p_e)
