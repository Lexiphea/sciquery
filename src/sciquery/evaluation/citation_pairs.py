from __future__ import annotations

import logging
import re
import time
from collections import Counter
from collections.abc import Callable, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from sciquery.evaluation.base import BaseBenchmark, EvalResult
from sciquery.evaluation.citation_quality import bootstrap_ci
from sciquery.evaluation.metrics import mean_aggregate, retrieval_metrics_at_k
from sciquery.models import Citation, Paper
from sciquery.retrieval.base import BaseRetriever, RetrievalMode

Clock = Callable[[], float]

_WORD_RE = re.compile(r"[a-z0-9]+")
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
    "our",
    "that",
    "the",
    "their",
    "these",
    "this",
    "to",
    "using",
    "we",
    "with",
}


_MARKER_PATTERNS = (
    re.compile(r"\\[a-z]*cite[a-z]*\s*(?:\[[^\]]*\])?\s*\{[^}]*\}", re.IGNORECASE),
    re.compile(r"\[\s*\d{1,3}(?:\s*[-,–]\s*\d{1,3})*\s*\]"),
    re.compile(r"\([^()]*\b(?:19|20)\d{2}[a-z]?\b[^()]*\)"),
)
_DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s,;)\]]+", re.IGNORECASE)
_ARXIV_RE = re.compile(r"\b(?:arxiv:\s*)?\d{4}\.\d{4,5}(?:v\d+)?\b", re.IGNORECASE)
_MIN_QUERY_TOKENS = 3

logger = logging.getLogger(__name__)


def _title_is_maskable(title: str) -> bool:
    # Single-word titles are usually common words; masking them destroys the
    # query without removing meaningful leakage.
    return len(_WORD_RE.findall(title.lower())) >= 2


def _author_surnames(authors: object) -> list[str]:
    surnames: list[str] = []
    if not authors:
        return surnames
    items = authors if isinstance(authors, list) else [authors]
    for author in items:
        name = author.get("name", "") if isinstance(author, dict) else str(author)
        tokens = [token for token in re.split(r"[\s,]+", name) if token]
        if not tokens:
            continue
        surname = tokens[0] if "," in name else tokens[-1]
        cleaned = re.sub(r"[^A-Za-z-]", "", surname)
        if len(cleaned) >= 3:
            surnames.append(cleaned)
    return surnames


def mask_leakage(query_text: str, cited: object) -> str:
    """Strip cited-paper identity leakage from a citation-context query.

    Removes citation markers, DOIs, arXiv identifiers, the cited paper's verbatim
    title (when multi-word), and author surnames. Returns the collapsed remainder.
    """
    text = query_text or ""
    for pattern in _MARKER_PATTERNS:
        text = pattern.sub(" ", text)
    text = _DOI_RE.sub(" ", text)
    text = _ARXIV_RE.sub(" ", text)

    if cited is not None:
        doi = getattr(cited, "doi", None)
        if doi:
            text = re.sub(re.escape(str(doi)), " ", text, flags=re.IGNORECASE)
        arxiv_id = getattr(cited, "arxiv_id", None)
        if arxiv_id:
            text = re.sub(re.escape(str(arxiv_id)), " ", text, flags=re.IGNORECASE)
        title = (getattr(cited, "title", None) or "").strip()
        if title and _title_is_maskable(title):
            text = re.sub(re.escape(title), " ", text, flags=re.IGNORECASE)
        year = getattr(cited, "year", None)
        if year:
            text = re.sub(rf"\b{re.escape(str(year))}\b", " ", text)
        venue = (getattr(cited, "venue", None) or "").strip()
        if venue and _title_is_maskable(venue):
            text = re.sub(re.escape(venue), " ", text, flags=re.IGNORECASE)
        external_ids = getattr(cited, "external_ids", None) or {}
        if isinstance(external_ids, dict):
            for identifier in external_ids.values():
                if identifier:
                    text = re.sub(re.escape(str(identifier)), " ", text, flags=re.IGNORECASE)
        for surname in _author_surnames(getattr(cited, "authors", None)):
            text = re.sub(rf"\b{re.escape(surname)}\b", " ", text, flags=re.IGNORECASE)

    return re.sub(r"\s+", " ", text).strip()


def _is_leaky_or_short(masked: str, cited: object, min_tokens: int = _MIN_QUERY_TOKENS) -> bool:
    if len(_WORD_RE.findall(masked.lower())) < min_tokens:
        return True
    if cited is not None:
        normalized = masked.lower()
        title = (getattr(cited, "title", None) or "").strip().lower()
        if title and _title_is_maskable(title) and title in normalized:
            return True
        identifiers = [
            getattr(cited, "doi", None),
            getattr(cited, "arxiv_id", None),
            *((getattr(cited, "external_ids", None) or {}).values()),
        ]
        if any(str(identifier).lower() in normalized for identifier in identifiers if identifier):
            return True
        if any(
            re.search(rf"\b{re.escape(surname.lower())}\b", normalized)
            for surname in _author_surnames(getattr(cited, "authors", None))
        ):
            return True
    return False


def extract_key_phrases(text: str, max_phrases: int = 5) -> list[str]:
    candidates: list[tuple[str, ...]] = []
    current: list[str] = []
    for word in _WORD_RE.findall(text.lower()):
        if word in _STOPWORDS:
            if current:
                candidates.append(tuple(current[:4]))
                current = []
            continue
        current.append(word)
    if current:
        candidates.append(tuple(current[:4]))
    candidates = [candidate for candidate in candidates if candidate]
    if not candidates or max_phrases <= 0:
        return []

    frequency: Counter[str] = Counter()
    degree: Counter[str] = Counter()
    for candidate in candidates:
        frequency.update(candidate)
        for word in candidate:
            degree[word] += len(candidate) - 1
    word_score = {word: (degree[word] + frequency[word]) / frequency[word] for word in frequency}
    scored = [
        (" ".join(candidate), sum(word_score[word] for word in candidate), index)
        for index, candidate in enumerate(candidates)
    ]
    scored.sort(key=lambda item: (-item[1], item[2]))
    return [phrase for phrase, _score, _index in scored[:max_phrases]]


def generate_citation_pairs(
    session: Session,
    max_pairs: int = 200,
    require_introduction: bool = False,
    mask: bool = True,
) -> list[dict]:
    # Unbounded: mask-based rejection below happens after this query runs, so an
    # SQL-level limit here would silently shrink the accepted sample instead of
    # backfilling from later candidates.
    query = (
        select(Citation)
        .where(Citation.cited_paper_id.is_not(None))
        .order_by(
            Citation.created_at,
            Citation.citation_id,
        )
    )
    citations = session.scalars(query).all()
    if require_introduction:
        citations = [citation for citation in citations if _is_introduction(citation.section_name)]
    paper_ids = {citation.citing_paper_id for citation in citations} | {
        citation.cited_paper_id for citation in citations if citation.cited_paper_id
    }
    papers = {
        paper.paper_id: paper
        for paper in session.scalars(select(Paper).where(Paper.paper_id.in_(paper_ids))).all()
    }

    relationship_context_ids: dict[tuple[str, str], list[str]] = {}
    duplicate_context_ids: dict[str, list[str]] = {}
    for citation in citations:
        if citation.cited_paper_id:
            relationship_context_ids.setdefault(
                (citation.citing_paper_id, citation.cited_paper_id), []
            ).append(citation.citation_id)
        normalized_context = re.sub(r"\s+", " ", (citation.context_sentence or "").lower()).strip()
        if normalized_context:
            duplicate_context_ids.setdefault(normalized_context, []).append(citation.citation_id)

    pairs: list[dict] = []
    rejected = 0
    for citation in citations:
        if len(pairs) >= max_pairs:
            break
        citing = papers.get(citation.citing_paper_id)
        query_text = citation.context_sentence
        if not query_text and citing is not None:
            query_text = " ".join(extract_key_phrases(citing.abstract or ""))
        if not query_text or not citation.cited_paper_id:
            rejected += 1
            continue
        if mask:
            cited = papers.get(citation.cited_paper_id)
            query_text = mask_leakage(query_text, cited)
            if _is_leaky_or_short(query_text, cited):
                rejected += 1
                continue
        pairs.append(
            {
                "query_id": citation.citation_id,
                "query": query_text,
                "citing_paper_id": citation.citing_paper_id,
                "relevant_paper_ids": [citation.cited_paper_id],
                "held_out_context_ids": list(
                    dict.fromkeys(
                        [
                            *relationship_context_ids[
                                (citation.citing_paper_id, citation.cited_paper_id)
                            ],
                            *duplicate_context_ids.get(
                                re.sub(
                                    r"\s+", " ", (citation.context_sentence or "").lower()
                                ).strip(),
                                [],
                            ),
                        ]
                    )
                ),
            }
        )
    if rejected:
        logger.info(
            "generate_citation_pairs: rejected %d of %d candidate citations "
            "(accepted %d, max_pairs=%d)",
            rejected,
            len(citations),
            len(pairs),
            max_pairs,
        )
    return pairs


def _is_introduction(section_name: str | None) -> bool:
    if not section_name:
        return False
    normalized = section_name.strip().casefold()
    return "introduction" in normalized or normalized.startswith("intro")


class CitationPairsBenchmark(BaseBenchmark):
    def __init__(
        self,
        pairs: Sequence[dict] | None = None,
        session: Session | None = None,
        max_pairs: int = 200,
        benchmark_name: str = "citation_pairs",
        clock: Clock = time.monotonic,
        ci_seed: int = 13,
        require_introduction: bool = False,
        mask: bool = True,
    ) -> None:
        if pairs is None:
            if session is None:
                msg = "pairs or session is required"
                raise ValueError(msg)
            pairs = generate_citation_pairs(
                session,
                max_pairs=max_pairs,
                require_introduction=require_introduction,
                mask=mask,
            )
        self.pairs = list(pairs)
        self.benchmark_name = benchmark_name
        self.clock = clock
        self.ci_seed = ci_seed

    def run(self, retriever: BaseRetriever, mode: RetrievalMode, k: int = 10) -> EvalResult:
        per_query: dict[str, dict] = {}
        metric_rows: dict[str, dict[str, float]] = {}
        latencies: list[float] = []

        for pair in self.pairs:
            query_id = str(pair["query_id"])
            start = self.clock()
            items = retriever.retrieve(str(pair["query"]), mode=mode, top_k=k)
            latency = max(0.0, self.clock() - start)
            ranked_doc_ids = list(dict.fromkeys(item.paper_id for item in items))
            qrels = {paper_id: 1 for paper_id in pair["relevant_paper_ids"]}
            scores = retrieval_metrics_at_k(ranked_doc_ids, qrels, k)
            latencies.append(latency)
            metric_rows[query_id] = scores
            per_query[query_id] = {
                **scores,
                "query": pair["query"],
                "ranked_doc_ids": ranked_doc_ids,
                "relevant_paper_ids": list(pair["relevant_paper_ids"]),
                "latency_sec": latency,
            }

        metrics: dict[str, float | tuple[float, float]] = dict(mean_aggregate(metric_rows))
        metrics["ndcg_ci95"] = bootstrap_ci(
            [row.get("ndcg_at_k", 0.0) for row in metric_rows.values()],
            seed=self.ci_seed,
        )
        metrics["mrr_ci95"] = bootstrap_ci(
            [row.get("mrr", 0.0) for row in metric_rows.values()],
            seed=self.ci_seed,
        )
        metrics["mean_latency_sec"] = sum(latencies) / len(latencies) if latencies else 0.0
        metrics["num_queries"] = float(len(self.pairs))
        return EvalResult(
            benchmark_name=self.benchmark_name,
            retrieval_mode=str(mode),
            metrics=metrics,
            per_query=per_query,
        )
