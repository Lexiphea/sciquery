from __future__ import annotations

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
    word_score = {
        word: (degree[word] + frequency[word]) / frequency[word] for word in frequency
    }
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
) -> list[dict]:
    query = select(Citation).where(Citation.cited_paper_id.is_not(None)).order_by(
        Citation.created_at,
        Citation.citation_id,
    )
    if not require_introduction:
        query = query.limit(max_pairs)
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

    pairs: list[dict] = []
    for citation in citations:
        citing = papers.get(citation.citing_paper_id)
        query_text = citation.context_sentence
        if not query_text and citing is not None:
            query_text = " ".join(extract_key_phrases(citing.abstract or ""))
        if len(pairs) >= max_pairs:
            break
        if not query_text or not citation.cited_paper_id:
            continue
        pairs.append(
            {
                "query_id": citation.citation_id,
                "query": query_text,
                "relevant_paper_ids": [citation.cited_paper_id],
            }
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
    ) -> None:
        if pairs is None:
            if session is None:
                msg = "pairs or session is required"
                raise ValueError(msg)
            pairs = generate_citation_pairs(
                session,
                max_pairs=max_pairs,
                require_introduction=require_introduction,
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
            ranked_doc_ids = [item.paper_id for item in items]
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

        metrics = mean_aggregate(metric_rows)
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
