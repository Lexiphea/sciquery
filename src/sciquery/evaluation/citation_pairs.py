"""Benchmarks derived from resolved citation links."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from sciquery.evaluation.base import BaseBenchmark, EvalResult
from sciquery.evaluation.metrics import mean_aggregate, retrieval_metrics_at_k
from sciquery.models import Citation, Paper
from sciquery.retrieval.base import BaseRetriever, RetrievalMode

Clock = Callable[[], float]


def generate_citation_pairs(session: Session, max_pairs: int = 200) -> list[dict]:
    citations = session.scalars(
        select(Citation)
        .where(Citation.cited_paper_id.is_not(None))
        .order_by(Citation.created_at, Citation.citation_id)
        .limit(max_pairs)
    ).all()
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
        query = citation.context_sentence or (citing.abstract if citing else None)
        if not query or not citation.cited_paper_id:
            continue
        pairs.append(
            {
                "query_id": citation.citation_id,
                "query": query,
                "relevant_paper_ids": [citation.cited_paper_id],
            }
        )
    return pairs


class CitationPairsBenchmark(BaseBenchmark):
    def __init__(
        self,
        pairs: Sequence[dict] | None = None,
        session: Session | None = None,
        max_pairs: int = 200,
        benchmark_name: str = "citation_pairs",
        clock: Clock = time.monotonic,
    ) -> None:
        if pairs is None:
            if session is None:
                msg = "pairs or session is required"
                raise ValueError(msg)
            pairs = generate_citation_pairs(session, max_pairs=max_pairs)
        self.pairs = list(pairs)
        self.benchmark_name = benchmark_name
        self.clock = clock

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
        metrics["mean_latency_sec"] = sum(latencies) / len(latencies) if latencies else 0.0
        metrics["num_queries"] = float(len(self.pairs))
        return EvalResult(
            benchmark_name=self.benchmark_name,
            retrieval_mode=str(mode),
            metrics=metrics,
            per_query=per_query,
        )
