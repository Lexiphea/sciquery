from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from sciquery.retrieval.base import BaseRetriever, RetrievalMode
from sciquery.synthesis.base import BaseLLMProvider

_TOKEN_RE = re.compile(r"[a-z][a-z0-9-]+")
_STOPWORDS = {
    "about",
    "after",
    "also",
    "among",
    "and",
    "are",
    "based",
    "between",
    "from",
    "into",
    "that",
    "the",
    "their",
    "this",
    "using",
    "with",
}


def run_self_consistency(
    papers: Sequence[dict[str, Any]],
    retriever: BaseRetriever,
    *,
    llm_provider: BaseLLMProvider | None = None,
    sample_size: int = 50,
    mode: RetrievalMode = RetrievalMode.hybrid,
    k: int = 10,
    seed: int = 13,
) -> dict[str, Any]:
    candidates = [paper for paper in papers if paper.get("abstract")]
    sampled = _sample(candidates, sample_size, seed)
    per_query: dict[str, dict[str, Any]] = {}
    reciprocal_ranks: list[float] = []
    hits = {1: 0, 5: 0, 10: 0}

    for paper in sampled:
        paper_id = str(paper.get("paper_id") or paper.get("id"))
        abstract = str(paper["abstract"])
        query = generate_self_consistency_query(paper, llm_provider=llm_provider)
        items = retriever.retrieve(query, mode=mode, top_k=max(k, 10))
        ranked = [item.paper_id for item in items]
        rank = _rank_of(paper_id, ranked)
        reciprocal = 1.0 / rank if rank is not None else 0.0
        reciprocal_ranks.append(reciprocal)
        for cutoff in hits:
            hits[cutoff] += int(rank is not None and rank <= cutoff)
        per_query[paper_id] = {
            "query": query,
            "abstract": abstract,
            "ranked_doc_ids": ranked,
            "rank": rank,
            "reciprocal_rank": reciprocal,
        }

    total = len(sampled)
    metrics = {
        "top_1_rate": hits[1] / total if total else 0.0,
        "top_5_rate": hits[5] / total if total else 0.0,
        "top_10_rate": hits[10] / total if total else 0.0,
        "mrr": sum(reciprocal_ranks) / total if total else 0.0,
        "num_queries": total,
    }
    return {"metrics": metrics, "per_query": per_query}


def generate_self_consistency_query(
    paper: dict[str, Any],
    *,
    llm_provider: BaseLLMProvider | None = None,
) -> str:
    abstract = str(paper.get("abstract") or "")
    if llm_provider is not None:
        prompt = (
            "Generate one concise natural-language literature search query for this abstract. "
            f"Do not mention the paper title.\n\nAbstract:\n{abstract}"
        )
        try:
            query = llm_provider.complete(
                "Generate retrieval queries from paper abstracts.",
                prompt,
                max_tokens=80,
                temperature=0.0,
            ).strip()
            if query:
                return query
        except Exception:
            pass
    return fallback_query_from_abstract(abstract)


def fallback_query_from_abstract(abstract: str, max_terms: int = 8) -> str:
    tokens = [
        token
        for token in _TOKEN_RE.findall(abstract.lower())
        if len(token) > 3 and token not in _STOPWORDS
    ]
    counts = Counter(tokens)
    ranked = sorted(counts, key=lambda token: (-counts[token], tokens.index(token), token))
    return " ".join(ranked[:max_terms]) or abstract.strip().split(".", 1)[0]


def _sample(papers: Sequence[dict[str, Any]], sample_size: int, seed: int) -> list[dict[str, Any]]:
    if sample_size <= 0 or len(papers) <= sample_size:
        return list(papers)
    rng = random.Random(seed)
    return [papers[index] for index in sorted(rng.sample(range(len(papers)), sample_size))]


def _rank_of(paper_id: str, ranked: Sequence[str]) -> int | None:
    for index, candidate in enumerate(ranked, 1):
        if candidate == paper_id:
            return index
    return None
