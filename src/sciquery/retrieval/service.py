from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any

import numpy as np

from sciquery.embedding.base import BaseEmbedder
from sciquery.errors import ComponentUnavailable
from sciquery.graph.base import BaseKnowledgeGraph
from sciquery.graph.knowledge_graph import CITES
from sciquery.graph.queries import find_bridges
from sciquery.graph.ranking import GraphRankingSignals
from sciquery.index.base import BaseKeywordIndex
from sciquery.index.manager import IndexManager
from sciquery.retrieval.base import BaseRetriever, RetrievalMode, RetrievedItem
from sciquery.retrieval.fusion import diversify, fuse, normalize_scores

MetadataLookup = Callable[[str], dict[str, Any] | None]
ChunkLookup = Callable[[str], dict[str, Any] | None]
CitationContextLookup = Callable[[str], dict[str, Any] | None]

DEFAULT_FUSION_WEIGHTS = {"semantic": 0.5, "bm25": 0.2, "graph": 0.3}


class Retriever(BaseRetriever):
    def __init__(
        self,
        *,
        embedder: BaseEmbedder,
        index_manager: IndexManager,
        bm25: BaseKeywordIndex | None = None,
        tfidf: BaseKeywordIndex | None = None,
        general_embedder: BaseEmbedder | None = None,
        graph: BaseKnowledgeGraph | None = None,
        metadata_lookup: MetadataLookup | None = None,
        chunk_lookup: ChunkLookup | None = None,
        citation_context_lookup: CitationContextLookup | None = None,
        reranker: Any | None = None,
        fusion_weights: Mapping[str, float] | None = None,
        overfetch_factor: int = 4,
        max_per_paper: int = 2,
        current_year: int | None = None,
    ) -> None:
        self.embedder = embedder
        self.index_manager = index_manager
        self.bm25 = bm25
        self.tfidf = tfidf
        self.general_embedder = general_embedder
        self.graph = graph
        self.metadata_lookup = metadata_lookup or (lambda _paper_id: None)
        self.chunk_lookup = chunk_lookup or (lambda _chunk_id: None)
        self.citation_context_lookup = citation_context_lookup or (lambda _context_id: None)
        self.reranker = reranker
        self.fusion_weights = dict(fusion_weights or DEFAULT_FUSION_WEIGHTS)
        self.overfetch_factor = max(1, overfetch_factor)
        self.max_per_paper = max(1, max_per_paper)
        self.current_year = current_year or datetime.now(UTC).year

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode,
        top_k: int = 10,
        filters: dict | None = None,
        max_hops: int = 2,
    ) -> list[RetrievedItem]:
        if top_k <= 0:
            return []

        mode = RetrievalMode(mode)
        fetch_k = max(top_k * self.overfetch_factor, top_k)

        if mode == RetrievalMode.semantic_only:
            items = self._semantic_items(query, fetch_k)
            return self._finish(items, top_k, filters)
        if mode == RetrievalMode.baseline_bm25:
            items = self._bm25_items(query, fetch_k)
            return self._finish(items, top_k, filters)
        if mode == RetrievalMode.baseline_tfidf:
            items = self._tfidf_items(query, fetch_k)
            return self._finish(items, top_k, filters)
        if mode == RetrievalMode.baseline_dense_general:
            items = self._general_dense_items(query, fetch_k)
            return self._finish(items, top_k, filters)
        if mode == RetrievalMode.citation_only:
            items = self._citation_only_items(query, fetch_k, max_hops=max_hops)
            return self._finish(items, top_k, filters)
        if mode == RetrievalMode.graph_expanded:
            items = self._graph_expanded_items(query, fetch_k, max_hops=max_hops)
            items = self._rerank_if_enabled(query, items, fetch_k)
            return self._finish(items, top_k, filters)
        if mode == RetrievalMode.ablation_no_graph:
            items = self._hybrid_items(
                query, fetch_k, include_graph=False, rerank=True, max_hops=max_hops
            )
            return self._finish(items, top_k, filters)
        if mode == RetrievalMode.ablation_no_reranker:
            items = self._hybrid_items(
                query, fetch_k, include_graph=True, rerank=False, max_hops=max_hops
            )
            return self._finish(items, top_k, filters)

        items = self._hybrid_items(
            query, fetch_k, include_graph=True, rerank=True, max_hops=max_hops
        )
        return self._finish(items, top_k, filters)

    def _semantic_items(self, query: str, k: int) -> list[RetrievedItem]:
        vector = self.embedder.embed_query(query)
        results = self.index_manager.search_chunks(vector, k)
        if results:
            return [self._chunk_item(chunk_id, score, "semantic") for chunk_id, score in results]

        paper_results = self.index_manager.search_papers(vector, k)
        return [
            self._paper_item(
                paper_id,
                score,
                {"semantic": score},
                "semantic match on abstract",
            )
            for paper_id, score in paper_results
        ]

    def _bm25_items(self, query: str, k: int) -> list[RetrievedItem]:
        if self.bm25 is None:
            return []
        return [
            self._keyword_item(doc_id, score, "bm25")
            for doc_id, score in self.bm25.search(query, k)
        ]

    def _tfidf_items(self, query: str, k: int) -> list[RetrievedItem]:
        if self.tfidf is None:
            raise ComponentUnavailable("TF-IDF baseline index is not available.")
        if _keyword_index_is_empty(self.tfidf):
            raise ComponentUnavailable("TF-IDF baseline index is empty.")
        return [
            self._keyword_item(doc_id, score, "tfidf")
            for doc_id, score in self.tfidf.search(query, k)
        ]

    def _general_dense_items(self, query: str, k: int) -> list[RetrievedItem]:
        if self.general_embedder is None:
            raise ComponentUnavailable("General dense baseline embedder is not available.")
        if self.index_manager.namespaces["general_papers"].index.count == 0:
            raise ComponentUnavailable("General dense baseline index is empty.")
        vector = self.general_embedder.embed_query(query)
        return [
            self._paper_item(
                paper_id,
                score,
                {"general_dense": score},
                "general-purpose dense match on abstract",
            )
            for paper_id, score in self.index_manager.search_general_papers(vector, k)
        ]

    def _citation_only_items(self, query: str, k: int, *, max_hops: int) -> list[RetrievedItem]:
        if self.graph is None:
            return []
        seeds = self._semantic_items(query, k)
        seed_ids = self._seed_paper_ids(seeds)
        candidates = self._citation_candidates(seed_ids, max_hops=max_hops)
        graph_scores = self._graph_scores(query, candidates, seed_ids, {})
        return [
            self._paper_item(
                paper_id,
                graph_scores.get(paper_id, 0.0),
                {"graph": graph_scores.get(paper_id, 0.0)},
                self._citation_explanation(paper_id, seed_ids),
            )
            for paper_id in sorted(
                candidates,
                key=lambda item: graph_scores.get(item, 0.0),
                reverse=True,
            )
        ]

    def _graph_expanded_items(self, query: str, k: int, *, max_hops: int) -> list[RetrievedItem]:
        seeds = self._semantic_items(query, k)
        if self.graph is None:
            return seeds

        seed_ids = self._seed_paper_ids(seeds)
        semantic_scores = self._paper_semantic_scores(seeds)
        expanded = self._graph_expansion(seed_ids, max_hops=max_hops)
        candidates = list(dict.fromkeys([*seed_ids, *expanded]))
        graph_scores = self._graph_scores(query, candidates, seed_ids, semantic_scores)
        graph_items = [
            self._paper_item(
                paper_id,
                graph_scores.get(paper_id, 0.0),
                {
                    "semantic": semantic_scores.get(paper_id, 0.0),
                    "graph": graph_scores.get(paper_id, 0.0),
                },
                self._graph_explanation(paper_id, seed_ids),
            )
            for paper_id in candidates
            if paper_id not in semantic_scores
        ]
        merged = self._merge_items([*seeds, *graph_items], self.fusion_weights)
        return sorted(merged, key=lambda item: item.score, reverse=True)

    def _hybrid_items(
        self,
        query: str,
        k: int,
        *,
        include_graph: bool,
        rerank: bool,
        max_hops: int,
    ) -> list[RetrievedItem]:
        semantic = self._semantic_items(query, k)
        bm25 = self._bm25_items(query, k)
        graph_items: list[RetrievedItem] = []
        if include_graph and self.graph is not None:
            seed_ids = self._seed_paper_ids(semantic)
            semantic_scores = self._paper_semantic_scores(semantic)
            candidates = self._graph_expansion(seed_ids, max_hops=max_hops)
            graph_scores = self._graph_scores(query, candidates, seed_ids, semantic_scores)
            graph_items = [
                self._paper_item(
                    paper_id,
                    graph_scores.get(paper_id, 0.0),
                    {"graph": graph_scores.get(paper_id, 0.0)},
                    self._graph_explanation(paper_id, seed_ids),
                )
                for paper_id in candidates
            ]

        items = self._merge_items([*semantic, *bm25, *graph_items], self.fusion_weights)
        items = sorted(items, key=lambda item: item.score, reverse=True)
        if rerank:
            items = self._rerank_if_enabled(query, items, k)
        return items

    def _rerank_if_enabled(
        self,
        query: str,
        items: list[RetrievedItem],
        top_k: int,
    ) -> list[RetrievedItem]:
        if self.reranker is None:
            return items
        return self.reranker.rerank(query, items, top_k)

    def _merge_items(
        self,
        items: list[RetrievedItem],
        weights: Mapping[str, float],
    ) -> list[RetrievedItem]:
        grouped: dict[tuple[str, str | None], RetrievedItem] = {}
        for item in items:
            key = (item.paper_id, item.chunk_id)
            existing = grouped.get(key)
            if existing is None:
                grouped[key] = item.model_copy(
                    update={"score_breakdown": dict(item.score_breakdown)}
                )
                continue
            breakdown = {**existing.score_breakdown, **item.score_breakdown}
            explanation = existing.explanation or item.explanation
            grouped[key] = existing.model_copy(
                update={
                    "score_breakdown": breakdown,
                    "explanation": explanation,
                    "score": max(existing.score, item.score),
                }
            )

        merged = list(grouped.values())
        for component in ("semantic", "bm25", "graph"):
            component_items = [item for item in merged if component in item.score_breakdown]
            scores = normalize_scores([item.score_breakdown[component] for item in component_items])
            for item, score in zip(component_items, scores, strict=True):
                item.score_breakdown[component] = score

        scored = [
            item.model_copy(update={"score": fuse(item.score_breakdown, weights)})
            for item in merged
        ]
        return sorted(scored, key=lambda item: item.score, reverse=True)

    def _finish(
        self,
        items: list[RetrievedItem],
        top_k: int,
        filters: dict | None,
    ) -> list[RetrievedItem]:
        filtered = [item for item in items if self._matches_filters(item.paper_id, filters)]
        deduped = self._dedupe(filtered)
        return diversify(deduped, self.max_per_paper)[:top_k]

    def _dedupe(self, items: list[RetrievedItem]) -> list[RetrievedItem]:
        seen: set[tuple[str, str | None]] = set()
        deduped: list[RetrievedItem] = []
        for item in sorted(items, key=lambda result: result.score, reverse=True):
            key = (item.paper_id, item.chunk_id)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
        return deduped

    def _chunk_item(self, chunk_id: str, score: float, component: str) -> RetrievedItem:
        chunk = self._lookup_chunk(chunk_id)
        paper_id = str(chunk.get("paper_id") or chunk_id)
        section = str(chunk.get("section_name") or chunk.get("section") or "unknown section")
        return RetrievedItem(
            paper_id=paper_id,
            chunk_id=chunk_id,
            text=str(chunk.get("text") or self._paper_text(paper_id)),
            score=float(score),
            score_breakdown={component: float(score)},
            explanation=f"{component} match on {section}",
        )

    def _keyword_item(self, doc_id: str, score: float, component: str) -> RetrievedItem:
        chunk = self._lookup_chunk(doc_id)
        if chunk:
            paper_id = str(chunk.get("paper_id") or doc_id)
            section = str(chunk.get("section_name") or chunk.get("section") or "unknown section")
            return RetrievedItem(
                paper_id=paper_id,
                chunk_id=doc_id,
                text=str(chunk.get("text") or self._paper_text(paper_id)),
                score=float(score),
                score_breakdown={component: float(score)},
                explanation=f"keyword match on {section}",
            )
        return self._paper_item(doc_id, score, {component: score}, "keyword match on metadata")

    def _paper_item(
        self,
        paper_id: str,
        score: float,
        breakdown: dict[str, float],
        explanation: str,
    ) -> RetrievedItem:
        return RetrievedItem(
            paper_id=paper_id,
            text=self._paper_text(paper_id),
            score=float(score),
            score_breakdown={key: float(value) for key, value in breakdown.items()},
            explanation=explanation,
        )

    def _paper_text(self, paper_id: str) -> str:
        metadata = self.metadata_lookup(paper_id) or {}
        title = str(metadata.get("title") or paper_id)
        abstract = metadata.get("abstract")
        return f"{title}. {abstract}" if abstract else title

    def _lookup_chunk(self, chunk_id: str) -> dict[str, Any]:
        chunk = self.chunk_lookup(chunk_id)
        return dict(chunk or {})

    def _matches_filters(self, paper_id: str, filters: dict | None) -> bool:
        if not filters:
            return True
        metadata = self.metadata_lookup(paper_id) or {}
        year = metadata.get("year")
        if filters.get("year_min") is not None and (
            not isinstance(year, int) or year < filters["year_min"]
        ):
            return False
        if filters.get("year_max") is not None and (
            not isinstance(year, int) or year > filters["year_max"]
        ):
            return False
        if filters.get("venue") is not None and metadata.get("venue") != filters["venue"]:
            return False
        return not (
            filters.get("source") is not None and metadata.get("source") != filters["source"]
        )

    def _seed_paper_ids(self, items: list[RetrievedItem]) -> list[str]:
        return list(dict.fromkeys(item.paper_id for item in items))

    def _paper_semantic_scores(self, items: list[RetrievedItem]) -> dict[str, float]:
        scores: dict[str, float] = {}
        for item in items:
            score = item.score_breakdown.get("semantic", item.score)
            scores[item.paper_id] = max(scores.get(item.paper_id, float("-inf")), score)
        return {paper_id: score for paper_id, score in scores.items() if np.isfinite(score)}

    def _citation_candidates(self, seed_ids: list[str], *, max_hops: int) -> list[str]:
        if self.graph is None or max_hops <= 0:
            return []
        candidates: list[str] = []
        for seed_id in seed_ids:
            candidates.extend(self.graph.neighbors(seed_id, edge_types=[CITES], depth=max_hops))
        return [paper_id for paper_id in dict.fromkeys(candidates) if paper_id not in seed_ids]

    def _graph_expansion(self, seed_ids: list[str], *, max_hops: int) -> list[str]:
        if self.graph is None or not seed_ids:
            return []
        candidates = self._citation_candidates(seed_ids, max_hops=max_hops)
        if max_hops >= 2:
            candidates.extend(find_bridges(self.graph, seed_ids))  # type: ignore[arg-type]
        return [paper_id for paper_id in dict.fromkeys(candidates) if paper_id not in seed_ids]

    def _graph_scores(
        self,
        query: str,
        candidates: list[str],
        seed_ids: list[str],
        semantic_scores: Mapping[str, float],
    ) -> dict[str, float]:
        if self.graph is None or not candidates:
            return {}
        context_scores = self._citation_context_scores(query, candidates)
        signals = GraphRankingSignals(
            candidate_paper_ids=candidates,
            seed_paper_ids=seed_ids,
            graph=self.graph,  # type: ignore[arg-type]
            semantic_scores=semantic_scores,
            citation_context_scores=context_scores,
            current_year=self.current_year,
        )
        return signals.combine()

    def _citation_context_scores(self, query: str, candidates: list[str]) -> dict[str, float]:
        candidate_set = set(candidates)
        if not candidate_set:
            return {}
        try:
            results = self.index_manager.search_contexts(
                self.embedder.embed_query(query),
                max(len(candidates) * 4, 10),
            )
        except ValueError:
            return {}

        scores: dict[str, float] = {}
        for context_id, score in results:
            context = self.citation_context_lookup(context_id) or {}
            paper_id = _context_candidate_id(context, candidate_set)
            if paper_id is None:
                continue
            scores[paper_id] = max(scores.get(paper_id, 0.0), float(score))
        return scores

    def _citation_explanation(self, paper_id: str, seed_ids: list[str]) -> str:
        seed = self._first_connected_seed(paper_id, seed_ids)
        if seed is None:
            return "citation expansion"
        return f"expanded via citation from {self._paper_title(seed)}"

    def _graph_explanation(self, paper_id: str, seed_ids: list[str]) -> str:
        if self.graph is not None and paper_id in find_bridges(self.graph, seed_ids):  # type: ignore[arg-type]
            return "bridge paper"
        return self._citation_explanation(paper_id, seed_ids)

    def _first_connected_seed(self, paper_id: str, seed_ids: list[str]) -> str | None:
        if self.graph is None:
            return None
        for seed_id in seed_ids:
            if paper_id in self.graph.cites(seed_id) or paper_id in self.graph.cited_by(seed_id):
                return seed_id
        return seed_ids[0] if seed_ids else None

    def _paper_title(self, paper_id: str | None) -> str:
        if paper_id is None:
            return "seed paper"
        metadata = self.metadata_lookup(paper_id) or {}
        return str(metadata.get("title") or paper_id)


def _context_candidate_id(context: Mapping[str, Any], candidates: set[str]) -> str | None:
    for key in ("cited_paper_id", "citing_paper_id"):
        value = context.get(key)
        if isinstance(value, str) and value in candidates:
            return value
    return None


def _keyword_index_is_empty(index: BaseKeywordIndex) -> bool:
    doc_ids = getattr(index, "doc_ids", None)
    return doc_ids is not None and len(doc_ids) == 0
