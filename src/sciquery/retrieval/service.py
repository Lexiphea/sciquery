from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

import numpy as np

from sciquery.embedding.base import BaseEmbedder
from sciquery.errors import ComponentUnavailable
from sciquery.graph.base import BaseKnowledgeGraph
from sciquery.graph.knowledge_graph import CITES, SEMANTICALLY_SIMILAR_TO
from sciquery.graph.queries import find_bridges
from sciquery.graph.ranking import GraphRankingSignals
from sciquery.index.base import BaseKeywordIndex
from sciquery.index.manager import IndexManager
from sciquery.retrieval.base import (
    BaseRetriever,
    ModePolicy,
    RetrievalMode,
    RetrievalReport,
    RetrievedItem,
    default_policy,
)
from sciquery.retrieval.fusion import (
    aggregate_paper_score,
    best_source_ranks,
    diversify,
    rank_channels,
    reciprocal_rank_fusion,
)

MetadataLookup = Callable[[str], dict[str, Any] | None]
ChunkLookup = Callable[[str], dict[str, Any] | None]
CitationContextLookup = Callable[[str], dict[str, Any] | None]

# RRF channel weights (ADR-008): raw scores are uncalibrated, so weights bias
# reciprocal ranks rather than raw scores. Default to 1.0-equivalent bias.
DEFAULT_FUSION_WEIGHTS = {"semantic": 0.5, "bm25": 0.2, "graph": 0.3}
SEMANTIC_EDGE_DISCOUNT = 0.7
_FUSION_CHANNELS = ("semantic", "bm25", "graph")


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
        parallel_channels: bool = True,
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
        self.parallel_channels = parallel_channels

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode,
        top_k: int = 10,
        filters: dict | None = None,
        max_hops: int = 2,
        policy: ModePolicy | None = None,
    ) -> list[RetrievedItem]:
        items, _report = self.retrieve_with_diagnostics(
            query, mode, top_k=top_k, filters=filters, max_hops=max_hops, policy=policy
        )
        return items

    def retrieve_with_diagnostics(
        self,
        query: str,
        mode: RetrievalMode,
        top_k: int = 10,
        filters: dict | None = None,
        max_hops: int = 2,
        policy: ModePolicy | None = None,
    ) -> tuple[list[RetrievedItem], RetrievalReport]:
        report = RetrievalReport()
        if top_k <= 0:
            return [], report

        mode = RetrievalMode(mode)
        resolved = policy or default_policy(max_hops)
        fetch_k = self._fetch_k(top_k, resolved)
        hops = resolved.graph_depth

        if mode == RetrievalMode.semantic_only:
            with report.stage("semantic"):
                items = self._semantic_items(query, fetch_k, filters)
        elif mode == RetrievalMode.baseline_bm25:
            with report.stage("sparse"):
                items = self._bm25_items(query, fetch_k, filters)
        elif mode == RetrievalMode.baseline_tfidf:
            with report.stage("sparse"):
                items = self._tfidf_items(query, fetch_k, filters)
        elif mode == RetrievalMode.baseline_dense_general:
            with report.stage("semantic"):
                items = self._general_dense_items(query, fetch_k, filters)
        elif mode == RetrievalMode.citation_only:
            items = self._citation_only_items(
                query, fetch_k, resolved, report, filters, max_hops=hops
            )
        elif mode == RetrievalMode.graph_expanded:
            items = self._graph_expanded_items(
                query, fetch_k, resolved, report, filters, max_hops=hops
            )
            items = self._rerank_if_enabled(query, items, resolved, report)
        elif mode == RetrievalMode.ablation_no_graph:
            items = self._hybrid_items(
                query,
                fetch_k,
                resolved,
                report,
                filters,
                include_graph=False,
                rerank=True,
                max_hops=hops,
            )
        elif mode == RetrievalMode.ablation_no_reranker:
            items = self._hybrid_items(
                query,
                fetch_k,
                resolved,
                report,
                filters,
                include_graph=True,
                rerank=False,
                max_hops=hops,
            )
        else:
            items = self._hybrid_items(
                query,
                fetch_k,
                resolved,
                report,
                filters,
                include_graph=True,
                rerank=True,
                max_hops=hops,
            )

        report.candidate_counts["fused"] = len(items)
        final = self._finish(items, top_k, filters)
        # A filtered query that cannot fill top_k means the filter admitted fewer
        # matches than requested (selectivity short-fill), not that ANN dropped
        # reachable matches -- surface it so callers can distinguish the two.
        if filters and len(final) < top_k:
            report.degrade("filtered_results_incomplete")
        return final, report

    def _fetch_k(self, top_k: int, policy: ModePolicy) -> int:
        if policy.candidate_k is not None:
            return max(policy.candidate_k, top_k)
        return max(top_k * self.overfetch_factor, top_k)

    def _semantic_items(
        self, query: str, k: int, filters: dict | None = None
    ) -> list[RetrievedItem]:
        vector = self.embedder.embed_query(query)
        results = self.index_manager.search_chunks(
            vector, k, allow_ids=self._chunk_predicate(filters)
        )
        if results:
            return [self._chunk_item(chunk_id, score, "semantic") for chunk_id, score in results]

        paper_results = self.index_manager.search_papers(
            vector, k, allow_ids=self._paper_predicate(filters)
        )
        return [
            self._paper_item(
                paper_id,
                score,
                {"semantic": score},
                "semantic match on abstract",
            )
            for paper_id, score in paper_results
        ]

    def _bm25_items(self, query: str, k: int, filters: dict | None = None) -> list[RetrievedItem]:
        if self.bm25 is None:
            return []
        # BM25 scores the whole corpus, so it has no ANN candidate-exploration
        # step to lose filtered matches in; overfetching then post-filtering in
        # ``_finish`` (paper-level) recovers full top-k under selective filters.
        fetch = k * self.overfetch_factor if filters else k
        return [
            self._keyword_item(doc_id, score, "bm25")
            for doc_id, score in self.bm25.search(query, fetch)
        ]

    def _tfidf_items(self, query: str, k: int, filters: dict | None = None) -> list[RetrievedItem]:
        if self.tfidf is None:
            raise ComponentUnavailable("TF-IDF baseline index is not available.")
        if _keyword_index_is_empty(self.tfidf):
            raise ComponentUnavailable("TF-IDF baseline index is empty.")
        fetch = k * self.overfetch_factor if filters else k
        return [
            self._keyword_item(doc_id, score, "tfidf")
            for doc_id, score in self.tfidf.search(query, fetch)
        ]

    def _general_dense_items(
        self, query: str, k: int, filters: dict | None = None
    ) -> list[RetrievedItem]:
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
            for paper_id, score in self.index_manager.search_general_papers(
                vector, k, allow_ids=self._paper_predicate(filters)
            )
        ]

    def _citation_only_items(
        self,
        query: str,
        k: int,
        policy: ModePolicy,
        report: RetrievalReport,
        filters: dict | None = None,
        *,
        max_hops: int,
    ) -> list[RetrievedItem]:
        if self.graph is None:
            report.degrade("graph_unavailable")
            return []
        with report.stage("semantic"):
            seeds = self._semantic_items(query, k, filters)
        seed_ids = self._seed_paper_ids(seeds)
        with report.stage("graph"):
            candidates = self._citation_candidates(seed_ids, policy, report, max_hops=max_hops)
            candidates = self._filter_candidates(candidates, filters)
            graph_scores = self._graph_scores(query, candidates, seed_ids, {})
        report.candidate_counts["graph"] = len(candidates)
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

    def _graph_expanded_items(
        self,
        query: str,
        k: int,
        policy: ModePolicy,
        report: RetrievalReport,
        filters: dict | None = None,
        *,
        max_hops: int,
    ) -> list[RetrievedItem]:
        with report.stage("semantic"):
            seeds = self._semantic_items(query, k, filters)
        if self.graph is None:
            report.degrade("graph_unavailable")
            return seeds

        seed_ids = self._seed_paper_ids(seeds)
        semantic_scores = self._paper_semantic_scores(seeds)
        with report.stage("graph"):
            expanded = self._graph_expansion(seed_ids, policy, report, max_hops=max_hops)
            citation_reachable = self._citation_reachable(seed_ids, max_hops)
            expanded = self._filter_candidates(expanded, filters)
            candidates = list(dict.fromkeys([*seed_ids, *expanded]))
            graph_scores = self._graph_scores(
                query,
                candidates,
                seed_ids,
                semantic_scores,
                citation_reachable=citation_reachable,
            )
        report.candidate_counts["graph"] = len(expanded)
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
        with report.stage("fusion"):
            merged = self._merge_items([*seeds, *graph_items], self.fusion_weights)
        return merged

    def _hybrid_items(
        self,
        query: str,
        k: int,
        policy: ModePolicy,
        report: RetrievalReport,
        filters: dict | None = None,
        *,
        include_graph: bool,
        rerank: bool,
        max_hops: int,
    ) -> list[RetrievedItem]:
        # Dense and sparse are independent channels; run them concurrently
        # (FR-003). hnswlib/numpy release the GIL, so a thread pool overlaps
        # their latency. Assembly order stays fixed for deterministic fusion.
        channel_results = self._run_channels(
            {
                "semantic": lambda: self._semantic_items(query, k, filters),
                "sparse": lambda: self._bm25_items(query, k, filters),
            },
            report,
        )
        semantic = channel_results["semantic"]
        bm25 = channel_results["sparse"]
        report.candidate_counts["semantic"] = len(semantic)
        report.candidate_counts["sparse"] = len(bm25)
        if include_graph and self.bm25 is None:
            report.degrade("sparse_unavailable")

        graph_items: list[RetrievedItem] = []
        if include_graph and self.graph is not None:
            seed_ids = self._seed_paper_ids(semantic)
            semantic_scores = self._paper_semantic_scores(semantic)
            with report.stage("graph"):
                candidates = self._graph_expansion(seed_ids, policy, report, max_hops=max_hops)
                citation_reachable = self._citation_reachable(seed_ids, max_hops)
                candidates = self._filter_candidates(candidates, filters)
                candidates = self._gate_graph_only(query, candidates, semantic_scores, policy)
                graph_scores = self._graph_scores(
                    query,
                    candidates,
                    seed_ids,
                    semantic_scores,
                    citation_reachable=citation_reachable,
                )
            report.candidate_counts["graph"] = len(candidates)
            graph_items = [
                self._paper_item(
                    paper_id,
                    graph_scores.get(paper_id, 0.0),
                    {"graph": graph_scores.get(paper_id, 0.0)},
                    self._graph_explanation(paper_id, seed_ids),
                )
                for paper_id in candidates
            ]
        elif include_graph:
            report.degrade("graph_unavailable")

        with report.stage("fusion"):
            items = self._merge_items([*semantic, *bm25, *graph_items], self.fusion_weights)
        if rerank:
            items = self._rerank_if_enabled(query, items, policy, report)
        elif self.reranker is not None:
            report.degrade("reranker_disabled")
        return items

    def _run_channels(
        self,
        channels: dict[str, Callable[[], list[RetrievedItem]]],
        report: RetrievalReport,
    ) -> dict[str, list[RetrievedItem]]:
        """Run named retrieval channels and record per-channel wall timings.

        A channel exception degrades the query (its results become empty and a
        ``<name>_channel_failed`` diagnostic is recorded) rather than failing the
        whole request. Results are gathered in ``channels`` insertion order, so
        the concurrent path assembles identically to the sequential one.
        """
        results: dict[str, list[RetrievedItem]] = {}
        if not self.parallel_channels:
            for name, fn in channels.items():
                items, elapsed, failed = _timed_call(fn)
                results[name] = items
                if failed:
                    report.degrade(f"{name}_channel_failed")
                _record_stage(report, name, elapsed)
            return results

        with ThreadPoolExecutor(max_workers=len(channels)) as pool:
            futures = {name: pool.submit(_timed_call, fn) for name, fn in channels.items()}
            for name in channels:
                items, elapsed, failed = futures[name].result()
                results[name] = items
                if failed:
                    report.degrade(f"{name}_channel_failed")
                _record_stage(report, name, elapsed)
        return results

    def _paper_predicate(self, filters: dict | None) -> Callable[[str], bool] | None:
        if not filters:
            return None
        return lambda paper_id: self._matches_filters(paper_id, filters)

    def _chunk_predicate(self, filters: dict | None) -> Callable[[str], bool] | None:
        if not filters:
            return None

        def predicate(chunk_id: str) -> bool:
            chunk = self._lookup_chunk(chunk_id)
            paper_id = str(chunk.get("paper_id") or chunk_id)
            return self._matches_filters(paper_id, filters)

        return predicate

    def _filter_candidates(self, candidates: list[str], filters: dict | None) -> list[str]:
        if not filters:
            return candidates
        return [paper_id for paper_id in candidates if self._matches_filters(paper_id, filters)]

    def _rerank_if_enabled(
        self,
        query: str,
        items: list[RetrievedItem],
        policy: ModePolicy,
        report: RetrievalReport,
    ) -> list[RetrievedItem]:
        if self.reranker is None:
            report.degrade("reranker_unavailable")
            return items
        cap = policy.rerank_cap if policy.rerank_cap is not None else len(items)
        with report.stage("rerank"):
            reranked = self.reranker.rerank(query, items[:cap], cap)
        report.candidate_counts["reranked"] = len(reranked)
        if len(items) > cap:
            # rerank() returns at most ``cap`` items; keep the overflow (in fused
            # order) after the reranked block instead of dropping it.
            report.degrade("rerank_cap_exceeded")
            return [*reranked, *items[cap:]]
        return reranked

    def _gate_graph_only(
        self,
        query: str,
        candidates: list[str],
        semantic_scores: Mapping[str, float],
        policy: ModePolicy,
    ) -> list[str]:
        """Drop graph-only candidates lacking minimum textual relevance.

        Prevents graph popularity from replacing topical relevance
        (RETRIEVAL-PIPELINE.md, "Graph expansion"). Candidates with independent
        dense retrieval evidence bypass the gate.
        """
        graph_only = [paper_id for paper_id in candidates if paper_id not in semantic_scores]
        if policy.min_textual_relevance <= 0.0 or not graph_only:
            return candidates
        relevance = self._textual_relevance(query, graph_only)
        kept = {
            paper_id
            for paper_id in graph_only
            if relevance.get(paper_id, 0.0) >= policy.min_textual_relevance
        }
        return [
            paper_id for paper_id in candidates if paper_id in semantic_scores or paper_id in kept
        ]

    def _textual_relevance(self, query: str, paper_ids: list[str]) -> dict[str, float]:
        if not paper_ids:
            return {}
        try:
            results = self.index_manager.search_papers(
                self.embedder.embed_query(query),
                max(len(paper_ids) * 4, 10),
            )
        except ValueError:
            return {}
        wanted = set(paper_ids)
        return {paper_id: float(score) for paper_id, score in results if paper_id in wanted}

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
        keys = [(item.paper_id, item.chunk_id) for item in merged]
        breakdowns = {
            key: {c: item.score_breakdown[c] for c in _FUSION_CHANNELS if c in item.score_breakdown}
            for key, item in zip(keys, merged, strict=True)
        }
        rankings = rank_channels(breakdowns)
        fused = reciprocal_rank_fusion(rankings, weights)
        best_rank = best_source_ranks(rankings)

        scored = [
            item.model_copy(update={"score": fused.get(key, 0.0)})
            for key, item in zip(keys, merged, strict=True)
        ]
        return sorted(
            scored,
            key=lambda item: self._tie_break_key(item, best_rank),
        )

    @staticmethod
    def _tie_break_key(
        item: RetrievedItem,
        best_rank: Mapping[tuple[str, str | None], int],
    ) -> tuple[float, float, int, str, str]:
        key = (item.paper_id, item.chunk_id)
        rerank_score = item.score_breakdown.get("cross_encoder", float("-inf"))
        return (
            -item.score,
            -rerank_score,
            best_rank.get(key, 1_000_000),
            item.paper_id,
            item.chunk_id or "",
        )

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
            section=chunk.get("section_name") or chunk.get("section"),
            page_start=chunk.get("page_start"),
            page_end=chunk.get("page_end"),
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
                section=chunk.get("section_name") or chunk.get("section"),
                page_start=chunk.get("page_start"),
                page_end=chunk.get("page_end"),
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
        if filters.get("paper_id") is not None and paper_id != filters["paper_id"]:
            return False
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
        if filters.get("source") is not None and metadata.get("source") != filters["source"]:
            return False
        categories = filters.get("categories")
        return not categories or _matches_categories(metadata, categories)

    def _seed_paper_ids(self, items: list[RetrievedItem]) -> list[str]:
        return list(dict.fromkeys(item.paper_id for item in items))

    def _paper_semantic_scores(self, items: list[RetrievedItem]) -> dict[str, float]:
        by_paper: dict[str, list[float]] = {}
        for item in items:
            score = item.score_breakdown.get("semantic", item.score)
            if np.isfinite(score):
                by_paper.setdefault(item.paper_id, []).append(float(score))
        return {paper_id: aggregate_paper_score(scores) for paper_id, scores in by_paper.items()}

    def _citation_candidates(
        self,
        seed_ids: list[str],
        policy: ModePolicy,
        report: RetrievalReport,
        *,
        max_hops: int,
        deadline: float | None = None,
        edge_types: tuple[str, ...] = (CITES,),
    ) -> list[str]:
        if self.graph is None or max_hops <= 0:
            return []
        # Enforce the traversal budgets across the whole seed loop, not per seed:
        # one deadline and a shared node budget decremented as seeds consume it.
        if deadline is None and policy.graph_time_budget_s is not None:
            deadline = time.monotonic() + policy.graph_time_budget_s
        remaining_nodes = policy.graph_node_budget
        budget_report: dict[str, bool] = {}
        candidates: list[str] = []
        for seed_id in seed_ids:
            if remaining_nodes is not None and remaining_nodes <= 0:
                budget_report["node_budget_reached"] = True
                break
            time_left: float | None = None
            if deadline is not None:
                time_left = deadline - time.monotonic()
                if time_left <= 0.0:
                    budget_report["time_budget_exceeded"] = True
                    break
            found = self.graph.neighbors(
                seed_id,
                edge_types=edge_types,
                depth=max_hops,
                fan_out=policy.graph_fan_out,
                node_budget=remaining_nodes,
                time_budget_s=time_left,
                min_edge_confidence=policy.min_edge_confidence,
                budget_report=budget_report,
            )
            candidates.extend(found)
            if remaining_nodes is not None:
                remaining_nodes -= len(found)
        for reason in budget_report:
            report.degrade(f"graph_{reason}")
        return [paper_id for paper_id in dict.fromkeys(candidates) if paper_id not in seed_ids]

    def _graph_expansion(
        self,
        seed_ids: list[str],
        policy: ModePolicy,
        report: RetrievalReport,
        *,
        max_hops: int,
    ) -> list[str]:
        if self.graph is None or not seed_ids:
            return []
        deadline = (
            time.monotonic() + policy.graph_time_budget_s
            if policy.graph_time_budget_s is not None
            else None
        )
        candidates = self._citation_candidates(
            seed_ids,
            policy,
            report,
            max_hops=max_hops,
            deadline=deadline,
            edge_types=(CITES, SEMANTICALLY_SIMILAR_TO),
        )
        if max_hops >= 2:
            if deadline is not None and time.monotonic() >= deadline:
                report.degrade("graph_bridge_skipped_deadline")
            else:
                candidates.extend(find_bridges(self.graph, seed_ids))  # type: ignore[arg-type]
        return [paper_id for paper_id in dict.fromkeys(candidates) if paper_id not in seed_ids]

    def _citation_reachable(
        self, seed_ids: list[str], max_hops: int
    ) -> frozenset[str]:
        if self.graph is None:
            return frozenset()
        return frozenset(
            paper_id
            for seed_id in seed_ids
            for paper_id in self.graph.neighbors(
                seed_id,
                edge_types=[CITES],
                depth=max_hops,
            )
        )

    def _graph_scores(
        self,
        query: str,
        candidates: list[str],
        seed_ids: list[str],
        semantic_scores: Mapping[str, float],
        *,
        citation_reachable: frozenset[str] | None = None,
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
        scores = signals.combine()
        if citation_reachable is None:
            return scores
        return {
            paper_id: score
            * (1.0 if paper_id in citation_reachable else SEMANTIC_EDGE_DISCOUNT)
            for paper_id, score in scores.items()
        }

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


def _timed_call(
    fn: Callable[[], list[RetrievedItem]],
) -> tuple[list[RetrievedItem], float, bool]:
    """Run ``fn`` and return (items, elapsed_ms, failed).

    A channel failure is captured (empty items, ``failed=True``) rather than
    propagated, so one channel's exception degrades the query instead of
    aborting it.
    """
    start = time.perf_counter()
    try:
        items = fn()
    except Exception:  # noqa: BLE001 - a channel failure degrades, never aborts
        return [], (time.perf_counter() - start) * 1000, True
    return items, (time.perf_counter() - start) * 1000, False


def _record_stage(report: RetrievalReport, name: str, elapsed_ms: float) -> None:
    report.stage_timings_ms[name] = round(report.stage_timings_ms.get(name, 0.0) + elapsed_ms, 3)


def _matches_categories(metadata: Mapping[str, Any], categories: list[str]) -> bool:
    """Match persisted category-like metadata against requested categories.

    Paper has no ``categories`` column; ``field_of_study`` and ``keywords`` are
    the persisted category-like fields. Matches on either, case-insensitively.
    """
    wanted = {str(value).lower() for value in categories}
    field_of_study = metadata.get("field_of_study")
    if isinstance(field_of_study, str) and field_of_study.lower() in wanted:
        return True
    keywords = metadata.get("keywords") or []
    return any(isinstance(kw, str) and kw.lower() in wanted for kw in keywords)


def _context_candidate_id(context: Mapping[str, Any], candidates: set[str]) -> str | None:
    for key in ("cited_paper_id", "citing_paper_id"):
        value = context.get(key)
        if isinstance(value, str) and value in candidates:
            return value
    return None


def _keyword_index_is_empty(index: BaseKeywordIndex) -> bool:
    doc_ids = getattr(index, "doc_ids", None)
    return doc_ids is not None and len(doc_ids) == 0
