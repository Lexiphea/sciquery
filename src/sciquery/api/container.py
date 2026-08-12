from __future__ import annotations

import json
import logging
import secrets
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from sciquery.config import Settings, get_settings
from sciquery.db import get_engine
from sciquery.embedding import EmbeddingRegistry, SentenceTransformerEmbedder
from sciquery.errors import ComponentUnavailable
from sciquery.graph import NetworkXKnowledgeGraph, add_semantic_edges, build_graph, persist_edges
from sciquery.index import Bm25Index, IndexManager, TfidfKeywordIndex
from sciquery.ingestion import (
    ArxivAdapter,
    CrossrefAdapter,
    IngestionJobRunner,
    LocalPdfAdapter,
    OpenAlexAdapter,
    SemanticScholarAdapter,
)
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.ingestion.pipeline import group_chunks_by_paper, paper_index_text
from sciquery.models import Chunk, Citation, EvidencePackageRecord, Paper
from sciquery.parsing import parse_and_extract
from sciquery.parsing.base import ParsedPaper
from sciquery.parsing.resolve import (
    PARSER_REVISION,
    UNKNOWN_CITATION_CONFIDENCE,
    ReferenceResolver,
)
from sciquery.retrieval import CrossEncoderReranker, Retriever
from sciquery.storage import LocalBlobStore
from sciquery.synthesis import BaseLLMProvider, Synthesizer, get_provider
from sciquery.synthesis.chat_sources import ChatSourceRegistry
from sciquery.synthesis.nli import NliScorer

SessionFactory = Callable[[], Session]
ParserFn = Callable[[Path], ParsedPaper]
AdapterFactory = Callable[[], BaseSourceAdapter]
_UNSET = object()
logger = logging.getLogger(__name__)
_PAPER_EQUALITY_FILTERS = (
    ("paper_id", Paper.paper_id),
    ("venue", Paper.venue),
    ("source", Paper.source),
)


class AppState:
    def __init__(
        self,
        *,
        settings: Settings | None = None,
        engine: Engine | object = _UNSET,
        session_factory: SessionFactory | object = _UNSET,
        embedder: Any = _UNSET,
        general_embedder: Any = _UNSET,
        index_manager: IndexManager | object = _UNSET,
        bm25: Bm25Index | None | object = _UNSET,
        tfidf: TfidfKeywordIndex | None | object = _UNSET,
        graph: NetworkXKnowledgeGraph | None | object = _UNSET,
        reranker: Any = _UNSET,
        retriever: Any = _UNSET,
        llm_provider: BaseLLMProvider | object = _UNSET,
        pi_rpc_chat: Any = _UNSET,
        synthesizer: Any = _UNSET,
        job_runner: IngestionJobRunner | object = _UNSET,
        task_queue_client: Any = _UNSET,
        parser: ParserFn | None = None,
        source_adapters: Mapping[str, BaseSourceAdapter | AdapterFactory] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._engine = engine
        self._session_factory = session_factory
        self._embedder = embedder
        self._general_embedder = general_embedder
        self._index_manager = index_manager
        self._bm25 = bm25
        self._tfidf = tfidf
        self._graph = graph
        self._reranker = reranker
        self._retriever = retriever
        self._llm_provider = llm_provider
        self._pi_rpc_chat = pi_rpc_chat
        self._synthesizer = synthesizer
        self._job_runner = job_runner
        self._task_queue_client = task_queue_client
        self._index_generation: str | None = None
        self._reload_lock = threading.Lock()
        # Serialises a whole incremental upload-indexing operation (vector add +
        # save + keyword swap + graph extend) so two concurrent uploads never
        # interleave their index writes.
        self._index_write_lock = threading.Lock()
        self.internal_token = secrets.token_urlsafe(32)
        self.chat_source_registry = ChatSourceRegistry()
        self._parser_override = parser is not None
        self.parser = parser or self._default_parser()
        self._default_parser_instance = self.parser
        self.source_adapters = dict(source_adapters or {})
        self.blob_store = LocalBlobStore(Path(self.settings.data_dir) / "blobs")

    @property
    def engine(self) -> Engine:
        if self._engine is _UNSET:
            self._engine = get_engine(self.settings)
        return self._engine  # type: ignore[return-value]

    @property
    def session_factory(self) -> SessionFactory:
        if self._session_factory is _UNSET:
            self._session_factory = sessionmaker(
                bind=self.engine,
                autoflush=False,
                expire_on_commit=False,
            )
        return self._session_factory  # type: ignore[return-value]

    @property
    def embedder(self) -> Any:
        if self._embedder is _UNSET:
            self._embedder = SentenceTransformerEmbedder(
                self.settings.paper_embedding_model,
                device=self.settings.model_device,
                target_dim=self.settings.embedding_target_dim,
            )
        return self._embedder

    @property
    def general_embedder(self) -> Any:
        if self._general_embedder is _UNSET:
            self._general_embedder = SentenceTransformerEmbedder(
                self.settings.general_embedding_model,
                device=self.settings.model_device,
            )
        return self._general_embedder

    @property
    def index_manager(self) -> IndexManager:
        if self._index_manager is _UNSET:
            self._index_manager = self._build_index_manager()
        return self._index_manager  # type: ignore[return-value]

    def _build_index_manager(self) -> IndexManager:
        manager = IndexManager(
            metadata_lookup=self.metadata_lookup,
            m=self.settings.hnsw_m,
            ef_construction=self.settings.hnsw_ef_construction,
            ef_search=self.settings.hnsw_ef_search,
        )
        index_dir = Path(self.settings.index_dir)
        if index_dir.exists():
            self._validate_embedding_registry(index_dir)
            try:
                manager.load_all(index_dir)
                self._validate_loaded_index_registry(manager, index_dir)
            except (FileNotFoundError, ValueError):
                pass
        return manager

    @property
    def bm25(self) -> Bm25Index | None:
        if self._bm25 is _UNSET:
            self._bm25 = self._load_bm25()
        value = self._bm25
        assert isinstance(value, Bm25Index) or value is None
        return value

    def _load_bm25(self) -> Bm25Index | None:
        index = Bm25Index()
        for path in (Path(self.settings.index_dir) / "bm25", Path(self.settings.index_dir)):
            try:
                index.load(path)
            except FileNotFoundError:
                continue
            return index
        return None

    @property
    def tfidf(self) -> TfidfKeywordIndex | None:
        if self._tfidf is _UNSET:
            self._tfidf = self._load_tfidf()
        value = self._tfidf
        assert isinstance(value, TfidfKeywordIndex) or value is None
        return value

    def _load_tfidf(self) -> TfidfKeywordIndex | None:
        index = TfidfKeywordIndex()
        for path in (Path(self.settings.index_dir) / "tfidf", Path(self.settings.index_dir)):
            try:
                index.load(path)
            except FileNotFoundError:
                continue
            return index
        return None

    @property
    def graph(self) -> NetworkXKnowledgeGraph:
        self._maybe_reload_indexes()
        if self._graph is _UNSET:
            self._graph = self._load_graph()
        if self._graph is None:
            return NetworkXKnowledgeGraph()
        assert isinstance(self._graph, NetworkXKnowledgeGraph)
        return self._graph

    def _load_graph(self) -> NetworkXKnowledgeGraph:
        graph = NetworkXKnowledgeGraph()
        for path in (
            Path(self.settings.index_dir) / "graph.json",
            Path(self.settings.index_dir) / "knowledge_graph.json",
        ):
            if path.exists():
                graph.load(path)
                break
        return graph

    @property
    def active_graph(self) -> NetworkXKnowledgeGraph | None:
        graph = self.graph
        return graph if graph.graph.number_of_nodes() > 0 else None

    @property
    def reranker(self) -> Any:
        if self._reranker is _UNSET:
            self._reranker = CrossEncoderReranker(
                self.settings.cross_encoder_model,
                device=(
                    self.settings.cross_encoder_device
                    if self.settings.cross_encoder_device is not None
                    else self.settings.model_device
                ),
            )
        return self._reranker

    @property
    def retriever(self) -> Any:
        self._maybe_reload_indexes()
        if self._retriever is _UNSET:
            self._retriever = self._build_retriever()
        return self._retriever

    def _build_retriever(self) -> Retriever:
        return Retriever(
            embedder=self.embedder,
            index_manager=self.index_manager,
            bm25=self.bm25,
            tfidf=self.tfidf,
            general_embedder=(
                self.general_embedder
                if self.settings.enable_general_baseline_index
                or self.index_manager.namespaces["general_papers"].index.count > 0
                else None
            ),
            graph=self.active_graph,
            metadata_lookup=self.metadata_lookup,
            chunk_lookup=self.chunk_lookup,
            citation_context_lookup=self.citation_context_lookup,
            metadata_batch_lookup=self.metadata_batch_lookup,
            chunk_batch_lookup=self.chunk_batch_lookup,
            citation_context_batch_lookup=self.citation_context_batch_lookup,
            allowed_paper_ids_lookup=self.allowed_paper_ids,
            allowed_chunk_ids_lookup=self.allowed_chunk_ids,
            reranker=self.reranker,
        )

    def warm_retrieval(self) -> None:
        """Load retrieval indexes and local models before accepting traffic."""
        retriever = self.retriever
        retriever.embedder.warmup()
        if retriever.general_embedder is not None:
            retriever.general_embedder.warmup()
        if retriever.reranker is not None:
            retriever.reranker.warmup()

    def warm_nli(self) -> None:
        if not self.settings.synthesis_nli_enabled:
            return
        synthesizer = self.synthesizer
        if synthesizer.nli_scorer is None:
            return
        try:
            synthesizer.nli_scorer.warmup()
        except Exception:  # noqa: BLE001 - synthesis falls back to lexical verification
            logger.warning("NLI warmup failed; lexical verification will be used", exc_info=True)

    def warm_llm_provider(self) -> None:
        warmup = getattr(self.llm_provider, "warmup", None)
        if callable(warmup):
            warmup()

    @property
    def llm_provider(self) -> BaseLLMProvider:
        if self._llm_provider is _UNSET:
            provider_name = self.settings.llm_provider.strip().lower().replace("-", "_")
            if provider_name == "anthropic" and not self.settings.anthropic_api_key:
                raise ComponentUnavailable(
                    "Anthropic API key is not configured; set SCIQUERY_ANTHROPIC_API_KEY "
                    "or use SCIQUERY_LLM_PROVIDER=mock."
                )
            if provider_name == "openai" and not self.settings.openai_api_key:
                raise ComponentUnavailable(
                    "OpenAI API key is not configured; set SCIQUERY_OPENAI_API_KEY "
                    "or use SCIQUERY_LLM_PROVIDER=openai_compatible with a compatible server "
                    "that does not require a key."
                )
            self._llm_provider = get_provider(self.settings)
        return self._llm_provider  # type: ignore[return-value]

    @property
    def pi_rpc_chat(self) -> Any:
        if self._pi_rpc_chat is _UNSET:
            from sciquery.synthesis.pi_rpc import PiRpcChatPool

            self._pi_rpc_chat = PiRpcChatPool(
                self.settings,
                internal_token=self.internal_token,
            )
        return self._pi_rpc_chat

    async def start_pi_rpc_chat(self) -> None:
        await self.pi_rpc_chat.start()

    async def close_pi_rpc_chat(self) -> None:
        if self._pi_rpc_chat is not _UNSET:
            await self._pi_rpc_chat.close()

    async def close_llm_provider(self) -> None:
        if isinstance(self._llm_provider, BaseLLMProvider):
            await self._llm_provider.aclose()

    @property
    def synthesizer(self) -> Any:
        if self._synthesizer is _UNSET:
            nli_scorer = (
                NliScorer(
                    self.settings.synthesis_nli_model,
                    device=self.settings.model_device,
                )
                if self.settings.synthesis_nli_enabled
                else None
            )
            self._synthesizer = Synthesizer(
                self.llm_provider,
                self.metadata_lookup,
                chunk_lookup=self.chunk_lookup,
                metadata_batch_lookup=self.metadata_batch_lookup,
                evidence_sink=self._persist_evidence_package,
                max_sources=self.settings.synthesis_max_sources,
                max_spans_per_source=self.settings.synthesis_max_spans_per_source,
                max_evidence_tokens=self.settings.synthesis_max_evidence_tokens,
                output_tokens=self.settings.synthesis_output_tokens,
                nli_enabled=self.settings.synthesis_nli_enabled,
                nli_scorer=nli_scorer,
                nli_entailment_threshold=self.settings.synthesis_nli_entailment_threshold,
                nli_partial_threshold=self.settings.synthesis_nli_partial_threshold,
            )
        return self._synthesizer

    def _persist_evidence_package(self, package: Any) -> None:
        """Persist the frozen evidence package before the provider call (FR-032)."""

        record = EvidencePackageRecord(
            evidence_package_id=package.evidence_package_id,
            search_run_id=package.search_run_id,
            schema_version=package.schema_version,
            question=package.question,
            intent=package.intent,
            sources=[source.model_dump(mode="json") for source in package.sources],
            budget=package.budget,
            retrieval_configuration_hash=package.retrieval_configuration_hash,
            manifest_sha256=package.manifest_sha256,
            source_count=len(package.sources),
        )
        with self.session_factory() as session:
            session.add(record)
            session.commit()

    @property
    def job_runner(self) -> IngestionJobRunner:
        if self._job_runner is _UNSET:
            self._job_runner = IngestionJobRunner(
                requests_per_second=self.settings.ingestion_requests_per_second,
                min_request_interval_seconds=self.settings.ingestion_min_request_interval_seconds,
                max_pdf_bytes=self.settings.ingestion_max_pdf_bytes,
                max_attempts=self.settings.ingestion_max_attempts,
                alert_webhook_url=self.settings.alert_webhook_url,
                alert_failure_rate_threshold=self.settings.alert_failure_rate_threshold,
                stale_job_seconds=self.settings.ingestion_stale_job_seconds,
            )
        return self._job_runner  # type: ignore[return-value]

    @property
    def task_queue_client(self) -> Any:
        if self._task_queue_client is _UNSET:
            if self.settings.task_queue != "rq":
                self._task_queue_client = None
            else:
                try:
                    from redis import Redis
                    from rq import Queue
                except ImportError as exc:
                    raise ComponentUnavailable(
                        "RQ task queue is configured but dependencies are not installed. "
                        "Install sciquery[queue] or use SCIQUERY_TASK_QUEUE=background."
                    ) from exc
                self._task_queue_client = Queue(
                    "ingestion",
                    connection=Redis.from_url(self.settings.redis_url),
                )
        return self._task_queue_client

    def metadata_lookup(self, paper_id: str) -> dict[str, Any] | None:
        with self.session_factory() as session:
            paper = session.get(Paper, paper_id)
            if paper is None:
                return None
            return _paper_metadata(paper)

    def metadata_batch_lookup(self, paper_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        ids = list(dict.fromkeys(paper_ids))
        if not ids:
            return {}
        with self.session_factory() as session:
            papers = session.scalars(select(Paper).where(Paper.paper_id.in_(ids))).all()
            return {paper.paper_id: _paper_metadata(paper) for paper in papers}

    def allowed_paper_ids(self, filters: dict[str, Any]) -> set[str]:
        categories = filters.get("categories")
        columns = (
            (Paper.paper_id, Paper.field_of_study, Paper.keywords)
            if categories
            else (Paper.paper_id,)
        )
        statement = select(*columns).where(*_paper_filter_conditions(filters))
        with self.session_factory() as session:
            rows = session.execute(statement)
            if not categories:
                return {row.paper_id for row in rows}
            wanted = {str(category).lower() for category in categories}
            return {
                row.paper_id
                for row in rows
                if _matches_category(row.field_of_study, row.keywords, wanted)
            }

    def allowed_chunk_ids(self, filters: dict[str, Any]) -> set[str]:
        categories = filters.get("categories")
        columns = (
            (Chunk.chunk_id, Paper.field_of_study, Paper.keywords)
            if categories
            else (Chunk.chunk_id,)
        )
        statement = (
            select(*columns)
            .join(Paper, Chunk.paper_id == Paper.paper_id)
            .where(*_paper_filter_conditions(filters))
        )
        with self.session_factory() as session:
            rows = session.execute(statement)
            if not categories:
                return {row.chunk_id for row in rows}
            wanted = {str(category).lower() for category in categories}
            return {
                row.chunk_id
                for row in rows
                if _matches_category(row.field_of_study, row.keywords, wanted)
            }

    def citation_context_lookup(self, citation_id: str) -> dict[str, Any] | None:
        with self.session_factory() as session:
            citation = session.get(Citation, citation_id)
            if citation is None:
                return None
            return _citation_context_metadata(citation)

    def citation_context_batch_lookup(
        self, citation_ids: Sequence[str]
    ) -> dict[str, dict[str, Any]]:
        ids = list(dict.fromkeys(citation_ids))
        if not ids:
            return {}
        with self.session_factory() as session:
            citations = session.scalars(select(Citation).where(Citation.citation_id.in_(ids))).all()
            return {
                citation.citation_id: _citation_context_metadata(citation) for citation in citations
            }

    def chunk_lookup(self, chunk_id: str) -> dict[str, Any] | None:
        with self.session_factory() as session:
            chunk = session.get(Chunk, chunk_id)
            embedding_id = _int_or_none(chunk_id)
            if chunk is None and embedding_id is not None:
                chunk = session.scalar(select(Chunk).where(Chunk.embedding_id == embedding_id))
            if chunk is None:
                return None
            return _chunk_metadata(chunk)

    def chunk_batch_lookup(self, chunk_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        ids = list(dict.fromkeys(chunk_ids))
        if not ids:
            return {}
        embedding_ids = [value for chunk_id in ids if (value := _int_or_none(chunk_id)) is not None]
        with self.session_factory() as session:
            chunks = session.scalars(
                select(Chunk).where(
                    (Chunk.chunk_id.in_(ids)) | (Chunk.embedding_id.in_(embedding_ids))
                )
            ).all()
        by_chunk_id = {chunk.chunk_id: chunk for chunk in chunks}
        by_embedding_id = {
            str(chunk.embedding_id): chunk for chunk in chunks if chunk.embedding_id is not None
        }
        return {
            chunk_id: _chunk_metadata(chunk)
            for chunk_id in ids
            if (chunk := by_chunk_id.get(chunk_id) or by_embedding_id.get(chunk_id)) is not None
        }

    def adapter_for(self, source: str, *, client: httpx.Client | None = None) -> BaseSourceAdapter:
        """Build the adapter for ``source``.

        ``client`` lets a caller own the HTTP client lifetime (and its timeout)
        for the adapters it constructs here; configured adapters keep their own.
        """
        configured = self.source_adapters.get(source)
        if configured is not None:
            return configured() if callable(configured) else configured
        if source == "arxiv":
            return ArxivAdapter(client=client)
        if source == "semantic_scholar":
            return SemanticScholarAdapter(client=client, settings=self.settings)
        if source == "crossref":
            return CrossrefAdapter(client=client)
        if source == "openalex":
            return OpenAlexAdapter(client=client)
        if source in {"local", "local_pdf"}:
            return LocalPdfAdapter(Path(self.settings.data_dir))
        msg = f"Unsupported ingestion source: {source}"
        raise ValueError(msg)

    def index_status(self) -> dict[str, Any]:
        manager = self.index_manager
        return {
            namespace: {
                "count": state.index.count,
                "loaded": state.index.count > 0,
            }
            for namespace, state in manager.namespaces.items()
        }

    def graph_status(self) -> dict[str, int]:
        graph = self.graph.graph
        return {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges()}

    def refresh_retrieval(self) -> None:
        self._retriever = _UNSET

    @property
    def _generation_path(self) -> Path:
        return Path(self.settings.index_dir) / "generation.json"

    def _read_index_token(self) -> str | None:
        try:
            data = json.loads(self._generation_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError, OSError):
            return None
        token = data.get("token")
        return str(token) if token is not None else None

    def bump_index_generation(self) -> str:
        """Persist a new generation token after indexes are rebuilt on disk.

        A worker process calls this once its rebuilt indexes are persisted; API
        processes compare the token on each read and reload from disk when it
        changes. The writing process marks itself current so it never reloads
        indexes it just rebuilt in memory.
        """
        token = uuid.uuid4().hex
        path = self._generation_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"token": token}), encoding="utf-8")
        self._index_generation = token
        return token

    def _maybe_reload_indexes(self) -> None:
        token = self._read_index_token() or ""
        if self._index_generation is None:
            # First materialization: cached indexes will load current disk state.
            self._index_generation = token
            return
        if token == self._index_generation:
            return
        with self._reload_lock:
            token = self._read_index_token() or ""
            if token == self._index_generation:
                return
            self._reload_indexes_from_disk(token)

    def _reload_indexes_from_disk(self, token: str) -> None:
        new_manager = self._build_index_manager()
        new_bm25 = self._load_bm25()
        new_tfidf = self._load_tfidf()
        new_graph = self._load_graph()
        self._index_manager = new_manager
        self._bm25 = new_bm25 if new_bm25 is not None else _UNSET
        self._tfidf = new_tfidf if new_tfidf is not None else _UNSET
        self._graph = new_graph
        self._index_generation = token
        # Rebuild the retriever only if it was already materialized, so a reload
        # never forces construction of heavy components (e.g. the reranker).
        self._retriever = self._build_retriever() if self._retriever is not _UNSET else _UNSET

    def set_bm25(self, bm25: Bm25Index | None) -> None:
        self._bm25 = bm25
        self.refresh_retrieval()

    def set_tfidf(self, tfidf: TfidfKeywordIndex | None) -> None:
        self._tfidf = tfidf
        self.refresh_retrieval()

    def set_keyword_indexes(self, bm25: Bm25Index | None, tfidf: TfidfKeywordIndex | None) -> None:
        self._bm25 = bm25
        self._tfidf = tfidf
        self.refresh_retrieval()

    def set_graph(self, graph: NetworkXKnowledgeGraph | None) -> None:
        self._graph = graph
        self.refresh_retrieval()

    @property
    def index_write_lock(self) -> threading.Lock:
        return self._index_write_lock

    def rebuild_graph(self) -> NetworkXKnowledgeGraph:
        with self.session_factory() as session:
            graph = build_graph(
                session,
                confidence_threshold=self.settings.citation_confidence_threshold,
            )
            add_semantic_edges(
                graph,
                self._semantic_similarity_pairs(session),
                threshold=self.settings.semantic_edge_threshold,
            )
            persist_edges(session, graph)
            session.commit()
        path = Path(self.settings.index_dir) / "graph.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        graph.save(path)
        self.set_graph(graph)
        return graph

    def add_paper_to_graph(self, paper_id: str) -> NetworkXKnowledgeGraph:
        """Extend the in-memory graph with one paper's node and edges.

        Adds the paper node, its outgoing (resolved, above-threshold) citation
        edges, and semantic edges found by a single kNN query from the paper's
        own vector against the existing ``papers`` index -- not the all-pairs
        kNN sweep :meth:`rebuild_graph` runs. Persists and saves the whole graph
        so it stays consistent for the graph endpoints and rq-mode reloads.
        """
        graph = self.graph
        with self.session_factory() as session:
            paper = session.get(Paper, paper_id)
            if paper is None:
                return graph
            citation_count = (
                session.scalar(
                    select(func.count())
                    .select_from(Citation)
                    .where(Citation.cited_paper_id == paper_id)
                )
                or 0
            )
            graph.add_paper_node(
                paper_id,
                title=paper.title,
                year=paper.year,
                venue=paper.venue,
                doi=paper.doi,
                keywords=paper.keywords or [],
                authors=paper.authors,
                citation_count=citation_count,
            )
            threshold = self.settings.citation_confidence_threshold
            citations = session.scalars(
                select(Citation).where(
                    Citation.citing_paper_id == paper_id,
                    Citation.cited_paper_id.is_not(None),
                )
            ).all()
            for citation in citations:
                cited_id = citation.cited_paper_id
                if cited_id is None:
                    continue
                confidence = _citation_confidence(citation)
                if confidence < threshold:
                    continue
                graph.add_citation_edge(
                    citation.citing_paper_id,
                    cited_id,
                    context_sentence=citation.context_sentence,
                    intent=citation.intent,
                    confidence=confidence,
                    resolver_method=citation.resolution_method or "unknown",
                    source_marker=citation.citation_marker,
                    parser_revision=PARSER_REVISION,
                )
            self._add_semantic_edges_for_paper(graph, paper_id)
            persist_edges(session, graph)
            session.commit()
        path = Path(self.settings.index_dir) / "graph.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        graph.save(path)
        self.set_graph(graph)
        return graph

    def _add_semantic_edges_for_paper(self, graph: NetworkXKnowledgeGraph, paper_id: str) -> None:
        if self.index_manager.namespaces["papers"].index.count == 0:
            return
        vector = self.index_manager.get_vector("papers", paper_id)
        if vector is None:
            return
        for neighbor_id, score in self.index_manager.search_papers(
            vector, self.settings.semantic_edge_top_k + 1
        ):
            if neighbor_id == paper_id:
                continue
            if score >= self.settings.semantic_edge_threshold:
                graph.add_semantic_edge(paper_id, neighbor_id, score)

    def _validate_embedding_registry(self, index_dir: Path) -> None:
        registry = EmbeddingRegistry(index_dir)
        expected_models = {
            "papers": getattr(self.embedder, "model_name", self.settings.paper_embedding_model),
            "chunks": getattr(self.embedder, "model_name", self.settings.paper_embedding_model),
            "citation_contexts": getattr(
                self.embedder, "model_name", self.settings.paper_embedding_model
            ),
        }
        for namespace, expected_model in expected_models.items():
            entry = registry.entries.get(namespace)
            namespace_dir = index_dir / namespace
            if entry is None or not namespace_dir.exists():
                continue
            if entry["model_name"] != expected_model:
                raise ComponentUnavailable(
                    f"Persisted {namespace} embeddings use model {entry['model_name']!r}; "
                    f"configured model is {expected_model!r}. Rebuild the index before search."
                )
            expected_dim = getattr(self.embedder, "target_dim", None)
            if expected_dim is not None and entry["dim"] != expected_dim:
                raise ComponentUnavailable(
                    f"Persisted {namespace} embeddings use dim {entry['dim']}; "
                    f"configured effective dim is {expected_dim}. Rebuild the index before search."
                )
        general_entry = registry.entries.get("general_papers")
        if general_entry is not None and (index_dir / "general_papers").exists():
            expected_model = getattr(
                self.general_embedder,
                "model_name",
                self.settings.general_embedding_model,
            )
            if general_entry["model_name"] != expected_model:
                raise ComponentUnavailable(
                    f"Persisted general_papers embeddings use model "
                    f"{general_entry['model_name']!r}; configured model is "
                    f"{expected_model!r}. Rebuild the index before search."
                )

    def _validate_loaded_index_registry(self, manager: IndexManager, index_dir: Path) -> None:
        registry = EmbeddingRegistry(index_dir)
        for namespace, state in manager.namespaces.items():
            entry = registry.entries.get(namespace)
            if entry is None or state.index.count == 0:
                continue
            if entry["dim"] != state.index.dim:
                raise ComponentUnavailable(
                    f"Persisted {namespace} registry dim {entry['dim']} does not match "
                    f"index dim {state.index.dim}. Rebuild the index before search."
                )

    def _default_parser(self) -> ParserFn:
        if not self.settings.enable_reference_resolution:
            return parse_and_extract

        def parser(pdf_path: Path) -> ParsedPaper:
            return parse_and_extract(pdf_path, resolver=ReferenceResolver())

        return parser

    def parse_pdf(self, pdf_path: Path, *, resolve_references: bool = True) -> ParsedPaper:
        if self._parser_override or self.parser is not self._default_parser_instance:
            return self.parser(pdf_path)
        if resolve_references and self.settings.enable_reference_resolution:
            return parse_and_extract(pdf_path, resolver=ReferenceResolver())
        return parse_and_extract(pdf_path)

    def _semantic_similarity_pairs(self, session: Session) -> list[tuple[str, str, float]]:
        state = self.index_manager.namespaces["papers"]
        if state.index.count == 0:
            return []
        papers = session.scalars(select(Paper).order_by(Paper.paper_id)).all()
        if not papers:
            return []
        vectors_by_paper_id = self.index_manager.get_vectors(
            "papers",
            [paper.paper_id for paper in papers],
        )
        missing_papers = [paper for paper in papers if paper.paper_id not in vectors_by_paper_id]
        if missing_papers:
            chunks = session.scalars(select(Chunk).order_by(Chunk.chunk_id)).all()
            chunks_by_paper = group_chunks_by_paper(chunks)
            texts = [
                paper_index_text(paper, chunks_by_paper.get(paper.paper_id, ()))
                for paper in missing_papers
            ]
            missing_vectors = self.embedder.embed_texts(texts)
            vectors_by_paper_id.update(
                {
                    paper.paper_id: vector
                    for paper, vector in zip(missing_papers, missing_vectors, strict=True)
                }
            )
        pairs: dict[tuple[str, str], float] = {}
        for paper in papers:
            vector = vectors_by_paper_id.get(paper.paper_id)
            if vector is None:
                continue
            for neighbor_id, score in self.index_manager.search_papers(
                vector,
                self.settings.semantic_edge_top_k + 1,
            ):
                if neighbor_id == paper.paper_id:
                    continue
                left, right = sorted((paper.paper_id, neighbor_id))
                key = (left, right)
                pairs[key] = max(pairs.get(key, float("-inf")), score)
        return [(left, right, score) for (left, right), score in pairs.items()]


def _paper_filter_conditions(filters: dict[str, Any]) -> list[Any]:
    conditions = [
        column == value
        for name, column in _PAPER_EQUALITY_FILTERS
        if (value := filters.get(name)) is not None
    ]
    if (year_min := filters.get("year_min")) is not None:
        conditions.append(Paper.year >= year_min)
    if (year_max := filters.get("year_max")) is not None:
        conditions.append(Paper.year <= year_max)
    return conditions


def _matches_category(field: object, keywords: object, wanted: set[str]) -> bool:
    if isinstance(field, str) and field.lower() in wanted:
        return True
    return isinstance(keywords, list) and any(
        isinstance(keyword, str) and keyword.lower() in wanted for keyword in keywords
    )


def _paper_metadata(paper: Paper) -> dict[str, Any]:
    return {
        "paper_id": paper.paper_id,
        "title": paper.title,
        "abstract": paper.abstract,
        "authors": paper.authors or [],
        "venue": paper.venue,
        "year": paper.year,
        "doi": paper.doi,
        "arxiv_id": paper.arxiv_id,
        "external_ids": paper.external_ids or {},
        "keywords": paper.keywords or [],
        "source": paper.source,
        "field_of_study": paper.field_of_study,
    }


def _chunk_metadata(chunk: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "paper_id": chunk.paper_id,
        "section_name": chunk.section_name,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "chunk_index": chunk.chunk_index,
        "text": chunk.text,
        "token_count": chunk.token_count,
        "embedding_id": chunk.embedding_id,
    }


def _citation_context_metadata(citation: Citation) -> dict[str, Any]:
    return {
        "citation_id": citation.citation_id,
        "citing_paper_id": citation.citing_paper_id,
        "cited_paper_id": citation.cited_paper_id,
        "context_sentence": citation.context_sentence,
        "context_paragraph": citation.context_paragraph,
        "section_name": citation.section_name,
        "intent": citation.intent,
    }


def _citation_confidence(citation: Citation) -> float:
    """Confidence used for graph-edge gating (mirrors graph.builder)."""
    if citation.resolution_confidence is not None:
        return float(citation.resolution_confidence)
    if citation.extraction_confidence is not None:
        return float(citation.extraction_confidence)
    return UNKNOWN_CITATION_CONFIDENCE


def _int_or_none(value: str) -> int | None:
    try:
        return int(value)
    except ValueError:
        return None
