"""Application service container."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, sessionmaker

from sciquery.config import Settings, get_settings
from sciquery.db import get_engine
from sciquery.embedding import EmbeddingRegistry, SentenceTransformerEmbedder
from sciquery.graph import NetworkXKnowledgeGraph, build_graph, persist_edges
from sciquery.index import Bm25Index, IndexManager
from sciquery.ingestion import (
    ArxivAdapter,
    CrossrefAdapter,
    IngestionJobRunner,
    LocalPdfAdapter,
    OpenAlexAdapter,
    SemanticScholarAdapter,
)
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.models import Chunk, Paper
from sciquery.parsing import parse_and_extract
from sciquery.parsing.base import ParsedPaper
from sciquery.retrieval import CrossEncoderReranker, Retriever
from sciquery.synthesis import BaseLLMProvider, Synthesizer, get_provider

SessionFactory = Callable[[], Session]
ParserFn = Callable[[Path], ParsedPaper]
AdapterFactory = Callable[[], BaseSourceAdapter]
_UNSET = object()


class ComponentUnavailable(RuntimeError):
    """Raised when a requested runtime component is not configured."""


class AppState:
    def __init__(
        self,
        *,
        settings: Settings | None = None,
        engine: Engine | object = _UNSET,
        session_factory: SessionFactory | object = _UNSET,
        embedder: Any = _UNSET,
        index_manager: IndexManager | object = _UNSET,
        bm25: Bm25Index | None | object = _UNSET,
        graph: NetworkXKnowledgeGraph | None | object = _UNSET,
        reranker: Any = _UNSET,
        retriever: Any = _UNSET,
        llm_provider: BaseLLMProvider | object = _UNSET,
        synthesizer: Any = _UNSET,
        job_runner: IngestionJobRunner | object = _UNSET,
        parser: ParserFn | None = None,
        source_adapters: Mapping[str, BaseSourceAdapter | AdapterFactory] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._engine = engine
        self._session_factory = session_factory
        self._embedder = embedder
        self._index_manager = index_manager
        self._bm25 = bm25
        self._graph = graph
        self._reranker = reranker
        self._retriever = retriever
        self._llm_provider = llm_provider
        self._synthesizer = synthesizer
        self._job_runner = job_runner
        self.parser = parser or parse_and_extract
        self.source_adapters = dict(source_adapters or {})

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
            self._embedder = SentenceTransformerEmbedder(self.settings.paper_embedding_model)
        return self._embedder

    @property
    def index_manager(self) -> IndexManager:
        if self._index_manager is _UNSET:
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
            self._index_manager = manager
        return self._index_manager  # type: ignore[return-value]

    @property
    def bm25(self) -> Bm25Index | None:
        if self._bm25 is _UNSET:
            index = Bm25Index()
            for path in (Path(self.settings.index_dir) / "bm25", Path(self.settings.index_dir)):
                try:
                    index.load(path)
                except FileNotFoundError:
                    continue
                self._bm25 = index
                break
        return self._bm25 if self._bm25 is not _UNSET else None

    @property
    def graph(self) -> NetworkXKnowledgeGraph:
        if self._graph is _UNSET:
            graph = NetworkXKnowledgeGraph()
            for path in (
                Path(self.settings.index_dir) / "graph.json",
                Path(self.settings.index_dir) / "knowledge_graph.json",
            ):
                if path.exists():
                    graph.load(path)
                    break
            self._graph = graph
        if self._graph is None:
            return NetworkXKnowledgeGraph()
        return self._graph

    @property
    def active_graph(self) -> NetworkXKnowledgeGraph | None:
        graph = self.graph
        return graph if graph.graph.number_of_nodes() > 0 else None

    @property
    def reranker(self) -> Any:
        if self._reranker is _UNSET:
            self._reranker = CrossEncoderReranker(self.settings.cross_encoder_model)
        return self._reranker

    @property
    def retriever(self) -> Any:
        if self._retriever is _UNSET:
            self._retriever = Retriever(
                embedder=self.embedder,
                index_manager=self.index_manager,
                bm25=self.bm25,
                graph=self.active_graph,
                metadata_lookup=self.metadata_lookup,
                chunk_lookup=self.chunk_lookup,
                reranker=self.reranker,
            )
        return self._retriever

    @property
    def llm_provider(self) -> BaseLLMProvider:
        if self._llm_provider is _UNSET:
            if self.settings.llm_provider == "anthropic" and not self.settings.anthropic_api_key:
                raise ComponentUnavailable(
                    "Anthropic API key is not configured; set SCIQUERY_ANTHROPIC_API_KEY "
                    "or use SCIQUERY_LLM_PROVIDER=mock."
                )
            self._llm_provider = get_provider(self.settings)
        return self._llm_provider  # type: ignore[return-value]

    @property
    def synthesizer(self) -> Any:
        if self._synthesizer is _UNSET:
            self._synthesizer = Synthesizer(self.llm_provider, self.metadata_lookup)
        return self._synthesizer

    @property
    def job_runner(self) -> IngestionJobRunner:
        if self._job_runner is _UNSET:
            self._job_runner = IngestionJobRunner()
        return self._job_runner  # type: ignore[return-value]

    def metadata_lookup(self, paper_id: str) -> dict[str, Any] | None:
        with self.session_factory() as session:
            paper = session.get(Paper, paper_id)
            if paper is None:
                return None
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
                "source": paper.source,
                "field_of_study": paper.field_of_study,
            }

    def chunk_lookup(self, chunk_id: str) -> dict[str, Any] | None:
        with self.session_factory() as session:
            chunk = session.get(Chunk, chunk_id)
            embedding_id = _int_or_none(chunk_id)
            if chunk is None and embedding_id is not None:
                chunk = session.scalar(select(Chunk).where(Chunk.embedding_id == embedding_id))
            if chunk is None:
                return None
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

    def adapter_for(self, source: str) -> BaseSourceAdapter:
        configured = self.source_adapters.get(source)
        if configured is not None:
            return configured() if callable(configured) else configured
        if source == "arxiv":
            return ArxivAdapter()
        if source == "semantic_scholar":
            return SemanticScholarAdapter(settings=self.settings)
        if source == "crossref":
            return CrossrefAdapter()
        if source == "openalex":
            return OpenAlexAdapter()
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

    def set_bm25(self, bm25: Bm25Index | None) -> None:
        self._bm25 = bm25
        self.refresh_retrieval()

    def set_graph(self, graph: NetworkXKnowledgeGraph | None) -> None:
        self._graph = graph
        self.refresh_retrieval()

    def rebuild_graph(self) -> NetworkXKnowledgeGraph:
        with self.session_factory() as session:
            graph = build_graph(
                session,
                confidence_threshold=self.settings.citation_confidence_threshold,
            )
            persist_edges(session, graph)
            session.commit()
        path = Path(self.settings.index_dir) / "graph.json"
        graph.save(path)
        self.set_graph(graph)
        return graph

    def _validate_embedding_registry(self, index_dir: Path) -> None:
        registry = EmbeddingRegistry(index_dir)
        expected_model = getattr(self.embedder, "model_name", self.settings.paper_embedding_model)
        for namespace in ("papers", "chunks", "citation_contexts"):
            entry = registry.entries.get(namespace)
            namespace_dir = index_dir / namespace
            if entry is None or not namespace_dir.exists():
                continue
            if entry["model_name"] != expected_model:
                raise ComponentUnavailable(
                    f"Persisted {namespace} embeddings use model {entry['model_name']!r}; "
                    f"configured model is {expected_model!r}. Rebuild the index before search."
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


def _int_or_none(value: str) -> int | None:
    try:
        return int(value)
    except ValueError:
        return None
