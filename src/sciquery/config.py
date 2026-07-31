from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_web_access_path() -> Path | None:
    try:
        return Path.home() / ".pi/agent/npm/node_modules/pi-web-access/index.ts"
    except RuntimeError:
        return None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SCIQUERY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    db_url: str = "sqlite:///data/sciquery.db"
    sqlite_journal_mode: str = "wal"
    data_dir: str = "data"
    index_dir: str = "data/index"

    paper_embedding_model: str = "sentence-transformers/allenai-specter"
    general_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    enable_general_baseline_index: bool = False
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # None or "auto" selects CUDA, then Apple MPS, then CPU.
    model_device: str | None = "auto"
    # Optional reranker-only override retained for compatibility.
    cross_encoder_device: str | None = None

    llm_provider: str = "anthropic"
    anthropic_model: str = "claude-sonnet-5"
    anthropic_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str | None = None
    openai_timeout_seconds: float = 60.0

    # Direct `pi` CLI synthesis adapter (llm_provider="pi"). Uses the local
    # ChatGPT/Codex-authenticated pi install; no API key lives in SciQuery.
    pi_path: str = "pi"
    pi_provider: str = "openai-codex"
    pi_model: str = "gpt-5.6-luna"
    pi_thinking_level: str = "medium"
    pi_timeout_seconds: float = 120.0
    internal_port: int = 8000
    pi_chat_extension_path: str = str(Path(__file__).parents[2] / "pi" / "sciquery-tools.ts")
    # Optional pi extension adding web_search/fetch_content tools. Loaded only if
    # the file exists, so deploys without a ~/.pi install degrade to no web search.
    # Resolved lazily: a container with no HOME must not fail at import time.
    pi_web_access_extension_path: Path | None = Field(default_factory=_default_web_access_path)
    pi_session_dir: str = "data/index/pi-sessions"
    enable_pi_rpc_chat: bool = True
    pi_rpc_max_workers: int = 2
    pi_rpc_initial_workers: int = 2
    pi_rpc_idle_seconds: float = 900.0
    # Disabled for library/test construction; Docker enables it so container
    # readiness includes retrieval models and the initial Pi RPC workers.
    startup_warmup_enabled: bool = False
    # A focused chat inlines the paper's whole text on the first turn when it fits
    # in this budget (References excluded, they are fetched with read_section).
    # Longer papers fall back to a section outline plus retrieved excerpts.
    chat_inline_text_max_chars: int = 80_000

    # Synthesis evidence budget (SYNTHESIS-ARCHITECTURE.md defaults).
    synthesis_max_sources: int = 10
    synthesis_max_spans_per_source: int = 3
    synthesis_max_evidence_tokens: int = 12000
    synthesis_output_tokens: int = 1500

    # Claim verification (CLAIM-VERIFICATION.md V4). When enabled, per-claim
    # support is scored by a local NLI cross-encoder; the first synthesis call
    # pays the one-time model load. Falls back to conservative lexical overlap
    # when disabled or if the model cannot load/score.
    synthesis_nli_enabled: bool = True
    synthesis_nli_model: str = "cross-encoder/nli-deberta-v3-xsmall"
    synthesis_nli_entailment_threshold: float = 0.6
    synthesis_nli_partial_threshold: float = 0.3

    semantic_scholar_api_key: str | None = None

    hnsw_m: int = 16
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 100

    chunk_size_tokens: int = 450
    chunk_overlap_tokens: int = 50
    embedding_target_dim: int | None = None

    semantic_edge_threshold: float = 0.75
    semantic_edge_top_k: int = 5
    citation_confidence_threshold: float = 0.7
    enable_reference_resolution: bool = True
    resolve_references_on_upload: bool = False
    enrich_metadata_on_upload: bool = True
    # Single-paper uploads index the new paper incrementally (embed/add only its
    # vectors, extend the graph with its edges) instead of rebuilding every
    # namespace, keyword index and the whole graph inside the request. Set False
    # to fall back to the full-rebuild path (the batch-job behaviour).
    enable_incremental_upload_indexing: bool = True

    ingestion_scheduler_enabled: bool = False
    ingestion_scheduler_interval_seconds: int = 60
    task_queue: str = "background"
    redis_url: str = "redis://localhost:6379/0"
    alert_webhook_url: str | None = None
    alert_failure_rate_threshold: float = 0.5
    # arXiv legacy interfaces require no more than one request every three
    # seconds. Expressed as an interval; the requests-per-second field is kept
    # for backward compatibility and defaults to the same compliant rate.
    ingestion_min_request_interval_seconds: float = 3.0
    ingestion_requests_per_second: float = 1.0 / 3.0
    ingestion_max_attempts: int = 4
    ingestion_max_pdf_bytes: int = 50 * 1024 * 1024
    # A running job is only swept to ``interrupted`` once its heartbeat (or, for
    # legacy jobs predating the heartbeat column, its start time) is older than
    # this window. It must comfortably exceed a full download run so a healthy
    # job is never killed by an API/worker restart; the default is 12 hours.
    ingestion_stale_job_seconds: int = 12 * 60 * 60
    parsing_timeout_seconds: float = 120.0

    # Reference-following corpus expansion (ADR-004). Ingest the papers that the
    # existing corpus cites so previously-unresolved citations become resolvable.
    expansion_max_papers: int = 50
    expansion_min_citation_count: int = 1

    # arXiv digest review queue (F15). A fetch only *lists* candidates; nothing
    # is ingested without an explicit accept. ``digest_enabled`` gates only the
    # periodic fetch (which additionally requires the ingestion scheduler); the
    # manual trigger and the queue itself are always available.
    digest_enabled: bool = False
    digest_interval_hours: int = 24
    # Comma-separated arXiv categories overriding the ones derived from the
    # corpus (e.g. "cs.CL,cs.IR"). Empty means derive.
    digest_categories: str = ""
    digest_max_categories: int = 6
    digest_max_results_per_fetch: int = 50


@lru_cache
def get_settings() -> Settings:
    return Settings()
