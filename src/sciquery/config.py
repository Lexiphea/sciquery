"""Application configuration via pydantic-settings."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. Values may be overridden via environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="SCIQUERY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage
    db_url: str = "sqlite:///data/sciquery.db"
    data_dir: str = "data"
    index_dir: str = "data/index"

    # Embedding models
    paper_embedding_model: str = "sentence-transformers/allenai-specter"
    general_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # LLM synthesis
    llm_provider: str = "anthropic"  # "anthropic" | "mock"
    anthropic_model: str = "claude-sonnet-5"
    anthropic_api_key: str | None = None

    # HNSW vector index params
    hnsw_m: int = 16
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 100

    # Chunking
    chunk_size_tokens: int = 450
    chunk_overlap_tokens: int = 50

    # Graph / citation thresholds
    semantic_edge_threshold: float = 0.8
    citation_confidence_threshold: float = 0.7


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
