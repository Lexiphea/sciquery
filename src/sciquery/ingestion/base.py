"""Ingestion source-adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from sciquery.schemas import PaperMetadata


class BaseSourceAdapter(ABC):
    """Adapter that discovers papers from an external source and fetches PDFs."""

    source_name: str

    @abstractmethod
    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        """Return normalized metadata for papers matching ``query``."""

    @abstractmethod
    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        """Download the PDF for ``meta`` into ``dest_dir``; return its path or None."""
