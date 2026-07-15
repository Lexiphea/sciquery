"""Ingestion source-adapter interface and shared source-PDF validation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from sciquery.schemas import PaperMetadata

# Default maximum size for a source-fetched PDF (mirrors the upload path's cap).
MAX_SOURCE_PDF_BYTES = 50 * 1024 * 1024

# Failure codes for rejected source PDFs (see FAILURE-TAXONOMY.md).
FAILURE_INVALID_PDF = "invalid_pdf_signature"
FAILURE_OVERSIZED_PDF = "oversized_pdf"


class SourcePdfError(RuntimeError):
    """A source-fetched PDF failed validation (size or signature).

    Carries a ``failure_code`` from the ingestion failure taxonomy so the job
    runner can record it without leaking document content into logs.
    """

    def __init__(self, failure_code: str, message: str) -> None:
        super().__init__(message)
        self.failure_code = failure_code


def validate_pdf_bytes(data: bytes, *, max_bytes: int = MAX_SOURCE_PDF_BYTES) -> None:
    """Reject over-sized payloads or byte strings without a ``%PDF`` signature."""
    if len(data) > max_bytes:
        raise SourcePdfError(
            FAILURE_OVERSIZED_PDF,
            f"source PDF is {len(data)} bytes, exceeding the {max_bytes}-byte cap",
        )
    if not data.startswith(b"%PDF"):
        raise SourcePdfError(FAILURE_INVALID_PDF, "source PDF is missing the %PDF header")


def validate_pdf_file(path: Path, *, max_bytes: int = MAX_SOURCE_PDF_BYTES) -> None:
    """Validate an already-written source PDF by size and magic bytes."""
    size = path.stat().st_size
    if size > max_bytes:
        raise SourcePdfError(
            FAILURE_OVERSIZED_PDF,
            f"source PDF is {size} bytes, exceeding the {max_bytes}-byte cap",
        )
    with path.open("rb") as handle:
        head = handle.read(5)
    if not head.startswith(b"%PDF"):
        raise SourcePdfError(FAILURE_INVALID_PDF, "source PDF is missing the %PDF header")


class BaseSourceAdapter(ABC):
    """Adapter that discovers papers from an external source and fetches PDFs.

    Adapters that can paginate a query set ``supports_pagination = True`` and
    implement :meth:`fetch_page`; the job runner then drives pagination and
    persists a resume cursor so a crashed job resumes without duplicates.
    """

    source_name: str
    supports_pagination: bool = False
    page_size: int = 100

    @abstractmethod
    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        """Return normalized metadata for papers matching ``query``."""

    def fetch_page(self, query: str, start: int, page_size: int) -> list[PaperMetadata]:
        """Return one page of results beginning at offset ``start``.

        The default is a non-paginating shim used only when a caller opts into
        pagination on an adapter that does not override it.
        """
        raise NotImplementedError

    @abstractmethod
    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        """Download the PDF for ``meta`` into ``dest_dir``; return its path or None."""
