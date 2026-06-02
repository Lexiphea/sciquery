"""SciQuery ingestion subpackage."""

from __future__ import annotations

from sciquery.ingestion.arxiv import ArxivAdapter
from sciquery.ingestion.beir import BeirAdapter, load_corpus, load_qrels, load_queries
from sciquery.ingestion.crossref import CrossrefAdapter
from sciquery.ingestion.dedup import find_duplicate
from sciquery.ingestion.jobs import IngestionJobRunner
from sciquery.ingestion.local_pdf import LocalPdfAdapter
from sciquery.ingestion.openalex import OpenAlexAdapter
from sciquery.ingestion.semantic_scholar import SemanticScholarAdapter
from sciquery.ingestion.store import upsert_paper

__all__ = [
    "ArxivAdapter",
    "BeirAdapter",
    "CrossrefAdapter",
    "IngestionJobRunner",
    "LocalPdfAdapter",
    "OpenAlexAdapter",
    "SemanticScholarAdapter",
    "find_duplicate",
    "load_corpus",
    "load_qrels",
    "load_queries",
    "upsert_paper",
]
