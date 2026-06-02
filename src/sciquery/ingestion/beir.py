"""BEIR dataset loader and adapter."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.schemas import PaperMetadata


def load_corpus(dataset_dir: Path | str) -> list[PaperMetadata]:
    path = Path(dataset_dir) / "corpus.jsonl"
    records: list[PaperMetadata] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            beir_id = str(item["_id"])
            records.append(
                PaperMetadata(
                    title=item.get("title") or beir_id,
                    abstract=item.get("text"),
                    source="beir",
                    source_url=beir_id,
                    external_ids={"beir_id": beir_id},
                )
            )
    return records


def load_queries(dataset_dir: Path | str) -> dict[str, str]:
    path = Path(dataset_dir) / "queries.jsonl"
    queries: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            queries[str(item["_id"])] = item.get("text", "")
    return queries


def load_qrels(dataset_dir: Path | str, split: str = "test") -> dict[str, dict[str, int]]:
    path = Path(dataset_dir) / "qrels" / f"{split}.tsv"
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            query_id = row.get("query-id") or row.get("query_id") or row.get("qid")
            corpus_id = row.get("corpus-id") or row.get("corpus_id") or row.get("docid")
            score = row.get("score")
            if query_id and corpus_id and score is not None:
                qrels.setdefault(query_id, {})[corpus_id] = int(score)
    return qrels


class BeirAdapter(BaseSourceAdapter):
    source_name = "beir"

    def __init__(self, dataset_dir: Path | str) -> None:
        self.dataset_dir = Path(dataset_dir)

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        needle = query.lower()
        records = load_corpus(self.dataset_dir)
        if needle and needle != "*":
            records = [
                record
                for record in records
                if needle in record.title.lower() or needle in (record.abstract or "").lower()
            ]
        return records[:max_results]

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        return None
