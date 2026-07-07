"""Local PDF source adapter."""

from __future__ import annotations

import shutil
from pathlib import Path

from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.schemas import PaperMetadata


class LocalPdfAdapter(BaseSourceAdapter):
    source_name = "local_pdf"

    def __init__(self, directory: Path | str) -> None:
        self.directory = Path(directory)

    def search(self, query: str, max_results: int) -> list[PaperMetadata]:
        pattern = query or "*.pdf"
        if not pattern.endswith(".pdf") and not any(char in pattern for char in "*?[]"):
            pattern = f"*{pattern}*.pdf"
        paths = sorted(path for path in self.directory.glob(pattern) if path.is_file())
        return [self._metadata(path) for path in paths[:max_results]]

    def fetch_pdf(self, meta: PaperMetadata, dest_dir: Path) -> Path | None:
        source = meta.external_ids.get("local_path")
        if not source:
            return None
        source_path = Path(source)
        if not source_path.exists():
            return None
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / source_path.name
        if source_path.resolve() != dest_path.resolve():
            shutil.copy2(source_path, dest_path)
        return dest_path

    def _metadata(self, path: Path) -> PaperMetadata:
        return PaperMetadata(
            title=" ".join(path.stem.replace("_", " ").replace("-", " ").split()),
            source="local_pdf",
            source_url=str(path),
            pdf_url=str(path),
            external_ids={"local_path": str(path)},
        )
