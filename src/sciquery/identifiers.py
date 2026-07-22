from __future__ import annotations

import re

_ARXIV_VERSION_RE = re.compile(r"v\d+$", re.IGNORECASE)


def normalize_doi(doi: str) -> str | None:
    normalized = doi.strip().casefold()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        normalized = normalized.removeprefix(prefix)
    return normalized.strip() or None


def normalize_arxiv(arxiv_id: str) -> str | None:
    normalized = arxiv_id.strip().casefold()
    for prefix in (
        "https://arxiv.org/abs/",
        "http://arxiv.org/abs/",
        "https://arxiv.org/pdf/",
        "http://arxiv.org/pdf/",
        "arxiv:",
    ):
        normalized = normalized.removeprefix(prefix)
    normalized = normalized.removesuffix(".pdf")
    return _ARXIV_VERSION_RE.sub("", normalized).strip() or None
