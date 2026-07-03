from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from pathlib import Path

import bm25s

from sciquery.index.base import BaseKeywordIndex

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_DOC_IDS_FILE = "bm25_doc_ids.json"


class Bm25Index(BaseKeywordIndex):
    def __init__(self) -> None:
        self.doc_ids: list[str] = []
        self._index: bm25s.BM25 | None = None

    def build(self, doc_ids: list[str], texts: list[str]) -> None:
        if len(doc_ids) != len(texts):
            msg = "doc_ids and texts must have the same length"
            raise ValueError(msg)
        self.doc_ids = list(doc_ids)
        if not self.doc_ids:
            self._index = None
            return
        index = bm25s.BM25()
        index.index([_tokenize(text) for text in texts], show_progress=False)
        self._index = index

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if k <= 0 or self._index is None:
            return []
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []
        capped_k = min(k, len(self.doc_ids))
        doc_indices, scores = self._index.retrieve(
            [query_tokens], k=capped_k, show_progress=False
        )
        return [
            (self.doc_ids[int(doc_index)], float(score))
            for doc_index, score in zip(doc_indices[0], scores[0], strict=True)
            if score > 0.0
        ]

    def save(self, path: Path) -> None:
        save_dir = _index_dir(path)
        save_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = save_dir.with_name(f".{save_dir.name}.tmp-{uuid.uuid4().hex}")
        tmp_dir.mkdir(parents=True)
        try:
            sidecar = {"doc_ids": self.doc_ids, "count": len(self.doc_ids)}
            (tmp_dir / _DOC_IDS_FILE).write_text(json.dumps(sidecar), encoding="utf-8")
            if self._index is not None:
                self._index.save(str(tmp_dir), corpus=None, show_progress=False)
            _atomic_replace_dir(tmp_dir, save_dir)
        except BaseException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    def load(self, path: Path) -> None:
        save_dir = _index_dir(path)
        doc_ids_path = save_dir / _DOC_IDS_FILE
        try:
            sidecar = json.loads(doc_ids_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError, OSError) as exc:
            msg = f"No bm25s doc-id manifest at {doc_ids_path}"
            raise FileNotFoundError(msg) from exc
        doc_ids, expected_count = _parse_sidecar(sidecar, doc_ids_path)
        if not doc_ids:
            self.doc_ids = []
            self._index = None
            return
        try:
            index = bm25s.BM25.load(str(save_dir), load_corpus=False)
        except Exception as exc:
            # bm25s raises a mix of FileNotFoundError/JSONDecodeError/ValueError for
            # missing, legacy (pre-bm25s pickle), or corrupt persisted indexes.
            # Normalize to FileNotFoundError so callers can fall back to a rebuild.
            msg = f"No usable bm25s index at {save_dir}"
            raise FileNotFoundError(msg) from exc
        # Defence in depth against a torn write: the sidecar and the bm25s
        # matrix/vocab files are two separate writes even inside the atomic
        # swap's staging directory, so verify they describe the same corpus
        # before trusting either. A mismatch (e.g. a stale matrix left behind
        # by a partially-written temp dir that still got swapped in) is
        # normalized to FileNotFoundError so callers rebuild from the DB.
        matrix_count = index.scores["num_docs"]
        if matrix_count != expected_count or matrix_count != len(doc_ids):
            msg = (
                f"bm25s index at {save_dir} is inconsistent with its doc-id manifest "
                f"({matrix_count} matrix docs vs {len(doc_ids)} manifest doc ids)"
            )
            raise FileNotFoundError(msg)
        self.doc_ids = list(doc_ids)
        self._index = index


def _parse_sidecar(sidecar: object, doc_ids_path: Path) -> tuple[list[str], int]:
    if isinstance(sidecar, list):
        # Legacy sidecar format (plain list) written before the count field
        # was added; treat the list length as the expected count.
        return sidecar, len(sidecar)
    if (
        isinstance(sidecar, dict)
        and isinstance(sidecar.get("doc_ids"), list)
        and isinstance(sidecar.get("count"), int)
    ):
        return sidecar["doc_ids"], sidecar["count"]
    msg = f"Malformed bm25s doc-id manifest at {doc_ids_path}"
    raise FileNotFoundError(msg)


def _atomic_replace_dir(tmp_dir: Path, save_dir: Path) -> None:
    """Swap ``tmp_dir`` into ``save_dir``'s place so readers never see a mix.

    POSIX directory ``rename`` is atomic per call but there is no single
    syscall to swap two directories at once, so this takes two renames:
    the live directory (if any) is renamed out of the way, then the newly
    written directory is renamed into place. A reader landing in the gap
    between those two renames finds no directory at ``save_dir`` and gets
    FileNotFoundError from ``load()``, which is the existing rebuild-trigger
    contract -- so every crash window resolves to fully-old, fully-new, or
    "rebuild", never a mix of old and new files.
    """
    backup_dir = save_dir.with_name(f".{save_dir.name}.old-{uuid.uuid4().hex}")
    if save_dir.exists():
        os.rename(save_dir, backup_dir)
    os.rename(tmp_dir, save_dir)
    if backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _index_dir(path: Path) -> Path:
    return path.parent if path.suffix else path
