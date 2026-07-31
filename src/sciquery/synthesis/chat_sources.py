from __future__ import annotations

import re
import threading
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_SOURCE_MARKER = re.compile(r"\[S(\d+)\]")
_DEFAULT_WORKER = "default"
_CURRENT_WORKER: ContextVar[str] = ContextVar("sciquery_chat_worker", default=_DEFAULT_WORKER)


@contextmanager
def chat_worker_scope(worker_id: str) -> Iterator[None]:
    token = _CURRENT_WORKER.set(worker_id)
    try:
        yield
    finally:
        _CURRENT_WORKER.reset(token)


class ChatSourceRegistry:
    def __init__(self, *, max_sessions: int = 64, max_sources: int = 64) -> None:
        self.entries: OrderedDict[str, list[dict[str, object]]] = OrderedDict()
        self.max_sessions = max_sessions
        self.max_sources = max_sources
        self._lock = threading.Lock()
        self._active_tokens: dict[str, str] = {}

    def create(
        self,
        token: str,
        sources: list[dict[str, object]] | None = None,
    ) -> None:
        with self._lock:
            seeded: list[dict[str, object]] = []
            markers: set[str] = set()
            for source in sources or []:
                marker = str(source.get("source_id") or "")
                if not re.fullmatch(r"S\d+", marker) or marker in markers:
                    continue
                if _find_source(seeded, source) is not None:
                    continue
                seeded.append(dict(source))
                markers.add(marker)
            self.entries[token] = seeded
            self.entries.move_to_end(token)
            while len(self.entries) > self.max_sessions:
                self.entries.popitem(last=False)

    def register(
        self,
        token: str | None,
        items: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        with self._lock:
            if token not in self.entries:
                return _numbered(items)
            return self._register_locked(token, items)

    def activate(self, token: str, *, worker_id: str | None = None) -> None:
        key = worker_id or _CURRENT_WORKER.get()
        with self._lock:
            if token in self.entries:
                self._active_tokens[key] = token
            else:
                self._active_tokens.pop(key, None)

    @property
    def active_token(self) -> str | None:
        return self.active_token_for()

    def active_token_for(self, worker_id: str | None = None) -> str | None:
        """Return the conversation routed through one Pi RPC worker."""
        key = worker_id or _CURRENT_WORKER.get()
        with self._lock:
            return self._active_tokens.get(key)

    def clear_active(self, token: str, *, worker_id: str | None = None) -> None:
        key = worker_id or _CURRENT_WORKER.get()
        with self._lock:
            if self._active_tokens.get(key) == token:
                self._active_tokens.pop(key, None)

    def register_active(
        self,
        items: list[dict[str, object]],
        *,
        worker_id: str | None = None,
    ) -> list[dict[str, object]]:
        key = worker_id or _CURRENT_WORKER.get()
        with self._lock:
            active_token = self._active_tokens.get(key)
            if active_token not in self.entries:
                return _numbered(items)
            return self._register_locked(active_token, items)

    def cited(self, token: str, text: str) -> list[dict[str, object]]:
        _snapshot, cited = self.snapshot_cited(token, text)
        return cited

    def snapshot_cited(
        self, token: str, text: str
    ) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        """Return (full snapshot, cited subset) from a single marker scan and lock.

        The snapshot preserves registry order with a per-source ``cited`` flag; the
        cited list is the subset in first-appearance marker order.
        """
        markers = list(dict.fromkeys(f"S{match}" for match in _SOURCE_MARKER.findall(text)))
        marker_set = set(markers)
        with self._lock:
            sources = self.entries.get(token, [])
            snapshot = [
                {**source, "cited": str(source.get("source_id")) in marker_set}
                for source in sources
            ]
        by_id = {str(source.get("source_id")): source for source in snapshot}
        cited = [by_id[marker] for marker in markers if marker in by_id]
        return snapshot, cited

    def delete(self, token: str) -> None:
        with self._lock:
            self._active_tokens = {
                worker_id: active_token
                for worker_id, active_token in self._active_tokens.items()
                if active_token != token
            }
            self.entries.pop(token, None)

    def _register_locked(
        self, token: str, items: list[dict[str, object]]
    ) -> list[dict[str, object]]:
        sources = self.entries[token]
        next_number = (
            max(
                (int(str(source["source_id"])[1:]) for source in sources),
                default=0,
            )
            + 1
        )
        registered: list[dict[str, object]] = []
        for item in items:
            existing = _find_source(sources, item)
            if existing is None:
                if len(sources) >= self.max_sources:
                    continue
                existing = {**item, "source_id": f"S{next_number}"}
                next_number += 1
                sources.append(existing)
            registered.append({**item, "source_id": existing["source_id"]})
        return registered


def _numbered(items: list[dict[str, object]]) -> list[dict[str, object]]:
    return [{**item, "source_id": f"S{index}"} for index, item in enumerate(items, start=1)]


def _find_source(
    sources: list[dict[str, object]], item: dict[str, object]
) -> dict[str, object] | None:
    # A note (F14) is identified by its own id. Several notes can share a paper
    # and none of them has a chunk, so the paper-level fallback below would
    # collapse them into one marker.
    note_id = item.get("note_id")
    if note_id:
        return next((source for source in sources if source.get("note_id") == note_id), None)
    chunk_id = item.get("chunk_id")
    paper_id = item.get("paper_id")
    for source in sources:
        if source.get("note_id"):
            continue
        if chunk_id and source.get("chunk_id") == chunk_id:
            return source
        if not chunk_id and paper_id and not source.get("chunk_id"):
            if source.get("paper_id") == paper_id:
                return source
    return None
