from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import Any

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp, Message

from sciquery.logging import get_logger

Handler = Callable[[Request], Awaitable[Response]]

CORRELATION_ID_HEADER = "X-Correlation-ID"
_correlation_id: ContextVar[str | None] = ContextVar("correlation_id", default=None)


def get_correlation_id() -> str | None:
    """Return the correlation id bound to the current request, if any."""
    return _correlation_id.get()


class MetricsRegistry:
    def __init__(self) -> None:
        self.requests: defaultdict[str, int] = defaultdict(int)
        self.errors: defaultdict[str, int] = defaultdict(int)
        self.latency_ms_sum: defaultdict[str, float] = defaultdict(float)
        self.latency_ms_count: defaultdict[str, int] = defaultdict(int)

    def record(self, route: str, status: int, duration_ms: float) -> None:
        self.requests[route] += 1
        self.latency_ms_sum[route] += duration_ms
        self.latency_ms_count[route] += 1
        if status >= 500:
            self.errors[route] += 1

    def snapshot(self) -> dict[str, dict[str, float | int]]:
        routes = set(self.requests) | set(self.errors) | set(self.latency_ms_count)
        return {
            route: {
                "requests": self.requests[route],
                "errors": self.errors[route],
                "latency_ms_sum": round(self.latency_ms_sum[route], 3),
                "latency_ms_count": self.latency_ms_count[route],
                "latency_ms_avg": round(
                    self.latency_ms_sum[route] / self.latency_ms_count[route],
                    3,
                )
                if self.latency_ms_count[route]
                else 0.0,
            }
            for route in sorted(routes)
        }


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: ASGIApp, metrics: MetricsRegistry) -> None:
        super().__init__(app)
        self.metrics = metrics
        self.logger = get_logger("sciquery.api")

    async def dispatch(self, request: Request, call_next: Handler) -> Response:
        correlation_id = request.headers.get(CORRELATION_ID_HEADER) or uuid.uuid4().hex
        # Stash on both the request scope (visible to exception handlers) and a
        # contextvar (visible to synchronous call sites within this request).
        request.state.correlation_id = correlation_id
        token = _correlation_id.set(correlation_id)
        body = await _read_replayable_body(request)
        query_hash = _query_hash(body, request.headers.get("content-type", ""))
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers[CORRELATION_ID_HEADER] = correlation_id
            return response
        finally:
            duration_ms = (time.perf_counter() - start) * 1000
            route = _route_name(request)
            self.metrics.record(route, status, duration_ms)
            self.logger.info(
                "http_request",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "route": route,
                    "status": status,
                    "duration_ms": round(duration_ms, 3),
                    "query_sha256": query_hash,
                    "correlation_id": correlation_id,
                },
            )
            _correlation_id.reset(token)


class IdempotencyMiddleware(BaseHTTPMiddleware):
    """Opt-in, single-process best-effort ``Idempotency-Key`` handling.

    When a mutating request carries an ``Idempotency-Key`` header, the first
    response for ``(key, method, path)`` is cached for a short TTL and replayed
    for identical retries; a retry with a different body fingerprint yields
    ``409 IDEMPOTENCY_CONFLICT``. This store is in-memory and per-process, so it
    is a demo/dev convenience only: it does NOT provide durable, cross-worker
    idempotency guarantees. A production implementation would persist keys and
    response fingerprints (e.g. a dedicated table) shared across workers.
    """

    HEADER = "Idempotency-Key"
    _METHODS = frozenset({"POST", "PUT", "PATCH"})
    _DEFAULT_MAX_ENTRIES = 1000

    def __init__(
        self, app: ASGIApp, ttl_seconds: int = 300, max_entries: int = _DEFAULT_MAX_ENTRIES
    ) -> None:
        super().__init__(app)
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._store: dict[tuple[str, str, str], dict[str, Any]] = {}

    async def dispatch(self, request: Request, call_next: Handler) -> Response:
        key = request.headers.get(self.HEADER)
        if not key or request.method not in self._METHODS:
            return await call_next(request)

        body = await _buffer_body(request)
        fingerprint = hashlib.sha256(
            f"{request.method} {request.url.path}\n".encode() + body
        ).hexdigest()
        cache_key = (key, request.method, request.url.path)
        now = time.monotonic()
        self._evict_expired(now)
        entry = self._store.get(cache_key)
        if entry is not None and entry["expires"] > now:
            if entry["fingerprint"] != fingerprint:
                return _idempotency_conflict(request)
            return Response(
                content=entry["body"],
                status_code=entry["status"],
                headers=dict(entry["headers"]),
                media_type=entry["media_type"],
            )

        response = await call_next(request)
        payload = b"".join([chunk async for chunk in response.body_iterator])
        # 5xx outcomes are transient (a correctly-retrying client should get a
        # fresh attempt), so only cache deterministic 2xx/4xx outcomes.
        if response.status_code < 500:
            self._store[cache_key] = {
                "fingerprint": fingerprint,
                "expires": now + self.ttl_seconds,
                "status": response.status_code,
                "body": payload,
                "headers": [
                    (k, v) for k, v in response.headers.items() if k.lower() != "content-length"
                ],
                "media_type": response.media_type,
            }
            self._evict_oldest_over_cap()
        return Response(
            content=payload,
            status_code=response.status_code,
            headers=dict(response.headers),
            media_type=response.media_type,
        )

    def _evict_expired(self, now: float) -> None:
        """Drop expired entries opportunistically so the store doesn't grow unbounded."""
        expired = [k for k, v in self._store.items() if v["expires"] <= now]
        for k in expired:
            del self._store[k]

    def _evict_oldest_over_cap(self) -> None:
        """Enforce ``max_entries`` by dropping the entries closest to expiry."""
        overflow = len(self._store) - self.max_entries
        if overflow <= 0:
            return
        oldest = sorted(self._store, key=lambda k: self._store[k]["expires"])[:overflow]
        for k in oldest:
            del self._store[k]


def _idempotency_conflict(request: Request) -> Response:
    correlation_id = get_correlation_id() or getattr(request.state, "correlation_id", "")
    body = {
        "type": "https://sciquery.local/errors/IDEMPOTENCY_CONFLICT",
        "title": "Idempotency key conflict",
        "status": 409,
        "code": "IDEMPOTENCY_CONFLICT",
        "correlation_id": correlation_id,
        "retryable": False,
        "detail": "Idempotency-Key reused with a different request body.",
    }
    return Response(
        content=json.dumps(body),
        status_code=409,
        media_type="application/problem+json",
    )


async def _buffer_body(request: Request) -> bytes:
    """Read the full request body and make it replayable for downstream apps."""
    body = await request.body()

    async def receive() -> Message:
        return {"type": "http.request", "body": body, "more_body": False}

    request._receive = receive  # noqa: SLF001
    return body


async def _read_replayable_body(request: Request) -> bytes:
    content_type = request.headers.get("content-type", "")
    if "application/json" not in content_type:
        return b""
    body = await request.body()

    async def receive() -> Message:
        return {"type": "http.request", "body": body, "more_body": False}

    request._receive = receive  # noqa: SLF001
    return body


def _query_hash(body: bytes, content_type: str) -> str | None:
    if not body or "application/json" not in content_type:
        return None
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return None
    query = _find_query(payload)
    if query is None:
        return None
    return hashlib.sha256(query.encode("utf-8")).hexdigest()


def _find_query(value: Any) -> str | None:
    if isinstance(value, dict):
        query = value.get("query")
        if isinstance(query, str):
            return query
        for item in value.values():
            found = _find_query(item)
            if found is not None:
                return found
    if isinstance(value, list):
        for item in value:
            found = _find_query(item)
            if found is not None:
                return found
    return None


def _route_name(request: Request) -> str:
    route = request.scope.get("route")
    path = getattr(route, "path", request.url.path)
    return f"{request.method} {path}"
