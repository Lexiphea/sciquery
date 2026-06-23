"""HTTP logging and in-process metrics."""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp, Message

from sciquery.logging import get_logger

Handler = Callable[[Request], Awaitable[Response]]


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
        body = await _read_replayable_body(request)
        query_hash = _query_hash(body, request.headers.get("content-type", ""))
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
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
                },
            )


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
