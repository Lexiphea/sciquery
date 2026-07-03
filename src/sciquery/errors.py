from __future__ import annotations

from dataclasses import dataclass
from typing import Any

PROBLEM_CONTENT_TYPE = "application/problem+json"
_PROBLEM_TYPE_BASE = "https://sciquery.local/errors/"


class ComponentUnavailable(RuntimeError):
    """A required runtime component (index, provider, dependency) is unavailable."""


@dataclass(frozen=True)
class ErrorSpec:
    """Stable catalogue entry: HTTP status, human title, retry guidance."""

    status: int
    title: str
    retryable: bool


# Stable SciQuery error codes (see 09-api-and-contracts/ERROR-CATALOGUE.md).
# `retryable` is a coarse hint; codes the catalogue marks "conditional/later"
# are surfaced as retryable=False here and callers use status + Retry-After.
ERROR_CATALOGUE: dict[str, ErrorSpec] = {
    "VALIDATION_ERROR": ErrorSpec(400, "Request validation failed", False),
    "AUTH_REQUIRED": ErrorSpec(401, "Authentication required", False),
    "FORBIDDEN": ErrorSpec(403, "Operation not permitted", False),
    "NOT_FOUND": ErrorSpec(404, "Resource not found", False),
    "METHOD_NOT_ALLOWED": ErrorSpec(405, "HTTP method not allowed for this resource", False),
    "CONFLICT": ErrorSpec(409, "State transition conflict", False),
    "IDEMPOTENCY_CONFLICT": ErrorSpec(409, "Idempotency key conflict", False),
    "SNAPSHOT_NOT_READY": ErrorSpec(409, "Snapshot not ready", False),
    "INDEX_NOT_READY": ErrorSpec(409, "Index not ready", False),
    "LICENSE_POLICY_BLOCK": ErrorSpec(422, "Blocked by source license policy", False),
    "SYNTHESIS_SCHEMA_INVALID": ErrorSpec(422, "Synthesis output failed schema", False),
    "SYNTHESIS_VERIFICATION_FAILED": ErrorSpec(422, "Synthesis failed verification", False),
    "SOURCE_RATE_LIMITED": ErrorSpec(429, "Source rate limited", True),
    "INTERNAL_ERROR": ErrorSpec(500, "Internal server error", False),
    "DEPENDENCY_UNAVAILABLE": ErrorSpec(503, "Dependency unavailable", True),
    "PROVIDER_UNAVAILABLE": ErrorSpec(503, "Synthesis provider unavailable", True),
    "PROVIDER_AUTH_REQUIRED": ErrorSpec(503, "Provider authentication required", False),
    "JOB_NOT_RETRYABLE": ErrorSpec(409, "Job not retryable", False),
    "SEARCH_TIMEOUT": ErrorSpec(504, "Search timed out", True),
}

# Default code for a bare HTTP status (e.g. framework-raised HTTPException).
_STATUS_TO_CODE: dict[int, str] = {
    400: "VALIDATION_ERROR",
    401: "AUTH_REQUIRED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    409: "CONFLICT",
    413: "VALIDATION_ERROR",
    422: "VALIDATION_ERROR",
    429: "SOURCE_RATE_LIMITED",
    500: "INTERNAL_ERROR",
    503: "DEPENDENCY_UNAVAILABLE",
    504: "SEARCH_TIMEOUT",
}


def code_for_status(status: int) -> str:
    """Map an HTTP status to the closest stable catalogue code."""
    if status in _STATUS_TO_CODE:
        return _STATUS_TO_CODE[status]
    return "INTERNAL_ERROR" if status >= 500 else "VALIDATION_ERROR"


class SciQueryError(Exception):
    """Application error carrying a stable catalogue code."""

    def __init__(
        self,
        code: str,
        detail: str | None = None,
        *,
        retry_after_seconds: int | None = None,
    ) -> None:
        self.spec = ERROR_CATALOGUE[code]
        super().__init__(detail or self.spec.title)
        self.code = code
        self.detail = detail
        self.retry_after_seconds = retry_after_seconds


def problem_dict(
    code: str,
    *,
    status: int,
    correlation_id: str,
    detail: str | None = None,
    retryable: bool | None = None,
    retry_after_seconds: int | None = None,
    errors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build an RFC 7807 problem+json compatible body with a SciQuery code."""
    spec = ERROR_CATALOGUE.get(code)
    body: dict[str, Any] = {
        "type": f"{_PROBLEM_TYPE_BASE}{code}",
        "title": spec.title if spec else "Error",
        "status": status,
        "code": code,
        "correlation_id": correlation_id,
        "retryable": (spec.retryable if spec else False) if retryable is None else retryable,
    }
    if detail is not None:
        body["detail"] = detail
    if retry_after_seconds is not None:
        body["retry_after_seconds"] = retry_after_seconds
    if errors:
        body["errors"] = errors
    return body
