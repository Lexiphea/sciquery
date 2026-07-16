from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import httpx

from sciquery.models import IngestionJob

logger = logging.getLogger(__name__)

PostFn = Callable[..., Any]


def emit_ingestion_alert(
    job: IngestionJob,
    *,
    webhook_url: str | None = None,
    failure_rate_threshold: float = 0.5,
    post: PostFn = httpx.post,
) -> bool:
    total = int(job.papers_processed or 0) + int(job.papers_failed or 0)
    failure_rate = (int(job.papers_failed or 0) / total) if total else 0.0
    should_alert = job.status == "failed" or (
        job.status == "completed" and failure_rate > failure_rate_threshold
    )
    if not should_alert:
        return False

    payload = _payload(job, failure_rate)
    logger.warning("ingestion_job_alert", extra={"ingestion_alert": payload})
    if webhook_url:
        try:
            response = post(webhook_url, json=payload, timeout=5)
            raise_for_status = getattr(response, "raise_for_status", None)
            if callable(raise_for_status):
                raise_for_status()
        except Exception:
            logger.exception("ingestion_alert_delivery_failed")
    return True


def _payload(job: IngestionJob, failure_rate: float) -> dict[str, Any]:
    params = job.params or {}
    return {
        "job_id": job.job_id,
        "source": job.source,
        "status": job.status,
        "stage": job.stage,
        "failure_code": job.failure_code,
        "retry_eligible": bool(job.retry_eligible),
        "quarantined": bool(job.quarantined),
        "query": params.get("query"),
        "papers_discovered": job.papers_discovered,
        "papers_downloaded": job.papers_downloaded,
        "papers_processed": job.papers_processed,
        "papers_failed": job.papers_failed,
        "failure_rate": failure_rate,
        "error_log": list(job.error_log or [])[:5],
    }
