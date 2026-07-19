from __future__ import annotations

import logging
from typing import Any

import pytest

from sciquery.ingestion.alerts import emit_ingestion_alert
from sciquery.models import IngestionJob


def _job(**overrides: Any) -> IngestionJob:
    values = {
        "job_id": "job-1",
        "source": "arxiv",
        "status": "failed",
        "params": {"query": "rag"},
        "papers_discovered": 3,
        "papers_downloaded": 0,
        "papers_processed": 0,
        "papers_failed": 3,
        "error_log": ["first", "second"],
    }
    values.update(overrides)
    return IngestionJob(**values)


def test_failed_job_posts_webhook_and_logs_warning(caplog: pytest.LogCaptureFixture) -> None:
    calls: list[dict[str, Any]] = []

    def post(url: str, **kwargs: Any) -> None:
        calls.append({"url": url, **kwargs})

    caplog.set_level(logging.WARNING)
    emitted = emit_ingestion_alert(_job(), webhook_url="https://alerts.test", post=post)

    assert emitted is True
    assert calls[0]["url"] == "https://alerts.test"
    assert calls[0]["json"]["job_id"] == "job-1"
    assert calls[0]["json"]["status"] == "failed"
    assert calls[0]["json"]["error_log"] == ["first", "second"]
    assert "ingestion_job_alert" in caplog.text


def test_completed_job_over_failure_threshold_alerts() -> None:
    calls: list[dict[str, Any]] = []

    def post(url: str, **kwargs: Any) -> None:
        calls.append({"url": url, **kwargs})

    emitted = emit_ingestion_alert(
        _job(status="completed", papers_processed=1, papers_failed=2),
        webhook_url="https://alerts.test",
        failure_rate_threshold=0.5,
        post=post,
    )

    assert emitted is True
    assert calls[0]["json"]["failure_rate"] == 2 / 3


def test_unconfigured_webhook_still_logs_warning(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)

    emitted = emit_ingestion_alert(_job(), webhook_url=None)

    assert emitted is True
    assert "ingestion_job_alert" in caplog.text


def test_under_threshold_does_not_alert(caplog: pytest.LogCaptureFixture) -> None:
    calls: list[dict[str, Any]] = []

    def post(url: str, **kwargs: Any) -> None:
        calls.append({"url": url, **kwargs})

    caplog.set_level(logging.WARNING)
    emitted = emit_ingestion_alert(
        _job(status="completed", papers_processed=3, papers_failed=1),
        webhook_url="https://alerts.test",
        failure_rate_threshold=0.5,
        post=post,
    )

    assert emitted is False
    assert calls == []
    assert "ingestion_job_alert" not in caplog.text


def test_webhook_non_success_is_logged_without_failing_job(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class RejectedResponse:
        def raise_for_status(self) -> None:
            raise RuntimeError("webhook returned 503")

    caplog.set_level(logging.ERROR)
    emitted = emit_ingestion_alert(
        _job(),
        webhook_url="https://alerts.test",
        post=lambda *args, **kwargs: RejectedResponse(),
    )

    assert emitted is True
    assert "ingestion_alert_delivery_failed" in caplog.text
    assert "webhook returned 503" in caplog.text
