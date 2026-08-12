from __future__ import annotations

import pytest

from sciquery.evaluation.progress import ProgressLogger


def test_progress_logger_reports_elapsed_rate_eta_and_detail(
    capsys: pytest.CaptureFixture[str],
) -> None:
    times = iter([0.0, 5.0])
    progress = ProgressLogger(
        "[test]",
        10,
        "queries",
        interval_seconds=0.0,
        clock=times.__next__,
    )

    progress.update(5, detail="query=q5")

    output = capsys.readouterr().out
    assert "5/10 ( 50.0%)" in output
    assert "elapsed 00:00:05" in output
    assert "ETA 00:00:05" in output
    assert "1.00 queries/s" in output
    assert "query=q5" in output
