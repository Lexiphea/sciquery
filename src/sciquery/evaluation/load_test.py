from __future__ import annotations

import resource
import statistics
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from sys import platform

try:
    import psutil
except ImportError:  # pragma: no cover - environment-dependent optional helper
    psutil = None

Clock = Callable[[], float]


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def run_load_test(
    request_fn: Callable[[str], object],
    queries: list[str],
    concurrency: int = 100,
    clock: Clock = time.monotonic,
) -> dict:
    if concurrency <= 0:
        msg = "concurrency must be positive"
        raise ValueError(msg)
    lock = threading.Lock()

    def now() -> float:
        with lock:
            return clock()

    total_start = now()
    memory_before = _rss_mb()
    latencies: list[float] = []
    queue_delays: list[float] = []
    failures = 0

    def worker(query: str, submitted_at: float) -> tuple[float, float, bool]:
        started_at = now()
        failed = False
        try:
            request_fn(query)
        except Exception:
            failed = True
        ended_at = now()
        return max(0.0, ended_at - started_at), max(0.0, started_at - submitted_at), failed

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = []
        for query in queries:
            submitted_at = now()
            futures.append(executor.submit(worker, query, submitted_at))
        for future in as_completed(futures):
            latency, queue_delay, failed = future.result()
            latencies.append(latency)
            queue_delays.append(queue_delay)
            failures += int(failed)

    total_time = max(0.0, now() - total_start)
    memory_after = _rss_mb()
    memory_peak = max(memory_before, memory_after, _peak_rss_mb())
    total = len(queries)
    return {
        "p50_latency": _percentile(latencies, 0.50),
        "p95_latency": _percentile(latencies, 0.95),
        "p99_latency": _percentile(latencies, 0.99),
        "throughput_qps": total / total_time if total_time > 0 else float(total),
        "failure_rate": failures / total if total else 0.0,
        "queue_delay_p50": _percentile(queue_delays, 0.50),
        "queue_delay_p95": _percentile(queue_delays, 0.95),
        "queue_delay_mean": statistics.fmean(queue_delays) if queue_delays else 0.0,
        "total_time": total_time,
        "requests": total,
        "failures": failures,
        "memory_before_mb": memory_before,
        "memory_peak_mb": memory_peak,
        "memory_after_mb": memory_after,
    }


def _rss_mb() -> float:
    if psutil is not None:
        return float(psutil.Process().memory_info().rss / (1024 * 1024))
    return _peak_rss_mb()


def _peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform == "darwin":
        return float(usage / (1024 * 1024))
    return float(usage / 1024)
