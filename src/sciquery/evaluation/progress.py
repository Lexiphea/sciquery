from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

Clock = Callable[[], float]


def _duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def status(message: str) -> None:
    timestamp = datetime.now().astimezone().strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


@dataclass
class ProgressLogger:
    label: str
    total: int
    unit: str
    interval_seconds: float = 5.0
    clock: Clock = time.monotonic
    _started_at: float = field(init=False)
    _last_logged_at: float = field(init=False)

    def __post_init__(self) -> None:
        self._started_at = self.clock()
        self._last_logged_at = self._started_at
        status(f"{self.label} | starting {self.total:,} {self.unit}")

    def update(self, completed: int, *, detail: str = "", force: bool = False) -> None:
        now = self.clock()
        if not force and completed not in {1, self.total}:
            if now - self._last_logged_at < self.interval_seconds:
                return
        self._last_logged_at = now
        elapsed = max(0.0, now - self._started_at)
        rate = completed / elapsed if elapsed > 0 else 0.0
        remaining = max(0, self.total - completed)
        eta = remaining / rate if rate > 0 else 0.0
        percent = completed / self.total * 100 if self.total else 100.0
        suffix = f" | {detail}" if detail else ""
        status(
            f"{self.label} | {completed:,}/{self.total:,} ({percent:5.1f}%)"
            f" | elapsed {_duration(elapsed)} | ETA {_duration(eta)}"
            f" | {rate:.2f} {self.unit}/s{suffix}"
        )
