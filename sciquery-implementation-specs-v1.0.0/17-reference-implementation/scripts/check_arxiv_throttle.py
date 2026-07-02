#!/usr/bin/env python3
"""Offline contract check for arXiv throttle configuration.

This does not call arXiv. It proves that the configuration model cannot be set below
one request per three seconds or above one concurrent source connection.
"""
from __future__ import annotations

from pydantic import ValidationError
from sciquery.config import Settings


def must_fail(**overrides: object) -> None:
    try:
        Settings(**overrides)
    except ValidationError:
        return
    raise AssertionError(f"configuration unexpectedly accepted: {overrides}")


must_fail(arxiv_min_interval_seconds=2.99)
must_fail(arxiv_max_connections=2)
assert Settings().arxiv_min_interval_seconds >= 3.0
assert Settings().arxiv_max_connections == 1
print("arXiv throttle configuration contract passed")
