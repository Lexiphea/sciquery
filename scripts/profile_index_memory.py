from __future__ import annotations

import argparse
import resource
from pathlib import Path
from sys import platform

import numpy as np

from sciquery.index.hnsw import HnswVectorIndex

DEFAULT_SIZES = (5000, 10000, 15000)


def synthetic_vectors(count: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(count, dim)).astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def profile_index_memory(
    *,
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    dim: int = 768,
    seed: int = 13,
) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    for size in sizes:
        before = rss_mb()
        index = HnswVectorIndex(dim=dim, initial_capacity=size)
        vectors = synthetic_vectors(size, dim, seed + size)
        index.add(list(range(size)), vectors)
        after = rss_mb()
        rows.append(
            {
                "docs": size,
                "dim": dim,
                "index_count": index.count,
                "index_capacity": index.max_elements,
                "rss_before_mb": before,
                "rss_after_mb": after,
                "rss_delta_mb": max(0.0, after - before),
            }
        )
    return rows


def format_markdown(rows: list[dict[str, float | int]]) -> str:
    headers = [
        "docs",
        "dim",
        "index_count",
        "index_capacity",
        "rss_before_mb",
        "rss_after_mb",
        "rss_delta_mb",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_format(row[header]) for header in headers) + " |")
    return "\n".join(lines)


def rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform == "darwin":
        return float(usage / (1024 * 1024))
    return float(usage / 1024)


def _format(value: float | int) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile HNSW index RSS at fixed corpus sizes.")
    parser.add_argument("--dim", type=int, default=None)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args()
    dim = args.dim or 768
    rows = profile_index_memory(dim=dim, seed=args.seed)
    output_dir = Path(args.reports_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "index_memory_profile.md"
    path.write_text(format_markdown(rows) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
