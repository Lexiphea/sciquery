"""Embedding namespace registry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict


class RegistryEntry(TypedDict):
    model_name: str
    dim: int
    version: int
    count: int


class EmbeddingRegistry:
    """Persist embedding metadata by namespace."""

    def __init__(self, index_dir: Path | str, filename: str = "embedding_registry.json") -> None:
        self.path = Path(index_dir) / filename
        self.entries: dict[str, RegistryEntry] = {}
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            self.entries = {}
            return
        with self.path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        self.entries = {
            namespace: {
                "model_name": str(entry["model_name"]),
                "dim": int(entry["dim"]),
                "version": int(entry.get("version", 1)),
                "count": int(entry.get("count", 0)),
            }
            for namespace, entry in data.items()
        }

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as file:
            json.dump(self.entries, file, indent=2, sort_keys=True)

    def set_entry(self, namespace: str, model_name: str, dim: int, count: int = 0) -> None:
        previous = self.entries.get(namespace)
        version = previous["version"] if previous else 1
        self.entries[namespace] = {
            "model_name": model_name,
            "dim": dim,
            "version": version,
            "count": count,
        }
        self.save()

    def update_count(self, namespace: str, count: int) -> None:
        entry = self.entries[namespace]
        entry["count"] = count
        self.save()

    def bump_version(self, namespace: str) -> int:
        entry = self.entries[namespace]
        entry["version"] += 1
        self.save()
        return entry["version"]

    def needs_reembed(self, namespace: str, model_name: str, dim: int | None = None) -> bool:
        entry = self.entries.get(namespace)
        if entry is None:
            return True
        if entry["model_name"] != model_name:
            return True
        return dim is not None and entry["dim"] != dim
