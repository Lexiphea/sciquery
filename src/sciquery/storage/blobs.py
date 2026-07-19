from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Protocol

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class BlobStore(Protocol):
    def put(self, data: bytes) -> str: ...

    def path_for(self, blob_hash: str) -> Path: ...

    def exists(self, blob_hash: str) -> bool: ...


class LocalBlobStore:
    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    def put(self, data: bytes) -> str:
        blob_hash = hashlib.sha256(data).hexdigest()
        path = self.path_for(blob_hash)
        if path.is_file():
            return blob_hash
        self.root.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(dir=self.root)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
            Path(temporary_name).replace(path)
        finally:
            Path(temporary_name).unlink(missing_ok=True)
        return blob_hash

    def path_for(self, blob_hash: str) -> Path:
        if _SHA256_PATTERN.fullmatch(blob_hash) is None:
            raise ValueError("Blob hash must be a lowercase SHA-256 hex digest")
        return self.root / f"{blob_hash}.pdf"

    def exists(self, blob_hash: str) -> bool:
        return self.path_for(blob_hash).is_file()
