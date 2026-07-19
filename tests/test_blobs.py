from __future__ import annotations

import hashlib

import pytest

from sciquery.storage import LocalBlobStore


def test_local_blob_store_put_is_content_addressed_and_idempotent(tmp_path) -> None:
    store = LocalBlobStore(tmp_path / "blobs")
    content = b"%PDF-1.4\nblob\n%%EOF"
    expected_hash = hashlib.sha256(content).hexdigest()

    assert store.put(content) == expected_hash
    assert store.put(content) == expected_hash
    assert store.exists(expected_hash)
    assert store.path_for(expected_hash).read_bytes() == content
    assert list((tmp_path / "blobs").iterdir()) == [store.path_for(expected_hash)]


@pytest.mark.parametrize("blob_hash", ["not-a-hash", "../escape", "A" * 64])
def test_local_blob_store_rejects_invalid_hashes(tmp_path, blob_hash: str) -> None:
    store = LocalBlobStore(tmp_path / "blobs")

    with pytest.raises(ValueError, match="lowercase SHA-256"):
        store.path_for(blob_hash)
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        store.exists(blob_hash)
