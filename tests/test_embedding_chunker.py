from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sciquery.embedding.chunker import build_paper_text, chunk_sections
from sciquery.embedding.registry import EmbeddingRegistry
from sciquery.embedding.sentence_transformer import SentenceTransformerEmbedder
from sciquery.parsing.base import Section
from test_embedding_helpers import FakeEmbedder


def test_chunk_sections_respects_section_boundaries_and_counts() -> None:
    sections = [
        Section(name="Intro", text="alpha beta gamma delta.", page_start=1, page_end=1),
        Section(name="Methods", text="epsilon zeta eta theta.", page_start=2, page_end=3),
    ]

    chunks = chunk_sections(sections, "paper-1", chunk_size_tokens=10, overlap_tokens=2)

    assert [chunk["section_name"] for chunk in chunks] == ["Intro", "Methods"]
    assert chunks[0]["text"] == "alpha beta gamma delta."
    assert chunks[1]["text"] == "epsilon zeta eta theta."
    assert [chunk["token_count"] for chunk in chunks] == [4, 4]
    assert chunks[0]["paper_id"] == "paper-1"


def test_chunk_sections_splits_long_sections_with_overlap() -> None:
    text = (
        "one two three four five. "
        "six seven eight nine ten. "
        "eleven twelve thirteen fourteen fifteen."
    )
    chunks = chunk_sections(
        [Section(name="Results", text=text, page_start=4, page_end=5)],
        "paper-1",
        chunk_size_tokens=7,
        overlap_tokens=2,
    )

    assert len(chunks) > 1
    assert {chunk["section_name"] for chunk in chunks} == {"Results"}
    first_words = chunks[0]["text"].split()
    second_words = chunks[1]["text"].split()
    assert first_words[-2:] == second_words[:2]
    assert all(chunk["token_count"] <= 7 for chunk in chunks)


def test_chunk_sections_splits_long_sentence() -> None:
    text = " ".join(f"token{i}" for i in range(17))

    chunks = chunk_sections(
        [Section(name="Long", text=text)],
        "paper-1",
        chunk_size_tokens=6,
        overlap_tokens=2,
    )

    assert len(chunks) >= 3
    assert all(chunk["token_count"] <= 6 for chunk in chunks)
    assert chunks[0]["text"].split()[-2:] == chunks[1]["text"].split()[:2]


def test_chunk_sections_does_not_emit_overlap_only_tail() -> None:
    text = " ".join(f"token{i}" for i in range(6))

    chunks = chunk_sections(
        [Section(name="Exact", text=text)],
        "paper-1",
        chunk_size_tokens=6,
        overlap_tokens=2,
    )

    assert len(chunks) == 1
    assert chunks[0]["token_count"] == 6


def test_build_paper_text_weights_title() -> None:
    text = build_paper_text(
        "A Useful Paper",
        "This is the abstract.",
        [Section(name="Conclusion", text="Strong results.")],
    )

    assert text.count("A Useful Paper") == 2
    assert "This is the abstract." in text
    assert "Conclusion\nStrong results." in text


def test_fake_embedder_is_deterministic_and_normalized() -> None:
    embedder = FakeEmbedder(dim=6)

    first = embedder.embed_query("same text")
    second = embedder.embed_query("same text")
    other = embedder.embed_query("other text")

    assert first.shape == (6,)
    assert first.tolist() == second.tolist()
    assert first.tolist() != other.tolist()
    assert round(float((first**2).sum()), 6) == 1.0


def test_embedding_registry_version_bump_logic(tmp_path: Path) -> None:
    registry = EmbeddingRegistry(tmp_path)

    assert registry.needs_reembed("papers", "model-a", dim=3)

    registry.set_entry("papers", "model-a", dim=3, count=10)
    assert not registry.needs_reembed("papers", "model-a", dim=3)
    assert registry.needs_reembed("papers", "model-b", dim=3)
    assert registry.needs_reembed("papers", "model-a", dim=4)
    assert registry.bump_version("papers") == 2

    reloaded = EmbeddingRegistry(tmp_path)
    assert reloaded.entries["papers"]["version"] == 2
    assert reloaded.entries["papers"]["count"] == 10


def test_sentence_transformer_embedder_truncates_and_renormalizes() -> None:
    class Model:
        def encode(self, texts: list[str], **_: object) -> np.ndarray:
            return np.asarray([[3.0, 4.0, 12.0, 0.0] for _text in texts], dtype=np.float32)

    embedder = SentenceTransformerEmbedder("fake-model", target_dim=2)
    embedder._model = Model()

    vectors = embedder.embed_texts(["paper text"])

    assert vectors.shape == (1, 2)
    assert vectors[0].tolist() == pytest.approx([0.6, 0.8])


def test_sentence_transformer_model_is_constructed_once_across_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructed = 0
    devices: list[str | None] = []

    class Model:
        def __init__(self, _name: str, *, device: str | None = None) -> None:
            nonlocal constructed
            devices.append(device)
            constructed += 1
            time.sleep(0.02)

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=Model),
    )
    embedder = SentenceTransformerEmbedder("fake-model", device="cuda:1")

    with ThreadPoolExecutor(max_workers=8) as executor:
        models = list(executor.map(lambda _index: embedder._get_model(), range(8)))

    assert constructed == 1
    assert devices == ["cuda:1"]
    assert all(model is models[0] for model in models)


def test_sentence_transformer_embed_texts_empty_input_returns_empty_array() -> None:
    embedder = SentenceTransformerEmbedder("fake-model", target_dim=4)

    result = embedder.embed_texts([])

    assert result.shape == (0, 4)


def test_sentence_transformer_target_dim_must_be_positive() -> None:
    class Model:
        def encode(self, texts: list[str], **_: object) -> np.ndarray:
            return np.asarray([[1.0, 2.0] for _text in texts], dtype=np.float32)

    embedder = SentenceTransformerEmbedder("fake-model", target_dim=0)
    embedder._model = Model()

    with pytest.raises(ValueError, match="must be positive"):
        embedder.embed_texts(["x"])


def test_sentence_transformer_target_dim_cannot_exceed_model_dim() -> None:
    class Model:
        def encode(self, texts: list[str], **_: object) -> np.ndarray:
            return np.asarray([[1.0, 2.0] for _text in texts], dtype=np.float32)

    embedder = SentenceTransformerEmbedder("fake-model", target_dim=5)
    embedder._model = Model()

    with pytest.raises(ValueError, match="exceeds embedding dim"):
        embedder.embed_texts(["x"])


def test_sentence_transformer_embed_query_delegates_to_embed_texts() -> None:
    class Model:
        def encode(self, texts: list[str], **_: object) -> np.ndarray:
            return np.asarray([[0.0, 3.0, 4.0] for _text in texts], dtype=np.float32)

    embedder = SentenceTransformerEmbedder("fake-model")
    embedder._model = Model()

    vector = embedder.embed_query("hello")

    assert vector.tolist() == pytest.approx([0.0, 0.6, 0.8])


def test_embedding_registry_update_count_persists(tmp_path: Path) -> None:
    registry = EmbeddingRegistry(tmp_path)
    registry.set_entry("papers", "model-a", dim=3, count=1)

    registry.update_count("papers", 42)

    reloaded = EmbeddingRegistry(tmp_path)
    assert reloaded.entries["papers"]["count"] == 42


def test_chunk_sections_rejects_non_positive_chunk_size() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        chunk_sections(
            [Section(name="Intro", text="alpha beta")],
            "paper-1",
            chunk_size_tokens=0,
            overlap_tokens=0,
        )


def test_chunk_sections_empty_section_text_produces_no_chunks() -> None:
    sections = [
        Section(name="Empty", text="   "),
        Section(name="Real", text="alpha beta gamma"),
    ]

    chunks = chunk_sections(sections, "paper-1", chunk_size_tokens=10, overlap_tokens=2)

    assert [chunk["section_name"] for chunk in chunks] == ["Real"]


def test_chunk_sections_zero_overlap_produces_disjoint_chunks() -> None:
    text = " ".join(f"token{i}" for i in range(12))

    chunks = chunk_sections(
        [Section(name="Body", text=text)],
        "paper-1",
        chunk_size_tokens=5,
        overlap_tokens=0,
    )

    all_words = [word for chunk in chunks for word in chunk["text"].split()]
    assert all_words == text.split()  # no word repeated across a chunk boundary


def test_chunk_sections_long_single_sentence_fills_overlap_room_without_losing_words() -> None:
    # No sentence punctuation mid-text forces the whole section into one
    # segment, exercising the room-filling branch that tops up a short
    # overlap-only carryover with the next words instead of flushing early.
    text = " ".join(
        [
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
            "twenty.",
        ]
    )

    chunks = chunk_sections(
        [Section(name="Body", text=text)],
        "paper-1",
        chunk_size_tokens=5,
        overlap_tokens=3,
    )

    assert all(chunk["token_count"] <= 5 for chunk in chunks)
    seen_words: list[str] = []
    for chunk in chunks:
        seen_words.extend(chunk["text"].split())
    assert set(seen_words) == set(text.split())  # every word survives the split


def test_build_paper_text_accepts_plain_string_sections() -> None:
    text = build_paper_text("Title", "Abstract text.", ["Plain section body."])

    assert "Plain section body." in text
