from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from sciquery.retrieval.base import RetrievedItem
from sciquery.synthesis.context import ContextAssembler
from sciquery.synthesis.enforcement import CitationEnforcer
from sciquery.synthesis.llm import (
    AnthropicProvider,
    MockLLMProvider,
    OpenAICompatibleProvider,
    get_provider,
)
from sciquery.synthesis.prompts import SYSTEM_PROMPT, build_prompt
from sciquery.synthesis.service import Synthesizer


def test_context_assembly_stable_ids_dedup_and_format() -> None:
    assembler = ContextAssembler(_metadata_lookup)
    context, sources, id_map, source_texts = assembler.assemble(
        [
            _item("p1", "c1", "Lower score but first p1 chunk.", 0.4),
            _item("p2", "c2", "Only p2 chunk.", 0.8),
            _item("p1", "c3", "Best p1 chunk.", 0.9),
            _item("p1", "c4", "Third p1 chunk should be dropped.", 0.1),
        ]
    )

    assert id_map == {"S1": "p1", "S2": "p2"}
    assert set(source_texts) == {"S1", "S2"}
    assert [source.paper_id for source in sources] == ["p1", "p2"]
    assert sources[0].retrieval_score == 0.9
    assert "[S1] Graph Retrieval (Ada Lovelace, 2024) 10.1000/p1" in context
    assert "[S2] Citation Graphs (Grace Hopper, 2023) 10.1000/p2" in context
    assert "Best p1 chunk." in context
    assert "Lower score but first p1 chunk." in context
    assert "Third p1 chunk should be dropped." not in context


def test_context_assembly_token_budget_truncates_lowest_ranked_items() -> None:
    assembler = ContextAssembler(_metadata_lookup, token_budget=35)
    context, sources, id_map, source_texts = assembler.assemble(
        [
            _item("p1", "c1", "Top ranked source text about graph retrieval.", 0.9),
            _item("p2", "c2", "Low ranked source text " * 20, 0.8),
        ]
    )

    assert id_map == {"S1": "p1"}
    assert set(source_texts) == {"S1"}
    assert [source.paper_id for source in sources] == ["p1"]
    assert "Top ranked source text" in context
    assert "Low ranked source text" not in context


def test_prompt_selection_and_default_fallback() -> None:
    context = "[S1] Title (Author, 2024)\nEvidence."

    direct = build_prompt("What works?", context, "direct_answer")
    fallback = build_prompt("What works?", context, "unknown")
    markdown = build_prompt("What works?", context, "markdown")

    assert "Answer the question directly" in direct
    assert "Summarize the literature" in fallback
    assert fallback == markdown
    assert "Sources:\n[S1]" in direct
    assert "Answer only from the provided sources" in SYSTEM_PROMPT


def test_claim_splitting_and_citation_extraction() -> None:
    enforcer = CitationEnforcer()
    answer = """# Findings
Overview:
Graph retrieval improves citation ranking [S1][S2]. What remains unknown?
In summary.
Neural reranking helps precision [S2].
Uncited factual claim."""

    claims = enforcer.split_claims(answer)

    assert claims == [
        "Graph retrieval improves citation ranking [S1][S2].",
        "Neural reranking helps precision [S2].",
        "Uncited factual claim.",
    ]
    assert enforcer.extract_citations(claims[0]) == ["S1", "S2"]
    assert enforcer.extract_citations(claims[2]) == []


def test_validate_statuses_invalid_ids_and_overlap_thresholds() -> None:
    enforcer = CitationEnforcer()
    report = enforcer.validate(
        (
            "Graph neural networks improve citation recommendation [S1]. "
            "Transformers classify protein structures [S1]. "
            "Citation graph edges improve retrieval [S9]. "
            "Uncited claim."
        ),
        {"S1": "p1"},
        {
            "S1": (
                "Graph neural networks improve citation recommendation by modeling citation "
                "edges and retrieval structure."
            )
        },
    )

    assert [claim.support_status for claim in report.claims] == [
        "direct",
        "cited_unverified",
        "unsupported",
        "unsupported",
    ]
    assert report.invalid_citation_ids == ["S9"]
    assert report.hallucination_rate == pytest.approx(0.5)
    assert report.unverified_rate == pytest.approx(0.25)


def test_synthesize_happy_path_with_mock_provider() -> None:
    provider = MockLLMProvider(
        ["Graph retrieval improves citation recommendation using graph edges [S1]."]
    )
    synthesizer = Synthesizer(provider, _metadata_lookup)

    result = synthesizer.synthesize(
        "How does graph retrieval help?",
        [
            _item(
                "p1",
                "c1",
                "Graph retrieval improves citation recommendation using graph edges.",
                0.9,
            )
        ],
        "direct_answer",
    )

    assert result.answer.startswith("Graph retrieval improves")
    assert result.hallucination_rate == 0.0
    assert result.unverified_rate == 0.0
    assert [claim.support_status for claim in result.claims] == ["direct"]
    assert result.sources[0].paper_id == "p1"
    assert result.source_map == {"S1": "p1"}
    assert result.retrieval_debug["retried"] is False
    assert len(provider.calls) == 1


def test_synthesize_retries_once_after_uncited_answer() -> None:
    provider = MockLLMProvider(
        [
            "Graph retrieval improves citation recommendation.",
            "Graph retrieval improves citation recommendation using graph edges [S1].",
        ]
    )
    synthesizer = Synthesizer(provider, _metadata_lookup)

    result = synthesizer.synthesize(
        "How does graph retrieval help?",
        [
            _item(
                "p1",
                "c1",
                "Graph retrieval improves citation recommendation using graph edges.",
                0.9,
            )
        ],
        "direct_answer",
    )

    assert result.hallucination_rate == 0.0
    assert result.retrieval_debug["retried"] is True
    assert len(provider.calls) == 2
    assert "Every sentence must carry a valid [S#] citation" in str(provider.calls[1]["prompt"])


def test_synthesize_retries_and_refuses_all_cited_unverified_answer() -> None:
    provider = MockLLMProvider(
        [
            "Transformers cure cancer [S1].",
            "Transformers cure cancer [S1].",
        ]
    )
    synthesizer = Synthesizer(provider, _metadata_lookup)

    result = synthesizer.synthesize(
        "How does graph retrieval help?",
        [
            _item(
                "p1",
                "c1",
                "Graph retrieval improves citation recommendation using graph edges.",
                0.9,
            )
        ],
        "direct_answer",
    )

    assert result.answer == "insufficient grounded evidence in the retrieved sources"
    assert result.hallucination_rate == 0.0
    assert result.unverified_rate == 1.0
    assert result.retrieval_debug["retried"] is True
    assert all(claim.support_status == "cited_unverified" for claim in result.claims)
    assert len(provider.calls) == 2


def test_synthesize_refusal_paths() -> None:
    provider = MockLLMProvider(["Uncited answer.", "Still uncited."])
    synthesizer = Synthesizer(provider, _metadata_lookup)

    result = synthesizer.synthesize(
        "What is known?",
        [_item("p1", "c1", "Graph retrieval improves citation recommendation.", 0.9)],
        "direct_answer",
    )
    empty_result = synthesizer.synthesize("What is known?", [], "direct_answer")

    assert result.answer == "insufficient grounded evidence in the retrieved sources"
    assert result.hallucination_rate == 1.0
    assert all(claim.support_status == "unsupported" for claim in result.claims)
    assert empty_result.answer == "insufficient grounded evidence in the retrieved sources"
    assert len(provider.calls) == 2


def test_get_provider_factory() -> None:
    settings = SimpleNamespace(
        llm_provider="mock",
        anthropic_model="configured-model",
        anthropic_api_key="key",
    )

    provider = get_provider(settings, mock_responses=["ok"])

    assert isinstance(provider, MockLLMProvider)
    assert provider.complete("", "", 1, 0.0) == "ok"


def test_get_provider_factory_openai_compatible() -> None:
    settings = SimpleNamespace(
        llm_provider="openai-compatible",
        anthropic_model="configured-model",
        anthropic_api_key="key",
        openai_model="openai-model",
        openai_base_url="http://localhost:11434/v1/",
        openai_api_key=None,
        openai_timeout_seconds=12.5,
    )

    provider = get_provider(settings)

    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.model == "openai-model"
    assert provider.base_url == "http://localhost:11434/v1"
    assert provider.api_key is None
    assert provider.timeout_seconds == 12.5


def test_anthropic_provider_request_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    class FakeMessages:
        def create(self, **kwargs: Any) -> object:
            calls.append(kwargs)
            return _anthropic_response("grounded answer")

    class FakeClient:
        messages = FakeMessages()

    monkeypatch.setattr("sciquery.synthesis.llm.Anthropic", lambda api_key: FakeClient())
    provider = AnthropicProvider(model="configured-model", api_key="test-key")

    answer = provider.complete("system text", "prompt text", max_tokens=123, temperature=0.0)

    assert answer == "grounded answer"
    assert calls == [
        {
            "model": "configured-model",
            "max_tokens": 123,
            "system": "system text",
            "messages": [{"role": "user", "content": "prompt text"}],
            "temperature": 0.0,
        }
    ]


def test_anthropic_provider_retries_without_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class FakeBadRequestError(Exception):
        pass

    class FakeMessages:
        def create(self, **kwargs: Any) -> object:
            calls.append(kwargs)
            if len(calls) == 1:
                raise FakeBadRequestError("temperature is not supported for this model")
            return _anthropic_response("fallback answer")

    class FakeClient:
        messages = FakeMessages()

    monkeypatch.setattr("sciquery.synthesis.llm.anthropic.BadRequestError", FakeBadRequestError)
    monkeypatch.setattr("sciquery.synthesis.llm.Anthropic", lambda api_key: FakeClient())
    provider = AnthropicProvider(model="configured-model", api_key="test-key")

    answer = provider.complete("system text", "prompt text", max_tokens=123, temperature=0.0)

    assert answer == "fallback answer"
    assert calls[0]["temperature"] == 0.0
    assert "temperature" not in calls[1]


def test_openai_compatible_provider_request_shape() -> None:
    calls: list[dict[str, Any]] = []

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"choices": [{"message": {"content": "grounded answer"}}]}

    class FakeClient:
        def post(self, url: str, **kwargs: Any) -> FakeResponse:
            calls.append({"url": url, **kwargs})
            return FakeResponse()

    provider = OpenAICompatibleProvider(
        model="configured-model",
        api_key="test-key",
        base_url="https://example.test/v1/",
        client=FakeClient(),  # type: ignore[arg-type]
    )

    answer = provider.complete("system text", "prompt text", max_tokens=123, temperature=0.0)

    assert answer == "grounded answer"
    assert calls == [
        {
            "url": "https://example.test/v1/chat/completions",
            "headers": {
                "Content-Type": "application/json",
                "Authorization": "Bearer test-key",
            },
            "json": {
                "model": "configured-model",
                "messages": [
                    {"role": "system", "content": "system text"},
                    {"role": "user", "content": "prompt text"},
                ],
                "max_tokens": 123,
                "temperature": 0.0,
            },
        }
    ]


def test_openai_compatible_provider_allows_missing_key() -> None:
    calls: list[dict[str, Any]] = []

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {
                "choices": [
                    {"message": {"content": [{"type": "text", "text": "local answer"}]}}
                ]
            }

    class FakeClient:
        def post(self, url: str, **kwargs: Any) -> FakeResponse:
            calls.append({"url": url, **kwargs})
            return FakeResponse()

    provider = OpenAICompatibleProvider(
        model="local-model",
        base_url="http://localhost:11434/v1",
        client=FakeClient(),  # type: ignore[arg-type]
    )

    assert provider.complete("system", "prompt", max_tokens=10, temperature=0.0) == "local answer"
    assert calls[0]["headers"] == {"Content-Type": "application/json"}


def _item(paper_id: str, chunk_id: str, text: str, score: float) -> RetrievedItem:
    return RetrievedItem(paper_id=paper_id, chunk_id=chunk_id, text=text, score=score)


def _metadata_lookup(paper_id: str) -> dict[str, object]:
    metadata = {
        "p1": {
            "title": "Graph Retrieval",
            "authors": ["Ada Lovelace"],
            "year": 2024,
            "doi": "10.1000/p1",
            "citation_context": "Cited for retrieval.",
        },
        "p2": {
            "title": "Citation Graphs",
            "authors": ["Grace Hopper"],
            "year": 2023,
            "doi": "10.1000/p2",
        },
    }
    return metadata[paper_id]


def _anthropic_response(text: str) -> object:
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])
