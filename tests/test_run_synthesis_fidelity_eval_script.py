from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from scripts.run_synthesis_fidelity_eval import (
    _CachedProvider,
    _condition_claims,
    _judge,
    _raw_document,
    summarize,
)

from sciquery.synthesis.base import BaseLLMProvider


def _answer_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index in range(40):
        question_type = "insufficient_evidence" if index < 8 else "single_paper_factual"
        for prefix, graph_enabled in (("text", False), ("graph", True)):
            for suffix, verification_enabled in (("unverified", False), ("verified", True)):
                rows.append(
                    {
                        "question_id": f"Q{index:03d}",
                        "condition": f"{prefix}_{suffix}",
                        "question_type": question_type,
                        "unsupported_claim_rate": 0.1 if graph_enabled else 0.2,
                        "citation_validity": 1.0,
                        "citation_completeness": 1.0,
                        "claim_support_precision": 0.9 if graph_enabled else 0.8,
                        "fully_grounded": verification_enabled,
                        "refusal_label": (
                            "correctly_refused_because_evidence_was_insufficient"
                            if question_type == "insufficient_evidence" and verification_enabled
                            else "not_applicable"
                        ),
                    }
                )
    return rows


def test_synthesis_summary_covers_40_questions_and_four_conditions() -> None:
    answer_rows = _answer_rows()

    summary = summarize(answer_rows)

    assert len(answer_rows) == 160
    condition_rows = [row for row in summary if row["row_type"] == "condition_mean"]
    assert {row["condition"] for row in condition_rows} == {
        "text_unverified",
        "text_verified",
        "graph_unverified",
        "graph_verified",
    }
    graph_unsupported = next(
        row
        for row in summary
        if row["condition"] == "graph_minus_text" and row["metric"] == "unsupported_claim_rate"
    )
    assert graph_unsupported["value"] == pytest.approx(-0.1)
    assert graph_unsupported["questions"] == 40


def test_verification_conditions_reuse_the_same_document_claims() -> None:
    claims = [{"claim_id": "C1", "text": "claim", "citations": []}]

    assert _condition_claims("raw answer", claims, verification_enabled=False) is claims
    assert _condition_claims("verified answer", claims, verification_enabled=True) is claims
    assert (
        _condition_claims("insufficient grounded evidence", claims, verification_enabled=True) == []
    )


def test_llm_cache_reuses_exact_completion_across_provider_instances(tmp_path: Path) -> None:
    calls = 0

    class Provider(BaseLLMProvider):
        def complete(self, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
            nonlocal calls
            del system, prompt, max_tokens, temperature
            calls += 1
            return "cached response"

    cache_path = tmp_path / "llm-cache.json"
    first = _CachedProvider(Provider(), cache_path)

    assert first.complete("s", "p", 10, 0.0) == "cached response"
    second = _CachedProvider(Provider(), cache_path)
    assert second.complete("s", "p", 10, 0.0) == "cached response"
    assert calls == 1


def test_legacy_or_failed_synthesis_is_recorded_instead_of_aborting() -> None:
    result = SimpleNamespace(
        document=None,
        answer="insufficient grounded evidence",
        claims=[],
    )

    answer, claims, schema_valid = _raw_document(result)

    assert answer == "insufficient grounded evidence"
    assert claims == []
    assert schema_valid is False


def test_judge_retries_invalid_json_once() -> None:
    responses = iter(
        [
            "not json",
            '{"claims": [], "refusal_label": '
            '"correctly_refused_because_evidence_was_insufficient"}',
        ]
    )
    prompts: list[str] = []

    class Provider(BaseLLMProvider):
        def complete(
            self, system: str, prompt: str, max_tokens: int, temperature: float
        ) -> str:
            del system, max_tokens, temperature
            prompts.append(prompt)
            return next(responses)

    class State:
        llm_provider = Provider()

    judgment = _judge(
        State(),
        question="An unanswerable question?",
        answer="insufficient evidence",
        claims=[],
        evidence_sources=[],
    )

    assert judgment["claims"] == []
    assert len(prompts) == 2
    assert all("graph_enabled" not in prompt for prompt in prompts)
    assert all("verification_enabled" not in prompt for prompt in prompts)
