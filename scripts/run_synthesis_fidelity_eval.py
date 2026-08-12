"""Run a 2x2 graph/verification synthesis-fidelity evaluation and export CSV."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from statistics import fmean
from threading import Lock
from typing import Any, Protocol

from sqlalchemy import select

from sciquery.api.container import AppState
from sciquery.config import get_settings
from sciquery.db import init_db
from sciquery.evaluation import config_hash
from sciquery.evaluation.progress import ProgressLogger, status
from sciquery.models import Citation, EvidencePackageRecord, Paper
from sciquery.retrieval import RetrievalMode
from sciquery.synthesis.base import BaseLLMProvider
from sciquery.synthesis.llm import normalize_provider_name
from sciquery.synthesis.pi_rpc import PiRpcCompletionProvider

_QUESTION_TYPES = (
    "single_paper_factual",
    "multi_paper_comparison",
    "conflicting_evidence",
    "insufficient_evidence",
    "citation_graph_context",
)
_LABELS = {
    "supported",
    "partially_or_indirectly_supported",
    "unsupported",
    "contradicted",
}
_REFUSAL = "correctly_refused_because_evidence_was_insufficient"
_DEFAULT_PI_MODEL = "gpt-5.6-luna"
_DEFAULT_PI_THINKING_LEVEL = "medium"


class HasLlmProvider(Protocol):
    @property
    def llm_provider(self) -> BaseLLMProvider: ...


class _CachedProvider(BaseLLMProvider):
    def __init__(
        self,
        provider: BaseLLMProvider,
        path: Path,
        *,
        namespace: str | None = None,
    ) -> None:
        self.provider = provider
        self.path = path
        self.namespace = namespace or type(provider).__qualname__
        self._lock = Lock()
        self.hits = 0
        self.misses = 0
        self._responses: dict[str, str] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )

    def complete(self, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
        cache_key = hashlib.sha256(
            json.dumps(
                {
                    "namespace": self.namespace,
                    "system": system,
                    "prompt": prompt,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        with self._lock:
            cached = self._responses.get(cache_key)
        if cached is not None:
            self.hits += 1
            status(f"[synthesis LLM] cache hit | hits={self.hits:,} misses={self.misses:,}")
            return cached
        self.misses += 1
        status(
            f"[synthesis LLM] cache miss; requesting {self.namespace} "
            f"| hits={self.hits:,} misses={self.misses:,}"
        )
        started_at = time.monotonic()
        response = self.provider.complete(system, prompt, max_tokens, temperature)
        status(f"[synthesis LLM] response received in {time.monotonic() - started_at:.1f}s")
        with self._lock:
            self._responses[cache_key] = response
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(self.path.suffix + ".tmp")
            temporary.write_text(
                json.dumps(self._responses, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            temporary.replace(self.path)
        return response


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _as_float(value: object) -> float:
    if isinstance(value, int | float | str):
        return float(value)
    raise TypeError(f"expected a number, got {type(value).__name__}")


def _write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _json_value(text: str) -> Any:
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        for opener, closer in (("[", "]"), ("{", "}")):
            start, end = cleaned.find(opener), cleaned.rfind(closer)
            if start >= 0 and end > start:
                try:
                    return json.loads(cleaned[start : end + 1])
                except json.JSONDecodeError:
                    continue
        raise


def _question_material(state: AppState, *, seed: int) -> str:
    with state.session_factory() as session:
        papers = session.scalars(
            select(Paper).where(Paper.abstract.is_not(None)).order_by(Paper.paper_id)
        ).all()
        citations = session.scalars(
            select(Citation)
            .where(Citation.cited_paper_id.is_not(None), Citation.context_sentence.is_not(None))
            .order_by(Citation.citation_id)
        ).all()
    rng = random.Random(seed)
    sampled_papers = rng.sample(papers, min(24, len(papers)))
    sampled_citations = rng.sample(citations, min(16, len(citations)))
    paper_by_id = {paper.paper_id: paper for paper in papers}
    lines = ["PAPERS:"]
    for paper in sampled_papers:
        abstract = " ".join((paper.abstract or "").split())[:700]
        lines.append(f"[{paper.paper_id}] {paper.title}\n{abstract}")
    lines.append("\nCITATION CONTEXTS:")
    for citation in sampled_citations:
        citing = paper_by_id.get(citation.citing_paper_id)
        cited = paper_by_id.get(str(citation.cited_paper_id))
        lines.append(
            f"{getattr(citing, 'title', citation.citing_paper_id)} -> "
            f"{getattr(cited, 'title', citation.cited_paper_id)}: {citation.context_sentence}"
        )
    return "\n\n".join(lines)


def generate_questions(state: AppState, *, count: int, seed: int) -> list[dict[str, str]]:
    if count < len(_QUESTION_TYPES):
        raise ValueError(f"question count must be at least {len(_QUESTION_TYPES)}")
    material = _question_material(state, seed=seed)
    base, remainder = divmod(count, len(_QUESTION_TYPES))
    requested = {
        question_type: base + int(index < remainder)
        for index, question_type in enumerate(_QUESTION_TYPES)
    }
    prompt = f"""Create exactly {count} representative research questions using the corpus material.
Return only a JSON array. Each object must have question_type and question.
Use these exact type counts: {json.dumps(requested)}.

Rules:
- Single-paper factual questions must be answerable from one supplied paper.
- Multi-paper comparisons must require at least two supplied papers.
- Conflicting-evidence questions must ask the answer to surface disagreement or uncertainty.
- Insufficient-evidence questions must be plausible but not answerable from the supplied evidence.
- Citation-graph-context questions must depend on a relationship shown in CITATION CONTEXTS.
- Do not include answers or source IDs in the question.

{material}
"""
    response = state.llm_provider.complete(
        "Build a balanced, frozen academic QA evaluation set.",
        prompt,
        max_tokens=5_000,
        temperature=0.0,
    )
    parsed = _json_value(response)
    if not isinstance(parsed, list):
        raise ValueError("question generator did not return a JSON array")
    questions: list[dict[str, str]] = []
    for index, row in enumerate(parsed, start=1):
        if not isinstance(row, dict):
            continue
        question_type = str(row.get("question_type") or "")
        question = str(row.get("question") or "").strip()
        if question_type in _QUESTION_TYPES and question:
            questions.append(
                {
                    "question_id": f"Q{index:03d}",
                    "question_type": question_type,
                    "question": question,
                }
            )
    counts = Counter(row["question_type"] for row in questions)
    if len(questions) != count or any(counts[key] != value for key, value in requested.items()):
        raise ValueError(
            f"question generator returned an invalid mix: expected {requested}, got {dict(counts)}"
        )
    return questions


def load_questions(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"question_id", "question_type", "question"}
    if not rows or not required <= set(rows[0]):
        raise ValueError(f"questions CSV must contain {sorted(required)}")
    if any(row["question_type"] not in _QUESTION_TYPES for row in rows):
        raise ValueError("questions CSV contains an unsupported question_type")
    return [
        {key: str(row[key]) for key in ("question_id", "question_type", "question")} for row in rows
    ]


def _evidence_sources(state: AppState, package_id: str | None) -> list[dict[str, Any]]:
    if not package_id:
        return []
    with state.session_factory() as session:
        record = session.get(EvidencePackageRecord, package_id)
        return list(record.sources or []) if record else []


def _raw_document(result: Any) -> tuple[str, list[dict[str, Any]], bool]:
    if isinstance(result.document, dict):
        return str(result.document["answer"]), list(result.document.get("claims", [])), True
    legacy_claims = [
        {
            "claim_id": f"C{index}",
            "text": claim.claim,
            "citations": [
                {"source_id": source_id, "span_ids": [], "support": "indirect"}
                for source_id in claim.source_ids
            ],
        }
        for index, claim in enumerate(result.claims, start=1)
    ]
    return str(result.answer), legacy_claims, False


def _is_refusal(answer: str) -> bool:
    normalized = answer.lower()
    return (
        "insufficient" in normalized
        or "cannot answer" in normalized
        or "can't answer" in normalized
    )


def _claim_evidence(
    claim: dict[str, Any], evidence_sources: list[dict[str, Any]]
) -> tuple[list[dict[str, str]], bool, bool]:
    by_source = {str(source.get("source_id")): source for source in evidence_sources}
    cited: list[dict[str, str]] = []
    citations = list(claim.get("citations", []))
    valid = bool(citations)
    for citation in citations:
        source_id = str(citation.get("source_id") or "")
        source = by_source.get(source_id)
        spans = {str(span.get("span_id")): span for span in (source or {}).get("spans", [])}
        if source is None:
            valid = False
        for span_id in citation.get("span_ids", []):
            span = spans.get(str(span_id))
            if span is None:
                valid = False
                continue
            cited.append(
                {
                    "source_id": source_id,
                    "span_id": str(span_id),
                    "text": str(span.get("text") or ""),
                }
            )
    return cited, valid, bool(cited)


def _judge(
    state: HasLlmProvider,
    *,
    question: str,
    answer: str,
    claims: list[dict[str, Any]],
    evidence_sources: list[dict[str, Any]],
) -> dict[str, Any]:
    evidence = [
        {
            "source_id": source.get("source_id"),
            "title": source.get("title"),
            "spans": [
                {"span_id": span.get("span_id"), "text": span.get("text")}
                for span in source.get("spans", [])
            ],
        }
        for source in evidence_sources
    ]
    payload = {
        "question": question,
        "answer": answer,
        "claims": claims,
        "evidence": evidence,
    }
    response_shape = {
        "claims": [
            {
                "claim_id": "C1",
                "label": ("supported|partially_or_indirectly_supported|unsupported|contradicted"),
                "evidence_span_ids": ["S1-C1"],
                "reason": "short reason",
            }
        ],
        "refusal_label": (
            "correctly_refused_because_evidence_was_insufficient|incorrect_refusal|not_applicable"
        ),
    }
    prompt = (
        "Judge the answer using only the supplied evidence. You are blinded to how the "
        "answer was produced. Return only JSON with this shape:\n"
        f"{json.dumps(response_shape)}\n"
        "Label every supplied claim exactly once. A refusal is correct only if the "
        "evidence cannot answer the question.\n\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )
    for attempt in range(2):
        response = state.llm_provider.complete(
            "Audit claim-level grounding without using outside knowledge.",
            prompt
            if attempt == 0
            else prompt + "\nYour previous response was invalid. Return the exact JSON shape only.",
            max_tokens=2_500,
            temperature=0.0,
        )
        try:
            parsed = _json_value(response)
            if not isinstance(parsed, dict) or not isinstance(parsed.get("claims"), list):
                raise ValueError("invalid judgment object")
            expected_ids = {str(claim.get("claim_id")) for claim in claims}
            returned_ids = {str(row.get("claim_id")) for row in parsed["claims"]}
            labels = {str(row.get("label")) for row in parsed["claims"]}
            if expected_ids != returned_ids or not labels <= _LABELS:
                raise ValueError("judgment claims or labels do not match")
            return parsed
        except (json.JSONDecodeError, ValueError, TypeError):
            if attempt == 1:
                raise RuntimeError("LLM judge returned invalid JSON twice") from None
    raise AssertionError("unreachable")


def _condition_claims(
    answer: str, document_claims: list[dict[str, Any]], *, verification_enabled: bool
) -> list[dict[str, Any]]:
    if verification_enabled and _is_refusal(answer):
        return []
    return document_claims


def _run_synthesis_fidelity_with_state(
    state: AppState,
    output_dir: Path,
    *,
    questions_path: Path | None = None,
    question_count: int = 40,
    k: int = 10,
    seed: int = 42,
) -> list[Path]:
    settings = state.settings
    if questions_path is not None:
        status(f"[synthesis] Loading questions from {questions_path}")
        questions = load_questions(questions_path)
    else:
        status(
            f"[synthesis] Generating {question_count:,} questions with "
            f"{_configured_model(settings)}"
        )
        questions = generate_questions(state, count=question_count, seed=seed)
        status(f"[synthesis] Generated {len(questions):,} questions")
    question_rows = [{**row, "seed": seed} for row in questions]
    answer_rows: list[dict[str, object]] = []
    claim_rows: list[dict[str, object]] = []

    safe_settings = {
        key: value
        for key, value in settings.model_dump(mode="json").items()
        if not any(
            secret in key.lower() for secret in ("key", "token", "password", "secret", "url")
        )
    }
    configuration = {
        "settings": safe_settings,
        "k": k,
        "seed": seed,
        "question_count": len(questions),
        "text_mode": str(RetrievalMode.ablation_no_graph),
        "graph_mode": str(RetrievalMode.hybrid),
        "generator_provider": settings.llm_provider,
        "generator_model": _configured_model(settings),
        "judge_provider": settings.llm_provider,
        "judge_model": _configured_model(settings),
        "reviewer_type": "automated_llm_judge",
        "llm_response_cache": str(getattr(state.llm_provider, "path", "")),
        "verification_off_definition": (
            "same generated output before support scoring and verification-triggered refusal"
        ),
    }
    configuration_hash = config_hash(configuration)
    progress = ProgressLogger("[synthesis conditions]", len(questions) * 4, "conditions")
    completed_conditions = 0

    for question_position, question_row in enumerate(questions, start=1):
        question_id = question_row["question_id"]
        question = question_row["question"]
        for graph_enabled, mode in (
            (False, RetrievalMode.ablation_no_graph),
            (True, RetrievalMode.hybrid),
        ):
            channel = "graph" if graph_enabled else "text"
            status(
                f"[synthesis question {question_position}/{len(questions)}] "
                f"{question_id} | retrieving {channel} evidence"
            )
            items, report = state.retriever.retrieve_with_diagnostics(
                question, mode=mode, top_k=k, max_hops=2
            )
            status(
                f"[synthesis question {question_position}/{len(questions)}] "
                f"{question_id} | generating {channel} answer from {len(items)} results"
            )
            result = state.synthesizer.synthesize(question, items, "research_answer")
            raw_answer, document_claims, generation_schema_valid = _raw_document(result)
            evidence_sources = _evidence_sources(state, result.evidence_package_id)

            for verification_enabled in (False, True):
                answer = result.answer if verification_enabled else raw_answer
                claims = _condition_claims(
                    answer, document_claims, verification_enabled=verification_enabled
                )
                condition = (
                    f"{'graph' if graph_enabled else 'text'}_"
                    f"{'verified' if verification_enabled else 'unverified'}"
                )
                status(
                    f"[synthesis question {question_position}/{len(questions)}] "
                    f"{question_id} | judging {condition} ({len(claims)} claims)"
                )
                judgment = _judge(
                    state,
                    question=question,
                    answer=answer,
                    claims=claims,
                    evidence_sources=evidence_sources,
                )
                judged_by_id = {str(row["claim_id"]): row for row in judgment.get("claims", [])}
                citation_valid_flags: list[bool] = []
                citation_complete_flags: list[bool] = []
                labels: list[str] = []
                for claim in claims:
                    claim_id = str(claim.get("claim_id"))
                    evidence, citation_valid, citation_complete = _claim_evidence(
                        claim, evidence_sources
                    )
                    judged = judged_by_id[claim_id]
                    label = str(judged["label"])
                    labels.append(label)
                    citation_valid_flags.append(citation_valid)
                    citation_complete_flags.append(citation_complete)
                    claim_rows.append(
                        {
                            "question_id": question_id,
                            "condition": condition,
                            "graph_enabled": graph_enabled,
                            "verification_enabled": verification_enabled,
                            "claim_id": claim_id,
                            "claim": claim.get("text", ""),
                            "reviewer_label": label,
                            "reviewer_reason": judged.get("reason", ""),
                            "cited_source_ids": json.dumps(
                                [
                                    citation.get("source_id")
                                    for citation in claim.get("citations", [])
                                ]
                            ),
                            "cited_evidence_spans": json.dumps(evidence, ensure_ascii=False),
                            "reviewer_evidence_span_ids": json.dumps(
                                judged.get("evidence_span_ids", [])
                            ),
                            "citation_valid": citation_valid,
                            "citation_complete": citation_complete,
                            "configuration_hash": configuration_hash,
                            "seed": seed,
                        }
                    )
                refusal_label = str(judgment.get("refusal_label") or "not_applicable")
                fully_grounded = (
                    refusal_label == _REFUSAL
                    if not claims
                    else all(label == "supported" for label in labels) and all(citation_valid_flags)
                )
                answer_rows.append(
                    {
                        "question_id": question_id,
                        "question_type": question_row["question_type"],
                        "question": question,
                        "condition": condition,
                        "graph_enabled": graph_enabled,
                        "verification_enabled": verification_enabled,
                        "answer": answer,
                        "refused": _is_refusal(answer),
                        "refusal_label": refusal_label,
                        "claims": len(claims),
                        "generation_schema_valid": generation_schema_valid,
                        "reviewer_type": "automated_llm_judge",
                        "unsupported_claim_rate": (
                            sum(label in {"unsupported", "contradicted"} for label in labels)
                            / len(labels)
                            if labels
                            else 0.0
                        ),
                        "citation_validity": (
                            sum(citation_valid_flags) / len(citation_valid_flags)
                            if citation_valid_flags
                            else 0.0
                        ),
                        "citation_completeness": (
                            sum(citation_complete_flags) / len(citation_complete_flags)
                            if citation_complete_flags
                            else 0.0
                        ),
                        "claim_support_precision": (
                            sum(label == "supported" for label in labels) / len(labels)
                            if labels
                            else 0.0
                        ),
                        "fully_grounded": fully_grounded,
                        "retrieved_paper_ids": json.dumps(
                            list(dict.fromkeys(item.paper_id for item in items))
                        ),
                        "evidence_package_id": result.evidence_package_id or "",
                        "semantic_candidates": report.candidate_counts.get("semantic", 0),
                        "bm25_candidates": report.candidate_counts.get("sparse", 0),
                        "graph_candidates": report.candidate_counts.get("graph", 0),
                        "configuration_hash": configuration_hash,
                        "seed": seed,
                    }
                )
                completed_conditions += 1
                progress.update(
                    completed_conditions,
                    detail=f"question={question_id} condition={condition}",
                    force=True,
                )

    status("[synthesis statistics] Summarizing condition-level fidelity metrics")
    summary_rows = summarize(answer_rows)
    questions_file = output_dir / "synthesis_questions.csv"
    answers_file = output_dir / "synthesis_answers.csv"
    claims_file = output_dir / "synthesis_claims.csv"
    summary_file = output_dir / "synthesis_summary.csv"
    config_file = output_dir / "synthesis_configuration.csv"
    _write_csv(
        questions_file,
        question_rows,
        ["question_id", "question_type", "question", "seed"],
    )
    _write_csv(answers_file, answer_rows, list(answer_rows[0]))
    claim_fields = [
        "question_id",
        "condition",
        "graph_enabled",
        "verification_enabled",
        "claim_id",
        "claim",
        "reviewer_label",
        "reviewer_reason",
        "cited_source_ids",
        "cited_evidence_spans",
        "reviewer_evidence_span_ids",
        "citation_valid",
        "citation_complete",
        "configuration_hash",
        "seed",
    ]
    _write_csv(claims_file, claim_rows, claim_fields)
    _write_csv(summary_file, summary_rows, list(summary_rows[0]))
    _write_csv(
        config_file,
        [{"key": key, "value": json.dumps(value)} for key, value in configuration.items()],
        ["key", "value"],
    )
    paths = [questions_file, answers_file, claims_file, summary_file, config_file]
    status(
        f"[synthesis complete] Wrote {len(answer_rows):,} answers and "
        f"{len(claim_rows):,} judged claims to {output_dir}"
    )
    return paths


def run_synthesis_fidelity(
    output_dir: Path,
    *,
    questions_path: Path | None = None,
    question_count: int = 40,
    k: int = 10,
    seed: int = 42,
    llm_cache_path: Path | None = None,
    llm_provider: str = "pi",
    pi_model: str = _DEFAULT_PI_MODEL,
    pi_thinking_level: str = _DEFAULT_PI_THINKING_LEVEL,
) -> list[Path]:
    settings = get_settings().model_copy(update={"llm_provider": llm_provider})
    provider: PiRpcCompletionProvider | None = None
    if normalize_provider_name(settings.llm_provider) == "pi":
        settings = settings.model_copy(
            update={
                "pi_model": pi_model,
                "pi_thinking_level": pi_thinking_level,
            }
        )
        cache_path = llm_cache_path or (output_dir / "synthesis_llm_cache.json")
        status(
            f"[synthesis] Starting persistent Pi RPC | provider={settings.pi_provider} "
            f"model={settings.pi_model} thinking={settings.pi_thinking_level}"
        )
        status(f"[synthesis] LLM response cache: {cache_path}")
        provider = PiRpcCompletionProvider(settings)
        cached_provider = _CachedProvider(
            provider,
            cache_path,
            namespace=(
                f"pi:{settings.pi_provider}:{settings.pi_model}:{settings.pi_thinking_level}"
            ),
        )
        state = AppState(
            settings=settings,
            engine=init_db(settings),
            llm_provider=cached_provider,
        )
    else:
        status(
            f"[synthesis] Using configured LLM provider={settings.llm_provider} "
            f"model={_configured_model(settings)}"
        )
        state = AppState(settings=settings, engine=init_db(settings))
    try:
        return _run_synthesis_fidelity_with_state(
            state,
            output_dir,
            questions_path=questions_path,
            question_count=question_count,
            k=k,
            seed=seed,
        )
    finally:
        if provider is not None:
            provider.close()


def _configured_model(settings: Any) -> str:
    provider = str(settings.llm_provider).replace("-", "_").lower()
    if provider == "anthropic":
        return str(settings.anthropic_model)
    if provider in {"openai", "openai_compatible"}:
        return str(settings.openai_model)
    if provider == "pi":
        return str(settings.pi_model)
    return provider


def summarize(answer_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    expected_conditions = {
        "text_unverified",
        "text_verified",
        "graph_unverified",
        "graph_verified",
    }
    question_ids = {str(row["question_id"]) for row in answer_rows}
    for question_id in question_ids:
        conditions = {
            str(row["condition"]) for row in answer_rows if str(row["question_id"]) == question_id
        }
        if conditions != expected_conditions:
            raise ValueError(f"question {question_id} does not contain all four conditions")
    metrics = (
        "unsupported_claim_rate",
        "citation_validity",
        "citation_completeness",
        "claim_support_precision",
        "fully_grounded",
    )
    rows: list[dict[str, object]] = []
    for condition in sorted({str(row["condition"]) for row in answer_rows}):
        subset = [row for row in answer_rows if row["condition"] == condition]
        insufficient = [row for row in subset if row["question_type"] == "insufficient_evidence"]
        for metric in metrics:
            rows.append(
                {
                    "row_type": "condition_mean",
                    "condition": condition,
                    "metric": metric,
                    "value": fmean(_as_float(row[metric]) for row in subset),
                    "questions": len(subset),
                }
            )
        rows.append(
            {
                "row_type": "condition_mean",
                "condition": condition,
                "metric": "appropriate_refusal_rate",
                "value": (
                    sum(row["refusal_label"] == _REFUSAL for row in insufficient)
                    / len(insufficient)
                    if insufficient
                    else 0.0
                ),
                "questions": len(insufficient),
            }
        )

    for metric in (*metrics, "appropriate_refusal_rate"):
        condition_values = {
            str(row["condition"]): _as_float(row["value"])
            for row in rows
            if row["row_type"] == "condition_mean" and row["metric"] == metric
        }
        graph_difference = fmean(
            condition_values[f"graph_{suffix}"] - condition_values[f"text_{suffix}"]
            for suffix in ("unverified", "verified")
        )
        verification_difference = fmean(
            condition_values[f"{prefix}_verified"] - condition_values[f"{prefix}_unverified"]
            for prefix in ("text", "graph")
        )
        factor_questions = (
            len(
                {
                    str(row["question_id"])
                    for row in answer_rows
                    if row["question_type"] == "insufficient_evidence"
                }
            )
            if metric == "appropriate_refusal_rate"
            else len(question_ids)
        )
        rows.extend(
            [
                {
                    "row_type": "factor_difference",
                    "condition": "graph_minus_text",
                    "metric": metric,
                    "value": graph_difference,
                    "questions": factor_questions,
                },
                {
                    "row_type": "factor_difference",
                    "condition": "verification_minus_no_verification",
                    "metric": metric,
                    "value": verification_difference,
                    "questions": factor_questions,
                },
            ]
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("evals"))
    parser.add_argument("--questions-csv", type=Path, default=None)
    parser.add_argument("--question-count", type=_positive_int, default=40)
    parser.add_argument("--k", type=_positive_int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llm-cache", type=Path, default=None)
    parser.add_argument(
        "--llm-provider",
        default="pi",
        help="Synthesis and judge provider (default: pi).",
    )
    parser.add_argument(
        "--pi-model",
        default=_DEFAULT_PI_MODEL,
        help=f"Pi model (default: {_DEFAULT_PI_MODEL}).",
    )
    parser.add_argument(
        "--pi-thinking-level",
        default=_DEFAULT_PI_THINKING_LEVEL,
        help=f"Pi thinking level (default: {_DEFAULT_PI_THINKING_LEVEL}).",
    )
    args = parser.parse_args()
    for path in run_synthesis_fidelity(
        args.output_dir,
        questions_path=args.questions_csv,
        question_count=args.question_count,
        k=args.k,
        seed=args.seed,
        llm_cache_path=args.llm_cache,
        llm_provider=args.llm_provider,
        pi_model=args.pi_model,
        pi_thinking_level=args.pi_thinking_level,
    ):
        print(path)


if __name__ == "__main__":
    main()
