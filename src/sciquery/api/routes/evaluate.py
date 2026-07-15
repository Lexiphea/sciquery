from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select

from sciquery.api.container import AppState
from sciquery.api.routes.deps import get_state
from sciquery.evaluation import (
    BeirBenchmark,
    CitationPairsBenchmark,
    evaluate_citation_extraction,
    evaluate_context_relevance,
    evaluate_synthesis,
    run_self_consistency,
    save_run,
)
from sciquery.evaluation.base import EvalResult
from sciquery.evaluation.beir_benchmark import beir_id_mapper
from sciquery.models import Paper
from sciquery.retrieval.base import RetrievalMode
from sciquery.synthesis.base import SynthesisResult

router = APIRouter(prefix="/evaluate", tags=["evaluation"])
StateDep = Annotated[AppState, Depends(get_state)]


class RetrievalEvalRequest(BaseModel):
    benchmark: str
    dataset_dir: str | None = None
    mode: RetrievalMode = RetrievalMode.hybrid
    k: int = Field(default=10, ge=1, le=100)


class CitationEvalRequest(BaseModel):
    predicted: list[dict[str, Any]]
    gold: list[dict[str, Any]]


class SynthesisEvalRequest(BaseModel):
    results: list[SynthesisResult]


class ContextRelevanceRequest(BaseModel):
    records: list[dict[str, Any]]


class SelfConsistencyRequest(BaseModel):
    sample_size: int = Field(default=50, ge=1, le=500)
    mode: RetrievalMode = RetrievalMode.hybrid
    k: int = Field(default=10, ge=1, le=100)
    seed: int = 13
    use_llm: bool = False


@router.post("/retrieval", response_model=EvalResult)
def evaluate_retrieval(
    request: RetrievalEvalRequest,
    state: StateDep,
) -> EvalResult:
    if request.benchmark == "beir":
        if not request.dataset_dir:
            raise HTTPException(status_code=422, detail="dataset_dir is required for BEIR")
        benchmark = BeirBenchmark(
            Path(request.dataset_dir), id_mapper=beir_id_mapper(state.session_factory)
        )
    elif request.benchmark == "citation_pairs":
        with state.session_factory() as session:
            benchmark = CitationPairsBenchmark(session=session)
    else:
        raise HTTPException(status_code=422, detail="Unsupported retrieval benchmark")

    result = benchmark.run(state.retriever, mode=request.mode, k=request.k)
    with state.session_factory() as session:
        save_run(
            session,
            result,
            embedding_model=getattr(state.embedder, "model_name", None),
        )
        session.commit()
    return result

@router.post("/citations")
def evaluate_citations(request: CitationEvalRequest) -> dict[str, object]:
    if not request.gold:
        raise HTTPException(status_code=422, detail="gold citations must not be empty")
    return evaluate_citation_extraction(request.predicted, request.gold)


@router.post("/synthesis")
def evaluate_synthesis_results(request: SynthesisEvalRequest) -> dict[str, object]:
    return evaluate_synthesis(request.results)


@router.post("/context-relevance")
def evaluate_context_relevance_results(
    request: ContextRelevanceRequest,
    state: StateDep,
) -> dict[str, object]:
    if not any(_has_context_relevance_pair(record) for record in request.records):
        raise HTTPException(
            status_code=422,
            detail="records must include at least one context_sentence and cited_abstract pair",
        )
    return evaluate_context_relevance(request.records, state.embedder)


@router.post("/self-consistency")
def evaluate_self_consistency(
    request: SelfConsistencyRequest,
    state: StateDep,
) -> dict[str, object]:
    with state.session_factory() as session:
        papers = [
            {
                "paper_id": paper.paper_id,
                "title": paper.title,
                "abstract": paper.abstract,
            }
            for paper in session.scalars(select(Paper).order_by(Paper.paper_id)).all()
        ]
    if not any(paper.get("abstract") for paper in papers):
        raise HTTPException(
            status_code=422,
            detail="self-consistency requires at least one paper with an abstract",
        )
    return run_self_consistency(
        papers,
        state.retriever,
        llm_provider=state.llm_provider if request.use_llm else None,
        sample_size=request.sample_size,
        mode=request.mode,
        k=request.k,
        seed=request.seed,
    )


def _has_context_relevance_pair(record: dict[str, Any]) -> bool:
    return bool(
        record.get("context_sentence")
        and (record.get("cited_abstract") or record.get("abstract"))
    )
