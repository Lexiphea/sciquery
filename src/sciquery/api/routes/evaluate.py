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
    evaluate_synthesis,
    save_run,
)
from sciquery.evaluation.base import EvalResult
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


@router.post("/retrieval", response_model=EvalResult)
def evaluate_retrieval(
    request: RetrievalEvalRequest,
    state: StateDep,
) -> EvalResult:
    if request.benchmark == "beir":
        if not request.dataset_dir:
            raise HTTPException(status_code=422, detail="dataset_dir is required for BEIR")
        benchmark = BeirBenchmark(Path(request.dataset_dir), id_mapper=_beir_id_mapper(state))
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


def _beir_id_mapper(state: AppState):
    with state.session_factory() as session:
        rows = session.scalars(select(Paper)).all()
        mapping = {
            paper.paper_id: paper.external_ids.get("beir_id")
            for paper in rows
            if paper.external_ids and paper.external_ids.get("beir_id")
        }
    return mapping.get


@router.post("/citations")
def evaluate_citations(request: CitationEvalRequest) -> dict[str, object]:
    return evaluate_citation_extraction(request.predicted, request.gold)


@router.post("/synthesis")
def evaluate_synthesis_results(request: SynthesisEvalRequest) -> dict[str, object]:
    return evaluate_synthesis(request.results)
