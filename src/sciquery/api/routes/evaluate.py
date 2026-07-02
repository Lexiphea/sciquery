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
    config_hash,
    evaluate_citation_extraction,
    evaluate_context_relevance,
    evaluate_synthesis,
    run_self_consistency,
    save_run,
)
from sciquery.evaluation.base import EvalResult
from sciquery.evaluation.beir_benchmark import beir_id_mapper
from sciquery.models import CorpusSnapshot, Paper
from sciquery.retrieval.base import RetrievalMode
from sciquery.synthesis.base import SynthesisResult

router = APIRouter(prefix="/evaluate", tags=["evaluation"])
StateDep = Annotated[AppState, Depends(get_state)]


class RetrievalEvalRequest(BaseModel):
    benchmark: str
    dataset_dir: str | None = None
    mode: RetrievalMode = RetrievalMode.hybrid
    k: int = Field(default=10, ge=1, le=100)
    seed: int = 13
    corpus_snapshot_id: str | None = None


class CorpusSnapshotRequest(BaseModel):
    name: str
    paper_ids: list[str] | None = None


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
    if request.corpus_snapshot_id is not None:
        with state.session_factory() as session:
            if session.get(CorpusSnapshot, request.corpus_snapshot_id) is None:
                raise HTTPException(status_code=404, detail="corpus snapshot not found")
    if request.benchmark == "beir":
        if not request.dataset_dir:
            raise HTTPException(status_code=422, detail="dataset_dir is required for BEIR")
        benchmark = BeirBenchmark(
            Path(request.dataset_dir),
            id_mapper=beir_id_mapper(state.session_factory),
            ci_seed=request.seed,
        )
    elif request.benchmark == "citation_pairs":
        with state.session_factory() as session:
            benchmark = CitationPairsBenchmark(session=session, ci_seed=request.seed)
    else:
        raise HTTPException(status_code=422, detail="Unsupported retrieval benchmark")

    result = benchmark.run(state.retriever, mode=request.mode, k=request.k)
    with state.session_factory() as session:
        save_run(
            session,
            result,
            embedding_model=getattr(state.embedder, "model_name", None),
            config_hash=config_hash(
                {
                    "benchmark": request.benchmark,
                    "mode": str(request.mode),
                    "k": request.k,
                    "seed": request.seed,
                }
            ),
            random_seed=request.seed,
            corpus_snapshot_id=request.corpus_snapshot_id,
        )
        session.commit()
    return result


def _snapshot_dict(snapshot: CorpusSnapshot) -> dict[str, Any]:
    return {
        "snapshot_id": snapshot.snapshot_id,
        "name": snapshot.name,
        "member_count": snapshot.member_count,
        "manifest_sha256": snapshot.manifest_sha256,
        "sealed": snapshot.sealed,
        "sealed_at": snapshot.sealed_at.isoformat() if snapshot.sealed_at else None,
        "created_at": snapshot.created_at.isoformat() if snapshot.created_at else None,
    }


@router.post("/corpus-snapshots")
def create_corpus_snapshot(request: CorpusSnapshotRequest, state: StateDep) -> dict[str, Any]:
    with state.session_factory() as session:
        if request.paper_ids is not None:
            member_ids = list(request.paper_ids)
            known_ids = set(
                session.scalars(select(Paper.paper_id).where(Paper.paper_id.in_(member_ids))).all()
            )
            unknown_ids = sorted(set(member_ids) - known_ids)
            if unknown_ids:
                raise HTTPException(
                    status_code=422,
                    detail=f"unknown paper_ids: {', '.join(unknown_ids)}",
                )
        else:
            member_ids = list(
                session.scalars(select(Paper.paper_id).order_by(Paper.paper_id)).all()
            )
        snapshot = CorpusSnapshot(name=request.name)
        snapshot.set_members(member_ids)
        session.add(snapshot)
        session.commit()
        return _snapshot_dict(snapshot)


@router.post("/corpus-snapshots/{snapshot_id}/seal")
def seal_corpus_snapshot(snapshot_id: str, state: StateDep) -> dict[str, Any]:
    with state.session_factory() as session:
        snapshot = session.get(CorpusSnapshot, snapshot_id)
        if snapshot is None:
            raise HTTPException(status_code=404, detail="corpus snapshot not found")
        if snapshot.sealed:
            raise HTTPException(status_code=409, detail="corpus snapshot is already sealed")
        snapshot.seal()
        session.commit()
        return _snapshot_dict(snapshot)


@router.get("/corpus-snapshots")
def list_corpus_snapshots(state: StateDep) -> list[dict[str, Any]]:
    with state.session_factory() as session:
        snapshots = session.scalars(
            select(CorpusSnapshot).order_by(CorpusSnapshot.created_at.desc())
        ).all()
        return [_snapshot_dict(snapshot) for snapshot in snapshots]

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
