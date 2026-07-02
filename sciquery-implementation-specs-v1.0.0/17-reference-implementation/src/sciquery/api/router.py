from __future__ import annotations

import hashlib
import time
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4, uuid5

from fastapi import APIRouter, Header, HTTPException, Response, status

from sciquery.api.dependencies import AuthDep, ServicesDep
from sciquery.api.schemas import (
    ArxivIngestionRequest,
    JobResponse,
    PaperSummary,
    PassageResponse,
    SearchDiagnostics,
    SearchRequest,
    SearchResponse,
    SearchResultResponse,
    SynthesisCreateRequest,
    SynthesisResponse,
)
from sciquery.domain.models import DEMO_NAMESPACE, Paper, SearchHit

router = APIRouter()
DEMO_SNAPSHOT_ID = uuid5(DEMO_NAMESPACE, "snapshot:demo")


def paper_to_summary(paper: Paper) -> PaperSummary:
    return PaperSummary(
        paper_id=paper.paper_id,
        paper_version_id=paper.paper_version_id,
        arxiv_id=paper.arxiv_id,
        title=paper.title,
        authors=list(paper.authors),
        abstract=paper.abstract,
        submitted_at=paper.submitted_at,
        updated_at=None,
        categories=list(paper.categories),
        links={"abstract": paper.abstract_url, "pdf": paper.pdf_url},
    )


def hit_to_response(rank: int, hit: SearchHit, include_passages: bool = True) -> SearchResultResponse:
    return SearchResultResponse(
        rank=rank,
        paper=paper_to_summary(hit.paper),
        final_score=hit.final_score,
        score_components=dict(hit.score_components),
        matched_passages=(
            [
                PassageResponse(
                    chunk_id=p.chunk_id,
                    section=p.section,
                    page_start=p.page_start,
                    page_end=p.page_end,
                    text=p.text,
                    score=p.score,
                )
                for p in hit.passages
            ]
            if include_passages
            else []
        ),
        graph_paths=[dict(path) for path in hit.graph_paths],
        explanation=hit.explanation,
    )


@router.get("/v1/system/capabilities")
async def capabilities(_: AuthDep) -> dict[str, Any]:
    return {
        "profiles": ["reference-in-memory"],
        "search_modes": ["fast", "balanced", "deep"],
        "limits": {"search_results": 50, "graph_depth": 2, "synthesis_sources": 20},
        "synthesis": {"enabled": True, "provider": "fake", "healthy": True},
    }


@router.post("/v1/search", response_model=SearchResponse)
async def search(request: SearchRequest, response: Response, services: ServicesDep, _: AuthDep) -> SearchResponse:
    started = time.perf_counter()
    hits = list(await services.search_engine.search(request.query, mode=request.mode, limit=request.limit))
    search_run_id = uuid4()
    body = SearchResponse(
        search_run_id=search_run_id,
        query=request.query,
        mode=request.mode,
        snapshot_id=request.snapshot_id or DEMO_SNAPSHOT_ID,
        results=[hit_to_response(i, hit, request.include_passages) for i, hit in enumerate(hits, start=1)],
        timing_ms={"total": (time.perf_counter() - started) * 1000, "demo_search": 0.0},
        diagnostics=SearchDiagnostics(
            degraded_components=["dense", "sparse_bm25", "reranker", "graph"],
            index_builds={"demo": "in-memory-token-overlap"},
            projection_watermarks={},
            warnings=["Reference scaffold; replace deterministic ranking with specified pipeline."],
        ),
    )
    services.search_runs[search_run_id] = {"request": request, "hits": hits, "response": body}
    correlation_id = response.headers.get("X-Correlation-ID") or str(uuid4())
    response.headers["X-Correlation-ID"] = correlation_id
    return body


@router.get("/v1/search-runs/{search_run_id}", response_model=SearchResponse)
async def get_search_run(search_run_id: UUID, services: ServicesDep, _: AuthDep) -> SearchResponse:
    record = services.search_runs.get(search_run_id)
    if not record:
        raise HTTPException(status_code=404, detail="NOT_FOUND")
    return record["response"]  # type: ignore[return-value]


@router.get("/v1/papers/{paper_id}", response_model=PaperSummary)
async def get_paper(paper_id: UUID, services: ServicesDep, _: AuthDep) -> PaperSummary:
    paper = await services.papers.get(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="NOT_FOUND")
    return paper_to_summary(paper)


@router.get("/v1/papers/{paper_id}/graph")
async def get_paper_graph(
    paper_id: UUID,
    services: ServicesDep,
    _: AuthDep,
    depth: int = 1,
    direction: str = "both",
    limit: int = 100,
) -> dict[str, Any]:
    if depth not in {1, 2} or direction not in {"in", "out", "both"} or not 1 <= limit <= 500:
        raise HTTPException(status_code=400, detail="VALIDATION_ERROR")
    paper = await services.papers.get(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="NOT_FOUND")
    return {
        "root_paper_id": paper_id,
        "nodes": [paper_to_summary(paper).model_dump(mode="json")],
        "edges": [],
        "diagnostics": {"reference_skeleton": True, "depth": depth, "direction": direction},
    }


@router.post("/v1/syntheses", status_code=status.HTTP_202_ACCEPTED, response_model=SynthesisResponse)
async def create_synthesis(
    request: SynthesisCreateRequest,
    services: ServicesDep,
    _: AuthDep,
    idempotency_key: str = Header(alias="Idempotency-Key", min_length=16, max_length=200),
) -> SynthesisResponse:
    del idempotency_key  # persistent deduplication is a production backlog item
    hits: list[SearchHit] = []
    question = request.query or "Synthesize the selected search results."
    if request.search_run_id:
        run = services.search_runs.get(request.search_run_id)
        if not run:
            raise HTTPException(status_code=404, detail="NOT_FOUND")
        hits = list(run["hits"])  # type: ignore[arg-type]
        req = run["request"]
        question = req.query  # type: ignore[union-attr]
    elif request.query:
        hits = list(await services.search_engine.search(request.query, mode="balanced", limit=request.max_sources))
    if request.selected_paper_ids:
        allowed = set(request.selected_paper_ids)
        hits = [hit for hit in hits if hit.paper.paper_id in allowed]
    record = await services.create_synthesis(question, hits[: request.max_sources])
    return SynthesisResponse(
        synthesis_id=record.synthesis_id,
        status=record.status,
        answer=record.answer,
        claims=record.claims or [],
        limitations=record.limitations or [],
        verification=record.verification or {},
        error=record.error,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


@router.get("/v1/syntheses/{synthesis_id}", response_model=SynthesisResponse)
async def get_synthesis(synthesis_id: UUID, services: ServicesDep, _: AuthDep) -> SynthesisResponse:
    record = services.syntheses.get(synthesis_id)
    if not record:
        raise HTTPException(status_code=404, detail="NOT_FOUND")
    return SynthesisResponse(
        synthesis_id=record.synthesis_id,
        status=record.status,
        answer=record.answer,
        claims=record.claims or [],
        limitations=record.limitations or [],
        verification=record.verification or {},
        error=record.error,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


@router.post("/v1/syntheses/{synthesis_id}/cancel", status_code=202, response_model=SynthesisResponse)
async def cancel_synthesis(synthesis_id: UUID, services: ServicesDep, _: AuthDep) -> SynthesisResponse:
    record = services.syntheses.get(synthesis_id)
    if not record:
        raise HTTPException(status_code=404, detail="NOT_FOUND")
    if record.status in {"VERIFIED", "PARTIAL", "FAILED", "CANCELLED"}:
        raise HTTPException(status_code=409, detail="CONFLICT")
    record.status = "CANCELLED"
    record.updated_at = datetime.now(UTC)
    return await get_synthesis(synthesis_id, services, None)


@router.post("/v1/ingestions/arxiv", status_code=202, response_model=JobResponse)
async def create_arxiv_ingestion(
    request: ArxivIngestionRequest,
    services: ServicesDep,
    _: AuthDep,
    idempotency_key: str = Header(alias="Idempotency-Key", min_length=16, max_length=200),
) -> JobResponse:
    fingerprint = hashlib.sha256((idempotency_key + request.model_dump_json()).encode()).hexdigest()
    job = services.create_demo_job("ARXIV_INGESTION")
    job.progress = {
        "completed": 0,
        "total": request.max_records,
        "dry_run": request.dry_run,
        "request_fingerprint": fingerprint,
        "message": "Reference skeleton does not call arXiv.",
    }
    return JobResponse(
        job_id=job.job_id,
        job_type=job.job_type,
        status=job.status,
        progress=job.progress,
        stage=job.stage,
        created_at=job.created_at,
    )


@router.get("/v1/jobs/{job_id}", response_model=JobResponse)
async def get_job(job_id: UUID, services: ServicesDep, _: AuthDep) -> JobResponse:
    job = services.jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="NOT_FOUND")
    return JobResponse(
        job_id=job.job_id,
        job_type=job.job_type,
        status=job.status,
        progress=job.progress,
        stage=job.stage,
        error_code=job.error_code,
        created_at=job.created_at,
    )


@router.post("/v1/evaluations", status_code=202)
async def create_evaluation(
    services: ServicesDep,
    _: AuthDep,
    payload: dict[str, Any],
    idempotency_key: str = Header(alias="Idempotency-Key", min_length=16, max_length=200),
) -> dict[str, Any]:
    del payload, idempotency_key
    job = services.create_demo_job("EVALUATION")
    return {
        "evaluation_id": job.job_id,
        "status": job.status,
        "dataset": "reference",
        "variants": ["deterministic-demo"],
        "summary": {},
        "report_links": {},
    }


@router.get("/v1/evaluations/{evaluation_id}")
async def get_evaluation(evaluation_id: UUID, services: ServicesDep, _: AuthDep) -> dict[str, Any]:
    job = services.jobs.get(evaluation_id)
    if not job:
        raise HTTPException(status_code=404, detail="NOT_FOUND")
    return {
        "evaluation_id": job.job_id,
        "status": job.status,
        "dataset": "reference",
        "variants": ["deterministic-demo"],
        "summary": job.progress,
        "report_links": {},
    }
