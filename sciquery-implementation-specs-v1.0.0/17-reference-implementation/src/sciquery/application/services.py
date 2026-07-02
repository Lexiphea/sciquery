from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Sequence
from uuid import UUID, uuid4, uuid5

from sciquery.application.ports import PaperRepository, SearchEngine, SynthesisProvider
from sciquery.domain.models import DEMO_NAMESPACE, Paper, Passage, SearchHit

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in _TOKEN_RE.findall(text)}


class InMemoryCatalog(PaperRepository):
    def __init__(self, papers: Sequence[Paper]) -> None:
        self._papers = {paper.paper_id: paper for paper in papers}

    @property
    def papers(self) -> tuple[Paper, ...]:
        return tuple(self._papers.values())

    async def get(self, paper_id: UUID) -> Paper | None:
        return self._papers.get(paper_id)


class DeterministicSearchEngine(SearchEngine):
    """Transparent token-overlap search used only by the runnable scaffold."""

    def __init__(self, catalog: InMemoryCatalog) -> None:
        self._catalog = catalog

    async def search(self, query: str, *, mode: str, limit: int) -> Sequence[SearchHit]:
        query_tokens = _tokens(query)
        hits: list[SearchHit] = []
        for paper in self._catalog.papers:
            title_tokens = _tokens(paper.title)
            abstract_tokens = _tokens(paper.abstract)
            title_overlap = len(query_tokens & title_tokens) / max(1, len(query_tokens))
            abstract_overlap = len(query_tokens & abstract_tokens) / max(1, len(query_tokens))
            score = 0.7 * title_overlap + 0.3 * abstract_overlap
            if score <= 0:
                continue
            passage = Passage(
                chunk_id=uuid5(DEMO_NAMESPACE, f"chunk:{paper.arxiv_id}"),
                text=paper.abstract[:600],
                section="Abstract",
                score=abstract_overlap,
            )
            hits.append(
                SearchHit(
                    paper=paper,
                    final_score=score,
                    score_components={
                        "demo_title_overlap": title_overlap,
                        "demo_abstract_overlap": abstract_overlap,
                        "dense": None,
                        "sparse": None,
                        "reranker": None,
                        "graph": None,
                    },
                    passages=(passage,),
                    explanation=(
                        "Reference scaffold ranking: deterministic title and abstract token overlap. "
                        "Replace with the specified dense/sparse/RRF/reranker pipeline."
                    ),
                )
            )
        hits.sort(key=lambda hit: (-hit.final_score, str(hit.paper.paper_id)))
        return hits[:limit]


class FakeSynthesisProvider(SynthesisProvider):
    async def generate(self, *, question: str, hits: Sequence[SearchHit]) -> dict[str, object]:
        if not hits:
            return {
                "answer": "The current evidence package contains no matching papers.",
                "claims": [],
                "limitations": ["No source evidence was available."],
                "verification": {"unsupported_claim_rate": 0.0, "provider": "fake"},
            }
        claims = []
        sentences = []
        for index, hit in enumerate(hits[:3], start=1):
            source_id = f"S{index}"
            span_id = f"{source_id}-C1"
            sentence = f"{hit.paper.title} is relevant to the submitted question"
            sentences.append(f"{sentence} [{source_id}].")
            claims.append(
                {
                    "claim_id": f"C{index}",
                    "text": sentence,
                    "support_status": "DIRECT",
                    "citations": [{"source_id": source_id, "span_ids": [span_id]}],
                }
            )
        return {
            "answer": " ".join(sentences),
            "claims": claims,
            "limitations": [
                "This is the deterministic scaffold provider, not an LLM-generated scholarly synthesis."
            ],
            "verification": {"unsupported_claim_rate": 0.0, "provider": "fake"},
        }


@dataclass(slots=True)
class SynthesisRecord:
    synthesis_id: UUID
    status: str
    created_at: datetime
    updated_at: datetime
    answer: str | None = None
    claims: list[dict[str, object]] | None = None
    limitations: list[str] | None = None
    verification: dict[str, object] | None = None
    error: dict[str, object] | None = None


@dataclass(slots=True)
class JobRecord:
    job_id: UUID
    job_type: str
    status: str
    created_at: datetime
    progress: dict[str, object]
    stage: str | None = None
    error_code: str | None = None


class SciQueryServices:
    def __init__(
        self,
        *,
        search_engine: SearchEngine,
        papers: PaperRepository,
        synthesis_provider: SynthesisProvider,
    ) -> None:
        self.search_engine = search_engine
        self.papers = papers
        self.synthesis_provider = synthesis_provider
        self.syntheses: dict[UUID, SynthesisRecord] = {}
        self.jobs: dict[UUID, JobRecord] = {}
        self.search_runs: dict[UUID, dict[str, object]] = {}

    async def create_synthesis(self, question: str, hits: Sequence[SearchHit]) -> SynthesisRecord:
        now = datetime.now(UTC)
        record = SynthesisRecord(synthesis_id=uuid4(), status="PROVIDER_RUNNING", created_at=now, updated_at=now)
        self.syntheses[record.synthesis_id] = record
        try:
            result = await self.synthesis_provider.generate(question=question, hits=hits)
            record.answer = str(result["answer"])
            record.claims = list(result.get("claims", []))
            record.limitations = list(result.get("limitations", []))
            record.verification = dict(result.get("verification", {}))
            record.status = "VERIFIED"
        except Exception as exc:  # reference boundary; production maps typed failures
            record.status = "FAILED"
            record.error = {"code": "PROVIDER_UNAVAILABLE", "detail": type(exc).__name__}
        record.updated_at = datetime.now(UTC)
        return record

    def create_demo_job(self, job_type: str) -> JobRecord:
        now = datetime.now(UTC)
        job = JobRecord(
            job_id=uuid4(),
            job_type=job_type,
            status="QUEUED",
            created_at=now,
            progress={"completed": 0, "total": 0, "message": "Reference skeleton only"},
        )
        self.jobs[job.job_id] = job
        return job


def build_demo_services() -> SciQueryServices:
    papers = [
        Paper.demo(
            "1706.03762v7",
            "Attention Is All You Need",
            ("Ashish Vaswani", "Noam Shazeer", "Niki Parmar"),
            "The Transformer is a network architecture based solely on attention mechanisms, dispensing with recurrence and convolutions.",
            ("cs.CL", "cs.LG"),
        ),
        Paper.demo(
            "2005.11401v4",
            "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
            ("Patrick Lewis", "Ethan Perez", "Aleksandra Piktus"),
            "Retrieval-augmented generation combines parametric and non-parametric memory for knowledge-intensive language tasks.",
            ("cs.CL", "cs.LG"),
        ),
        Paper.demo(
            "2312.10997v5",
            "Retrieval-Augmented Generation for Large Language Models: A Survey",
            ("Yunfan Gao", "Yun Xiong", "Xinyu Gao"),
            "A survey of retrieval-augmented generation paradigms, retrieval enhancement, generation, and evaluation.",
            ("cs.CL", "cs.AI"),
        ),
    ]
    catalog = InMemoryCatalog(papers)
    return SciQueryServices(
        search_engine=DeterministicSearchEngine(catalog),
        papers=catalog,
        synthesis_provider=FakeSynthesisProvider(),
    )
