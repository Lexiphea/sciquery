"""arXiv digest review queue (F15).

Covers the two things that make it a review queue rather than an ingestion
path: a fetch never surfaces what the corpus already has or a reader has already
dismissed, and a paper only lands when someone accepts it.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from sciquery.api.app import create_app
from sciquery.api.container import AppState
from sciquery.api.routes import digest as digest_routes
from sciquery.config import Settings
from sciquery.embedding.base import BaseEmbedder
from sciquery.index import IndexManager
from sciquery.ingestion import ArxivAdapter, IngestionJobRunner
from sciquery.ingestion import digest as digest_module
from sciquery.ingestion.digest import corpus_categories, digest_query, fetch_digest
from sciquery.ingestion.scheduler import IngestionScheduler
from sciquery.models import Base, Chunk, DigestItem, Paper
from sciquery.parsing.base import ParsedPaper, Section
from sciquery.schemas import PaperMetadata

TERMS = ("retrieval", "graph", "citation", "bayesian", "protein", "climate")
TOKEN_RE = re.compile(r"[a-z0-9]+")


class StubEmbedder(BaseEmbedder):
    """Bag-of-terms unit vectors: similarity tracks shared vocabulary."""

    model_name = "stub-digest-embedder"
    target_dim: int | None = None

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.embed_query(text) for text in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        tokens = TOKEN_RE.findall(text.lower())
        vector = np.asarray([tokens.count(term) for term in TERMS], dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            vector[0] = 1.0
            return vector
        return vector / norm


def _entry(arxiv_id: str, title: str, summary: str, categories: tuple[str, ...]) -> str:
    category_tags = "".join(f'<category term="{term}" />' for term in categories)
    return f"""
      <entry>
        <id>http://arxiv.org/abs/{arxiv_id}v1</id>
        <title>{title}</title>
        <summary>{summary}</summary>
        <published>2026-07-20T00:00:00Z</published>
        <updated>2026-07-20T00:00:00Z</updated>
        <author><name>Grace Hopper</name></author>
        {category_tags}
        <link href="http://arxiv.org/pdf/{arxiv_id}v1" title="pdf" type="application/pdf" />
      </entry>
    """


def _feed(*entries: str) -> str:
    return (
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:arxiv="http://arxiv.org/schemas/atom">' + "".join(entries) + "</feed>"
    )


LISTING = _feed(
    _entry("2401.00001", "Already Held Retrieval", "Graph retrieval over citations.", ("cs.IR",)),
    _entry("2401.00002", "Dismissed Protein Work", "Protein folding at scale.", ("q-bio.BM",)),
    _entry(
        "2401.00003",
        "Graph Citation Retrieval",
        "Citation graph retrieval, revisited.",
        ("cs.IR", "cs.CL"),
    ),
    _entry("2401.00004", "Climate Downscaling", "Climate model downscaling.", ("physics.ao-ph",)),
)


class MockArxivAdapter(ArxivAdapter):
    """Real adapter parsing over mocked HTTP; PDFs are out of scope here.

    ``fetch_pdf`` returning None is the metadata-only ingestion path, which keeps
    the accept test about the queue rather than about PDF parsing.
    """

    def __init__(self, feeds: dict[str, str]) -> None:
        self.requests: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            query = request.url.params.get("search_query", "")
            # The listing is one page; a second page is how the adapter learns
            # the feed is exhausted.
            if request.url.params.get("start") not in (None, "0"):
                return httpx.Response(200, text=_feed())
            self.requests.append(query)
            for marker, feed in feeds.items():
                if marker in query:
                    return httpx.Response(200, text=feed)
            return httpx.Response(200, text=feeds.get("*", _feed()))

        super().__init__(client=httpx.Client(transport=httpx.MockTransport(handler)))

    def fetch_pdf(self, meta: object, dest_dir: Path) -> Path | None:
        del meta, dest_dir
        return None


@dataclass
class DigestWorld:
    client: TestClient
    state: AppState
    session_factory: sessionmaker[Session]
    adapter: MockArxivAdapter


@pytest.fixture
def world(tmp_path: Path) -> DigestWorld:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    embedder = StubEmbedder()
    with factory() as session:
        session.add(
            Paper(
                paper_id="p1",
                title="Graph Retrieval",
                abstract="Citation graph retrieval for academic search.",
                authors=["Ada Lovelace"],
                year=2024,
                source="arxiv",
                arxiv_id="2401.00001",
                arxiv_id_key="2401.00001",
                keywords=["cs.IR", "cs.CL", "retrieval-augmented generation"],
                field_of_study="cs.IR",
            )
        )
        session.add(
            Chunk(
                paper_id="p1",
                section_name="Abstract",
                chunk_index=0,
                text="Citation graph retrieval for academic search.",
                token_count=6,
            )
        )
        session.commit()

    manager = IndexManager()
    manager.rebuild(
        "papers",
        ["p1"],
        embedder.embed_texts(["Citation graph retrieval for academic search."]),
    )
    settings = Settings(
        db_url="sqlite:///:memory:",
        data_dir=str(tmp_path),
        index_dir=str(tmp_path / "index"),
        llm_provider="mock",
        enrich_metadata_on_upload=False,
        resolve_references_on_upload=False,
    )
    adapter = MockArxivAdapter({"*": LISTING})
    state = AppState(
        settings=settings,
        session_factory=factory,
        embedder=embedder,
        general_embedder=embedder,
        index_manager=manager,
        bm25=None,
        tfidf=None,
        graph=None,
        reranker=None,
        retriever=None,
        llm_provider=None,
        job_runner=IngestionJobRunner(requests_per_second=0, sleep=lambda _: None),
        source_adapters={"arxiv": adapter},
    )
    return DigestWorld(TestClient(create_app(state)), state, factory, adapter)


def _dismiss(world: DigestWorld, arxiv_id: str) -> None:
    with world.session_factory() as session:
        session.add(DigestItem(arxiv_id=arxiv_id, title="Dismissed earlier", status="dismissed"))
        session.commit()


def _seed_queue(world: DigestWorld) -> None:
    """One fetch, against a corpus holding 00001 and having dismissed 00002."""
    _dismiss(world, "2401.00002")
    world.client.post("/digest/fetch")


def _item_id(world: DigestWorld, arxiv_id: str) -> str:
    with world.session_factory() as session:
        item_id = session.scalar(select(DigestItem.id).where(DigestItem.arxiv_id == arxiv_id))
    assert item_id is not None
    return item_id


# ---------------------------------------------------------------- categories


def test_corpus_categories_derive_from_keywords_most_represented_first(
    world: DigestWorld,
) -> None:
    with world.session_factory() as session:
        # A second cs.IR paper is what makes cs.IR the corpus's most-read
        # category; the free-text author keyword on p1 is not a category at all.
        session.add(Paper(paper_id="p2", title="More Retrieval", keywords=["cs.IR"]))
        session.commit()
        assert corpus_categories(session) == ["cs.IR", "cs.CL"]


def test_configured_categories_replace_the_derived_ones(world: DigestWorld) -> None:
    with world.session_factory() as session:
        assert corpus_categories(session, override=" stat.ML , cs.LG ") == ["stat.ML", "cs.LG"]


def test_digest_query_is_a_category_or_group() -> None:
    assert digest_query(["cs.IR", "cs.CL"]) == "cat:cs.IR OR cat:cs.CL"


# --------------------------------------------------------------------- fetch


def test_fetch_excludes_corpus_papers_and_dismissed_ids(world: DigestWorld) -> None:
    _dismiss(world, "2401.00002")

    response = world.client.post("/digest/fetch")
    assert response.status_code == 200
    body = response.json()
    # Both of p1's categories are read once each, so they tie and order by name.
    # p1 also carries field_of_study="cs.IR", which no adapter writes and the
    # derivation ignores -- counting it would have put cs.IR first.
    assert body["categories"] == ["cs.CL", "cs.IR"]
    assert body["fetched"] == 4
    assert body["added"] == 2
    assert body["skipped_in_corpus"] == 1
    assert body["skipped_seen"] == 1

    with world.session_factory() as session:
        pending = set(
            session.scalars(select(DigestItem.arxiv_id).where(DigestItem.status == "pending"))
        )
    assert pending == {"2401.00003", "2401.00004"}


def test_repeat_fetch_resurfaces_nothing(world: DigestWorld) -> None:
    _dismiss(world, "2401.00002")
    world.client.post("/digest/fetch")
    second = world.client.post("/digest/fetch").json()
    assert second["added"] == 0
    assert second["skipped_seen"] == 3
    assert second["skipped_in_corpus"] == 1


def test_fetch_scores_candidates_against_the_corpus(world: DigestWorld) -> None:
    _seed_queue(world)
    items = world.client.get("/digest").json()["items"]
    scores = {item["arxiv_id"]: item["score"] for item in items}
    assert all(score is not None for score in scores.values())
    # The candidate sharing the corpus's vocabulary must outrank the one that
    # shares none of it, and the list arrives in that order.
    assert scores["2401.00003"] > scores["2401.00004"]
    assert [item["arxiv_id"] for item in items] == ["2401.00003", "2401.00004"]


def test_fetch_without_corpus_categories_makes_no_request(tmp_path: Path) -> None:
    engine = create_engine(
        "sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    adapter = MockArxivAdapter({"*": LISTING})
    state = AppState(
        settings=Settings(
            db_url="sqlite:///:memory:",
            data_dir=str(tmp_path),
            index_dir=str(tmp_path / "index"),
            llm_provider="mock",
        ),
        session_factory=factory,
        embedder=StubEmbedder(),
        index_manager=IndexManager(),
        source_adapters={"arxiv": adapter},
    )
    result = fetch_digest(state)
    assert result.categories == []
    assert result.fetched == 0
    assert adapter.requests == []


def test_fetch_goes_through_the_shared_request_throttle(world: DigestWorld) -> None:
    """The fetch reaches arXiv directly, so it must still spend from the runner's
    process-wide budget rather than opening an unmetered second channel."""
    waits: list[float] = []
    world.state.job_runner.min_request_interval_seconds = 3.0
    world.state.job_runner.sleep = waits.append
    fetch_digest(world.state)
    fetch_digest(world.state)
    assert waits and waits[0] > 0


def test_a_racing_duplicate_costs_one_candidate_not_the_whole_page(
    world: DigestWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rival fetch queues one candidate between this run's snapshot and its writes.

    The unique ``arxiv_id`` index rejects that one row. Without a per-row savepoint
    the failure would roll back the whole batch, so the run that lost one candidate
    would lose the page.
    """
    original = digest_module.score_against_corpus

    def racing_score(state: AppState, candidates: Sequence[PaperMetadata]) -> list[float | None]:
        # Scoring sits between reading the "already seen" set and writing the rows,
        # which is exactly where a concurrent fetch's commit lands.
        scores = original(state, candidates)
        with world.session_factory() as session:
            session.add(DigestItem(arxiv_id="2401.00003", title="Queued by a rival fetch"))
            session.commit()
        return scores

    monkeypatch.setattr(digest_module, "score_against_corpus", racing_score)
    result = fetch_digest(world.state)

    assert result.added == 2
    assert result.skipped_seen == 1
    with world.session_factory() as session:
        assert set(session.scalars(select(DigestItem.arxiv_id))) == {
            "2401.00002",
            "2401.00003",
            "2401.00004",
        }


def test_fetch_caps_items_per_run(world: DigestWorld) -> None:
    """The cap reaches arXiv as ``max_results``, so a run stays one small page."""
    result = fetch_digest(world.state, max_results=2)
    assert result.fetched == 2
    with world.session_factory() as session:
        assert len(session.scalars(select(DigestItem)).all()) == result.added


# ---------------------------------------------------------------------- list


def test_list_filters_by_status(world: DigestWorld) -> None:
    _seed_queue(world)
    world.client.post(f"/digest/{_item_id(world, '2401.00004')}/dismiss")

    pending = world.client.get("/digest?status=pending").json()
    assert [item["arxiv_id"] for item in pending["items"]] == ["2401.00003"]
    assert pending["counts"] == {"pending": 1, "accepted": 0, "dismissed": 2}

    dismissed = world.client.get("/digest?status=dismissed").json()
    assert {item["arxiv_id"] for item in dismissed["items"]} == {"2401.00002", "2401.00004"}


def test_list_is_empty_before_any_fetch(world: DigestWorld) -> None:
    body = world.client.get("/digest").json()
    assert body["items"] == []
    assert body["counts"] == {"pending": 0, "accepted": 0, "dismissed": 0}


# ------------------------------------------------------------------- verdicts


def test_accept_ingests_the_paper_and_flips_status(world: DigestWorld) -> None:
    _seed_queue(world)
    item_id = _item_id(world, "2401.00003")

    response = world.client.post(f"/digest/{item_id}/accept")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "accepted"
    assert body["paper_id"]

    with world.session_factory() as session:
        paper = session.scalar(select(Paper).where(Paper.arxiv_id_key == "2401.00003"))
        assert paper is not None
        assert paper.title == "Graph Citation Retrieval"
        assert paper.paper_id == body["paper_id"]
        assert session.get(DigestItem, item_id).status == "accepted"  # type: ignore[union-attr]

    # The accepted row keeps its link to the ingested paper when re-listed.
    accepted = world.client.get("/digest?status=accepted").json()["items"]
    assert accepted[0]["paper_id"] == body["paper_id"]


def test_accepting_twice_does_not_ingest_twice(world: DigestWorld) -> None:
    _seed_queue(world)
    item_id = _item_id(world, "2401.00003")
    first = world.client.post(f"/digest/{item_id}/accept").json()
    requests_after_first = len(world.adapter.requests)
    second = world.client.post(f"/digest/{item_id}/accept").json()
    assert second["paper_id"] == first["paper_id"]
    assert len(world.adapter.requests) == requests_after_first
    with world.session_factory() as session:
        assert (
            len(session.scalars(select(Paper).where(Paper.arxiv_id_key == "2401.00003")).all()) == 1
        )


def test_two_accepts_racing_on_one_candidate_ingest_once(
    world: DigestWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both readers read the row as pending; only one may reach the ingestion.

    The rival is fired from inside the winner's ingestion, which is the window a
    read-then-write accept leaves open. It must find the row already claimed and
    take the accepted response rather than adding the paper a second time.
    """
    _seed_queue(world)
    item_id = _item_id(world, "2401.00003")
    original = digest_routes.ingest_accepted
    rival: list[object] = []

    def racing_ingest(state: AppState, arxiv_id: str) -> str | None:
        rival.append(digest_routes.accept(item_id, state))
        return original(state, arxiv_id)

    monkeypatch.setattr(digest_routes, "ingest_accepted", racing_ingest)
    winner = world.client.post(f"/digest/{item_id}/accept")

    assert winner.status_code == 200
    assert winner.json()["paper_id"]
    # One ingestion attempt: a second would have re-entered racing_ingest.
    assert len(rival) == 1
    assert rival[0].status == "accepted"  # type: ignore[attr-defined]
    with world.session_factory() as session:
        assert (
            len(session.scalars(select(Paper).where(Paper.arxiv_id_key == "2401.00003")).all()) == 1
        )


def test_dismissing_an_accepted_candidate_is_a_conflict(world: DigestWorld) -> None:
    """The paper is in the library, so "dismissed" would describe a queue the
    corpus no longer matches."""
    _seed_queue(world)
    item_id = _item_id(world, "2401.00003")
    assert world.client.post(f"/digest/{item_id}/accept").status_code == 200

    assert world.client.post(f"/digest/{item_id}/dismiss").status_code == 409
    with world.session_factory() as session:
        assert session.get(DigestItem, item_id).status == "accepted"  # type: ignore[union-attr]


def test_a_failed_accept_leaves_the_candidate_pending(world: DigestWorld) -> None:
    """An accept that ingests nothing is retryable, so the row keeps its place."""
    _seed_queue(world)
    item_id = _item_id(world, "2401.00003")
    # arXiv answers the id-lookup with an empty feed: nothing to ingest.
    world.adapter.requests.clear()
    world.state.source_adapters["arxiv"] = MockArxivAdapter({"*": _feed()})

    response = world.client.post(f"/digest/{item_id}/accept")
    assert response.status_code == 502
    with world.session_factory() as session:
        assert session.get(DigestItem, item_id).status == "pending"  # type: ignore[union-attr]
    assert [item["id"] for item in world.client.get("/digest").json()["items"]] == [
        item_id,
        _item_id(world, "2401.00004"),
    ]


class PdfArxivAdapter(MockArxivAdapter):
    """Same feeds, but the PDF actually arrives, so parsing runs."""

    def fetch_pdf(self, meta: object, dest_dir: Path) -> Path | None:
        del meta
        path = Path(dest_dir) / "candidate.pdf"
        path.write_bytes(b"%PDF-1.4\ncandidate\n%%EOF")
        return path


def test_an_accept_whose_parse_fails_stays_retryable(world: DigestWorld) -> None:
    """The runner stores metadata before it parses, so a thrown parser leaves a
    metadata-only Paper row behind a failed job.

    Reading that row as success would mark the candidate "added to your library"
    with nothing indexed and no way back into the queue. The job's verdict is what
    decides, so the row stays pending -- and accepting again once the parser works
    lands the paper for real.
    """
    _seed_queue(world)
    item_id = _item_id(world, "2401.00003")
    world.state.source_adapters["arxiv"] = PdfArxivAdapter({"*": LISTING})

    def exploding_parser(_pdf_path: Path) -> object:
        raise RuntimeError("pdfminer fell over")

    world.state.parser = exploding_parser

    failed = world.client.post(f"/digest/{item_id}/accept")

    assert failed.status_code == 502
    with world.session_factory() as session:
        assert session.get(DigestItem, item_id).status == "pending"  # type: ignore[union-attr]
    # Still in the pending slice, so the reader can retry it from the queue.
    assert item_id in {item["id"] for item in world.client.get("/digest").json()["items"]}
    assert world.client.get("/digest").json()["counts"]["accepted"] == 0

    # The parser is fixed; the same candidate now accepts.
    world.state.parser = lambda _path: ParsedPaper(
        title="Graph Citation Retrieval",
        sections=[Section(name="Abstract", text="Citation graph retrieval, revisited.")],
    )
    retried = world.client.post(f"/digest/{item_id}/accept")

    assert retried.status_code == 200
    assert retried.json()["status"] == "accepted"
    assert retried.json()["paper_id"]
    with world.session_factory() as session:
        assert session.get(DigestItem, item_id).status == "accepted"  # type: ignore[union-attr]


def test_dismissal_is_permanent(world: DigestWorld) -> None:
    _seed_queue(world)
    item_id = _item_id(world, "2401.00003")
    assert world.client.post(f"/digest/{item_id}/dismiss").json()["status"] == "dismissed"

    world.client.post("/digest/fetch")
    pending = world.client.get("/digest").json()["items"]
    assert "2401.00003" not in {item["arxiv_id"] for item in pending}
    with world.session_factory() as session:
        assert session.get(DigestItem, item_id).status == "dismissed"  # type: ignore[union-attr]


def test_verdicts_on_unknown_items_are_404(world: DigestWorld) -> None:
    assert world.client.post("/digest/nope/accept").status_code == 404
    assert world.client.post("/digest/nope/dismiss").status_code == 404


# ------------------------------------------------------------------ scheduler


def _empty_session_factory() -> sessionmaker[Session]:
    engine = create_engine(
        "sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


def _scheduler(sleep, **kwargs) -> IngestionScheduler:  # type: ignore[no-untyped-def]
    return IngestionScheduler(
        session_factory=_empty_session_factory(),
        job_runner=IngestionJobRunner(requests_per_second=0, sleep=lambda _: None),
        adapter_resolver=lambda _source: pytest.fail("no schedules exist"),
        data_dir=".",
        sleep=sleep,
        **kwargs,
    )


def test_scheduler_runs_the_digest_once_per_interval() -> None:
    runs: list[int] = []
    ticks = 0

    async def sleep(_seconds: float) -> None:
        nonlocal ticks
        ticks += 1
        if ticks >= 3:
            raise asyncio.CancelledError

    scheduler = _scheduler(sleep, digest_runner=lambda: runs.append(1))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(scheduler.run_forever())
    # Three ticks of the ingestion loop, one digest fetch: the digest keeps its
    # own much longer interval (24h by default).
    assert runs == [1]


def test_scheduler_digest_failure_does_not_stop_the_loop() -> None:
    ticks = 0

    async def sleep(_seconds: float) -> None:
        nonlocal ticks
        ticks += 1
        if ticks >= 2:
            raise asyncio.CancelledError

    def boom() -> None:
        raise RuntimeError("arXiv is down")

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_scheduler(sleep, digest_runner=boom).run_forever())
    assert ticks == 2
