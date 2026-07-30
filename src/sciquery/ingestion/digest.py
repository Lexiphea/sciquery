"""arXiv digest as a review queue (F15).

Deliberately *not* auto-ingest. A fetch reads the recent arXiv listings for the
categories the corpus already reads, drops anything the library already holds or
a human has already dismissed, scores each survivor by how close it sits to the
corpus, and parks it as a pending row. Nothing enters the library until someone
accepts it, and an accept goes through the same arXiv ingestion path a manual
fetch uses -- job runner, throttle, PDF validation, parsing and indexing.

Closeness re-uses the paper-level vector index that backs "papers like this":
the candidate's title+abstract is embedded with the corpus embedder and scored
as the maximum cosine similarity against that index. A candidate scores None
when the index is empty, which is honest about there being nothing to be near.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from sciquery.embedding.chunker import build_paper_text
from sciquery.identifiers import normalize_arxiv
from sciquery.ingestion.base import BaseSourceAdapter
from sciquery.models import DigestItem, Paper
from sciquery.schemas import PaperMetadata

if TYPE_CHECKING:
    from sciquery.api.container import AppState

PENDING = "pending"
ACCEPTED = "accepted"
DISMISSED = "dismissed"

# arXiv category tokens: an archive, optionally with a subject class
# ("cs.CL", "stat.ML", "hep-th", "math-ph"). Paper keywords carry free-text
# author keywords too, and this is what separates the two.
_CATEGORY_RE = re.compile(r"^[a-z][a-z-]{1,14}(?:\.[A-Za-z]{2})?$")
# Neighbours consulted per candidate. Only the best one sets the score; a few
# more cost nothing and make the max robust to one odd vector.
_SCORE_NEIGHBOURS = 5


@dataclass(frozen=True)
class DigestFetchResult:
    """What one fetch did. The skip counts are the point of a review queue:
    they say why the candidate list is shorter than the listing was."""

    categories: list[str]
    fetched: int = 0
    added: int = 0
    skipped_in_corpus: int = 0
    skipped_seen: int = 0


def parse_categories(raw: str) -> list[str]:
    """Split a comma-separated category override, keeping order and dropping dups."""
    seen: dict[str, None] = {}
    for part in raw.split(","):
        value = part.strip()
        if value:
            seen.setdefault(value, None)
    return list(seen)


def corpus_categories(session: Session, *, override: str = "", limit: int = 6) -> list[str]:
    """The arXiv categories the corpus reads, most-represented first.

    Derived from each paper's ``keywords``, where the arXiv adapter stores the
    listing's categories. A configured override replaces the derivation wholesale
    -- category choice is research scope, so an operator who states it should not
    have it silently widened.
    """
    configured = parse_categories(override)
    if configured:
        return configured[:limit]

    counts: Counter[str] = Counter()
    for (keywords,) in session.execute(select(Paper.keywords)):
        for value in keywords or ():
            if isinstance(value, str) and _CATEGORY_RE.match(value.strip()):
                counts[value.strip()] += 1
    # Frequency first, then name, so equally-common categories order stably.
    return [
        category for category, _count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ][:limit]


def digest_query(categories: Sequence[str]) -> str:
    """The arXiv search expression for a digest run.

    The adapter already sorts by submission date descending, so an OR over the
    categories is the whole "what is new here" query.
    """
    return " OR ".join(f"cat:{category}" for category in categories)


def score_against_corpus(
    state: AppState, candidates: Sequence[PaperMetadata]
) -> list[float | None]:
    """Closeness of each candidate to the corpus, or None when there is no index.

    One embedding batch for the whole page, then one ANN query per candidate.
    """
    if not candidates:
        return []
    if state.index_manager.namespaces["papers"].index.count == 0:
        return [None] * len(candidates)
    texts = [build_paper_text(meta.title, meta.abstract, []) for meta in candidates]
    vectors = state.embedder.embed_texts(texts)
    scores: list[float | None] = []
    for index in range(len(candidates)):
        hits = state.index_manager.search_papers(vectors[index], _SCORE_NEIGHBOURS)
        scores.append(round(max((score for _id, score in hits), default=0.0), 6))
    return scores


def _corpus_arxiv_ids(session: Session) -> set[str]:
    keys: set[str] = set()
    rows = session.execute(select(Paper.arxiv_id_key, Paper.arxiv_id, Paper.external_ids))
    for arxiv_id_key, arxiv_id, external_ids in rows:
        candidates = [arxiv_id_key, arxiv_id, (external_ids or {}).get("arxiv_id")]
        for candidate in candidates:
            if candidate and (key := normalize_arxiv(str(candidate))) is not None:
                keys.add(key)
    return keys


def fetch_digest(
    state: AppState,
    *,
    adapter: BaseSourceAdapter | None = None,
    max_results: int | None = None,
) -> DigestFetchResult:
    """Pull one page of recent arXiv listings into the review queue.

    Capped at one arXiv request per run (``digest_max_results_per_fetch``
    listings) so a manual trigger stays polite. Candidates already in the corpus
    or already in the queue -- pending, accepted, or dismissed -- are counted and
    dropped, which is what makes a dismissal permanent.
    """
    limit = max_results or state.settings.digest_max_results_per_fetch
    with state.session_factory() as session:
        categories = corpus_categories(
            session,
            override=state.settings.digest_categories,
            limit=state.settings.digest_max_categories,
        )
    if not categories:
        return DigestFetchResult(categories=[])

    source = adapter or state.adapter_for("arxiv")
    # One request per run, but still through the process-wide budget arXiv's
    # legacy interfaces require: a reader clicking "Fetch now" twice in a second
    # must not outpace it.
    state.job_runner.throttle()
    listings = source.search(digest_query(categories), limit)

    with state.session_factory() as session:
        in_corpus = _corpus_arxiv_ids(session)
        seen = set(session.scalars(select(DigestItem.arxiv_id)))
        keep: list[tuple[str, PaperMetadata]] = []
        skipped_in_corpus = 0
        skipped_seen = 0
        for meta in listings:
            key = normalize_arxiv(meta.arxiv_id) if meta.arxiv_id else None
            if key is None:
                continue
            if key in in_corpus:
                skipped_in_corpus += 1
                continue
            if key in seen:
                skipped_seen += 1
                continue
            seen.add(key)
            keep.append((key, meta))

        scores = score_against_corpus(state, [meta for _key, meta in keep])
        added = 0
        for (key, meta), score in zip(keep, scores, strict=True):
            # A concurrent fetch can have queued the same candidate since the
            # ``seen`` snapshot was taken. Each row gets its own savepoint so that
            # race costs the one candidate it lost, not the whole page.
            try:
                with session.begin_nested():
                    session.add(
                        DigestItem(
                            arxiv_id=key,
                            title=meta.title,
                            authors=list(meta.authors),
                            year=meta.year,
                            abstract=meta.abstract,
                            categories=list(meta.keywords),
                            score=score,
                            status=PENDING,
                        )
                    )
            except IntegrityError:
                skipped_seen += 1
                continue
            added += 1
        session.commit()

    return DigestFetchResult(
        categories=categories,
        fetched=len(listings),
        added=added,
        skipped_in_corpus=skipped_in_corpus,
        skipped_seen=skipped_seen,
    )


def ingest_accepted(state: AppState, arxiv_id: str) -> str | None:
    """Ingest an accepted candidate through the normal arXiv path.

    Runs the shared job runner synchronously against an ``id:`` query, so the
    accept inherits the throttle, retry taxonomy, PDF validation and parsing that
    every other arXiv ingestion gets. Returns the resulting ``paper_id``, or None
    if the ingestion did not succeed.

    Success is read off the *job*, never off the presence of a ``Paper`` row. The
    runner stores each candidate's metadata before it parses and indexes the PDF,
    so a parser that throws leaves a metadata-only paper behind a failed job --
    and an accept that trusted that row would mark the candidate "added to your
    library" with nothing indexed and no way back into the queue.
    """
    from sciquery.api.routes.ingest import process_ingested_paper

    def process_paper(
        metadata: PaperMetadata,
        pdf_path: Path | None,
        pdf_hash: str | None,
    ) -> None:
        parsed = state.parse_pdf(pdf_path) if pdf_path is not None else None
        # refresh_indexes stays on: one accepted paper is exactly the incremental
        # indexing path a single upload takes, not a corpus-wide rebuild.
        process_ingested_paper(state, metadata, pdf_hash=pdf_hash, parsed=parsed)

    job = state.job_runner.run_job(
        state.adapter_for("arxiv"),
        f"id:{arxiv_id}",
        1,
        state.session_factory,
        Path(state.settings.data_dir),
        process_paper=process_paper,
    )
    if job.status != "completed":
        return None
    with state.session_factory() as session:
        return session.scalar(select(Paper.paper_id).where(Paper.arxiv_id_key == arxiv_id))
