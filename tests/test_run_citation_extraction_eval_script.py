from __future__ import annotations

import json
from pathlib import Path

import httpx
from scripts.run_citation_extraction_eval import (
    _match_references,
    enrich_gold_with_arxiv,
    evaluate_stages,
)
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from sciquery.evaluation.citation_quality import load_citation_gold
from sciquery.models import Base, Citation, GraphEdge, Paper


def test_committed_citation_gold_has_expected_size() -> None:
    papers = load_citation_gold(Path("data/benchmarks/citation_gold/gold_set.json"))

    assert len(papers) == 50
    assert sum(len(paper["references"]) for paper in papers) == 1_797


def test_arxiv_enrichment_is_cached_and_does_not_mutate_gold(tmp_path: Path) -> None:
    gold = [
        {
            "paper_id": "p1",
            "references": [
                {
                    "title": "A Useful Preprint",
                    "venue": "arXiv",
                    "author": None,
                    "year": 2024,
                    "doi": None,
                }
            ],
        }
    ]
    atom = """<feed xmlns="http://www.w3.org/2005/Atom"><entry>
    <id>https://arxiv.org/abs/2401.01234</id><title>A Useful Preprint</title>
    </entry></feed>"""
    calls = 0

    def respond(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, text=atom)

    cache_path = tmp_path / "cache.json"
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        enriched = enrich_gold_with_arxiv(
            gold, cache_path=cache_path, delay_seconds=0.0, client=client
        )
        again = enrich_gold_with_arxiv(
            gold, cache_path=cache_path, delay_seconds=0.0, client=client
        )

    assert enriched[0]["references"][0]["arxiv_id"] == "2401.01234"
    assert again[0]["references"][0]["arxiv_id"] == "2401.01234"
    assert "arxiv_id" not in gold[0]["references"][0]
    assert calls == 1
    assert json.loads(cache_path.read_text())["a useful preprint"] == "2401.01234"


def test_arxiv_enrichment_batches_title_queries(tmp_path: Path) -> None:
    gold = [
        {
            "paper_id": "p1",
            "references": [
                {"title": "First Preprint", "venue": "arXiv"},
                {"title": "Second Preprint", "venue": "arXiv"},
            ],
        }
    ]
    atom = """<feed xmlns="http://www.w3.org/2005/Atom">
    <entry><id>https://arxiv.org/abs/2401.00001</id><title>First Preprint</title></entry>
    <entry><id>https://arxiv.org/abs/2401.00002</id><title>Second Preprint</title></entry>
    </feed>"""
    calls = 0

    def respond(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, text=atom)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        enriched = enrich_gold_with_arxiv(
            gold,
            cache_path=tmp_path / "cache.json",
            delay_seconds=0.0,
            client=client,
            batch_size=10,
        )

    assert calls == 1
    assert [reference["arxiv_id"] for reference in enriched[0]["references"]] == [
        "2401.00001",
        "2401.00002",
    ]


def test_arxiv_enrichment_prefers_local_corpus_without_network(tmp_path: Path) -> None:
    gold = [
        {
            "paper_id": "p1",
            "references": [
                {
                    "title": "Local Preprint",
                    "venue": "arXiv",
                    "author": None,
                    "year": 2024,
                    "doi": None,
                }
            ],
        }
    ]

    def fail(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("network should not be called")

    with httpx.Client(transport=httpx.MockTransport(fail)) as client:
        enriched = enrich_gold_with_arxiv(
            gold,
            cache_path=tmp_path / "cache.json",
            delay_seconds=0.0,
            client=client,
            known_arxiv_by_title={"local preprint": "2401.99999"},
        )

    reference = enriched[0]["references"][0]
    assert reference["arxiv_id"] == "2401.99999"
    assert reference["arxiv_id_label_source"] == "local_corpus_title_match"


def test_reference_matching_uses_identifier_before_damaged_title() -> None:
    predicted = [{"normalized_title": "damaged", "doi": "10.1/right"}]
    gold = [{"title": "The Correct Title", "doi": "10.1/right"}]

    matches = _match_references(predicted, gold)

    assert [(match.predicted_index, match.gold_index) for match in matches] == [(0, 0)]


def test_citation_stages_score_resolution_and_final_edge(tmp_path: Path) -> None:
    db_path = tmp_path / "citations.db"
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all(
            [
                Paper(paper_id="source", title="Source"),
                Paper(paper_id="target", title="Target Work", doi="10.1/target"),
                Citation(
                    citation_id="c1",
                    citing_paper_id="source",
                    cited_paper_id="target",
                    raw_reference="Target Work doi:10.1/target",
                    normalized_title="Target Work",
                    year=2020,
                    doi="10.1/target",
                    venue="Journal",
                ),
                GraphEdge(
                    source_node_id="source",
                    target_node_id="target",
                    edge_type="CITES",
                ),
            ]
        )
        session.commit()
    gold = [
        {
            "paper_id": "source",
            "references": [
                {
                    "author": None,
                    "title": "Target Work",
                    "venue": "Journal",
                    "year": 2020,
                    "doi": "10.1/target",
                }
            ],
        }
    ]

    stages, references, _breakdowns = evaluate_stages(gold, db_path, seed=3, bootstrap_samples=20)

    by_stage = {row["stage"]: row for row in stages}
    assert all(by_stage[stage]["f1"] == 1.0 for stage in by_stage)
    assert references[0]["expected_paper_id"] == "target"
    assert references[0]["edge_correct"] is True
