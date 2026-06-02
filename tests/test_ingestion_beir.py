from __future__ import annotations

from pathlib import Path

from sciquery.ingestion import BeirAdapter, load_corpus, load_qrels, load_queries


def test_beir_loader_reads_corpus_queries_and_qrels(tmp_path: Path) -> None:
    (tmp_path / "qrels").mkdir()
    (tmp_path / "corpus.jsonl").write_text(
        '{"_id": "d1", "title": "Neural IR", "text": "Dense retrieval text."}\n'
        '{"_id": "d2", "title": "Other", "text": "Different text."}\n',
        encoding="utf-8",
    )
    (tmp_path / "queries.jsonl").write_text(
        '{"_id": "q1", "text": "dense retrieval"}\n',
        encoding="utf-8",
    )
    (tmp_path / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\n",
        encoding="utf-8",
    )

    corpus = load_corpus(tmp_path)
    queries = load_queries(tmp_path)
    qrels = load_qrels(tmp_path)
    matches = BeirAdapter(tmp_path).search("dense", 10)

    assert [paper.external_ids["beir_id"] for paper in corpus] == ["d1", "d2"]
    assert corpus[0].abstract == "Dense retrieval text."
    assert queries == {"q1": "dense retrieval"}
    assert qrels == {"q1": {"d1": 1}}
    assert [paper.title for paper in matches] == ["Neural IR"]
