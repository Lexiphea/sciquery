from __future__ import annotations

import csv
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from sciquery.embedding.base import BaseEmbedder
from sciquery.evaluation import (
    BeirBenchmark,
    CitationPairsBenchmark,
    bootstrap_ci,
    evaluate_citation_extraction,
    evaluate_context_relevance,
    evaluate_synthesis,
    export_csv,
    extract_key_phrases,
    fleiss_kappa,
    generate_citation_pairs,
    load_citation_gold,
    load_multihop_queries,
    mean_aggregate,
    mrr,
    ndcg_at_k,
    paired_t_test,
    precision_at_k,
    recall_at_k,
    render_report,
    run_ablation,
    run_load_test,
    run_no_synthesis_ablation,
    run_self_consistency,
    save_run,
)
from sciquery.evaluation.base import BaseBenchmark, EvalResult
from sciquery.evaluation.beir_benchmark import DATASET_REGISTRY, resolve_beir_dataset
from sciquery.evaluation.self_consistency import fallback_query_from_abstract
from sciquery.models import Base, Citation, EvaluationRun, Paper
from sciquery.retrieval.base import BaseRetriever, RetrievalMode, RetrievedItem
from sciquery.synthesis import MockLLMProvider, Synthesizer
from sciquery.synthesis.base import Claim, SourceRef, SynthesisResult


class FakeRetriever(BaseRetriever):
    def __init__(self, scripted: dict[str, list[str]]) -> None:
        self.scripted = scripted

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode,
        top_k: int = 10,
        filters: dict | None = None,
        max_hops: int = 2,
    ) -> list[RetrievedItem]:
        del mode, filters, max_hops
        return [
            RetrievedItem(paper_id=paper_id, text=paper_id, score=1.0 / (index + 1))
            for index, paper_id in enumerate(self.scripted.get(query, [])[:top_k])
        ]


class VectorEmbedder(BaseEmbedder):
    model_name = "vector"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.asarray([self.embed_query(text) for text in texts], dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        if "orthogonal" in text:
            return np.asarray([0.0, 1.0], dtype=np.float32)
        return np.asarray([1.0, 0.0], dtype=np.float32)


def _ci_tuple(value: object) -> bool:
    return (
        isinstance(value, tuple)
        and len(value) == 2
        and all(isinstance(item, float) for item in value)
        and value[0] <= value[1]
    )


def test_metrics_correctness_and_edge_cases() -> None:
    qrels = {"d1": 3, "d2": 2, "d3": 0, "d4": 1}
    ranked = ["d2", "d3", "d1"]

    assert precision_at_k(ranked, qrels, 2) == 0.5
    assert recall_at_k(ranked, qrels, 3) == 2 / 3
    expected_dcg = 3 / 1 + 0 / math.log2(3) + 7 / math.log2(4)
    expected_idcg = 7 / 1 + 3 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(ranked, qrels, 3) == expected_dcg / expected_idcg
    assert mrr(["x", "d4", "d1"], qrels) == 0.5

    assert precision_at_k(["x"], qrels, 1) == 0.0
    assert recall_at_k(["x"], qrels, 1) == 0.0
    assert ndcg_at_k(["x"], qrels, 1) == 0.0
    assert mrr(["x"], qrels) == 0.0
    assert mean_aggregate({"q1": {"a": 1.0}, "q2": {"a": 3.0}}) == {"a": 2.0}


def test_ranked_metrics_dedupe_duplicate_doc_ids() -> None:
    qrels = {"p1": 1}
    ranked = ["p1", "p1"]

    assert recall_at_k(ranked, qrels, 2) == 1.0
    assert ndcg_at_k(ranked, qrels, 2) == 1.0


def test_paired_t_test_sanity() -> None:
    assert paired_t_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == (0.0, 1.0)
    t_stat, p_value = paired_t_test([5, 6, 7, 8, 9], [1, 1, 1, 1, 1])
    assert t_stat > 5
    assert p_value < 0.01


def _write_beir_fixture(path: Path) -> None:
    (path / "qrels").mkdir()
    corpus = [
        {"_id": "d1", "title": "A", "text": "alpha"},
        {"_id": "d2", "title": "B", "text": "beta"},
        {"_id": "d3", "title": "C", "text": "gamma"},
    ]
    queries = [{"_id": "q1", "text": "first"}, {"_id": "q2", "text": "second"}]
    (path / "corpus.jsonl").write_text(
        "\n".join(json.dumps(record) for record in corpus), encoding="utf-8"
    )
    (path / "queries.jsonl").write_text(
        "\n".join(json.dumps(record) for record in queries), encoding="utf-8"
    )
    with (path / "qrels" / "test.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["query-id", "corpus-id", "score"], delimiter="\t"
        )
        writer.writeheader()
        writer.writerow({"query-id": "q1", "corpus-id": "d1", "score": "1"})
        writer.writerow({"query-id": "q2", "corpus-id": "d2", "score": "1"})


def test_beir_benchmark_end_to_end(tmp_path: Path) -> None:
    _write_beir_fixture(tmp_path)
    benchmark = BeirBenchmark(tmp_path, clock=iter([0.0, 0.1, 0.1, 0.3]).__next__)
    retriever = FakeRetriever({"first": ["d1", "d3"], "second": ["d3", "d2"]})

    result = benchmark.run(retriever, RetrievalMode.hybrid, k=2)

    assert result.metrics["precision_at_k"] == 0.5
    assert result.metrics["recall_at_k"] == 1.0
    assert result.metrics["mrr"] == 0.75
    assert _ci_tuple(result.metrics["ndcg_ci95"])
    assert _ci_tuple(result.metrics["mrr_ci95"])
    assert result.metrics["mean_latency_sec"] == 0.15
    assert result.per_query["q2"]["ranked_doc_ids"] == ["d3", "d2"]


def test_beir_dataset_registry_actionable_error(tmp_path: Path) -> None:
    original = DATASET_REGISTRY["scifact"]
    DATASET_REGISTRY["scifact"] = tmp_path / "missing-scifact"
    try:
        try:
            resolve_beir_dataset("scifact")
        except FileNotFoundError as exc:
            assert "scripts/download_beir.py scifact" in str(exc)
        else:
            raise AssertionError("missing dataset should raise")
    finally:
        DATASET_REGISTRY["scifact"] = original


def test_beir_dataset_registry_resolves_independent_of_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DATASET_REGISTRY entries must resolve to a stable, absolute location
    # rather than being re-interpreted against whatever directory the
    # process happens to be running from.
    scifact_dir = DATASET_REGISTRY["scifact"]
    assert scifact_dir.is_absolute()

    other_cwd = tmp_path / "somewhere-else"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    with pytest.raises(FileNotFoundError) as exc_info:
        resolve_beir_dataset("scifact")
    assert str(scifact_dir) in str(exc_info.value)
    # A CWD-relative resolution would have looked for the dataset under the
    # process's current directory instead of the stable anchored path.
    assert str(other_cwd) not in str(exc_info.value)


def test_download_beir_extract_zip_safe(tmp_path: Path) -> None:
    from scripts.download_beir import dataset_url, extract_zip

    zip_path = tmp_path / "scifact.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("scifact/corpus.jsonl", "{}\n")

    extracted = extract_zip(zip_path, tmp_path / "out")

    assert dataset_url("scifact").endswith("/scifact.zip")
    assert (extracted / "corpus.jsonl").read_text(encoding="utf-8") == "{}\n"


def test_citation_pairs_generation_and_benchmark() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all(
            [
                Paper(paper_id="p1", title="Citing", abstract="fallback abstract"),
                Paper(paper_id="p2", title="Cited", abstract="target abstract"),
                Citation(
                    citation_id="c1",
                    citing_paper_id="p1",
                    cited_paper_id="p2",
                    context_sentence="This work uses the cited method.",
                ),
            ]
        )
        session.commit()

        pairs = generate_citation_pairs(session)
        assert pairs == [
            {
                "query_id": "c1",
                "query": "This work uses the cited method.",
                "relevant_paper_ids": ["p2"],
            }
        ]

        benchmark = CitationPairsBenchmark(pairs=pairs, clock=iter([1.0, 1.2]).__next__)
        result = benchmark.run(
            FakeRetriever({"This work uses the cited method.": ["p3", "p2"]}),
            RetrievalMode.hybrid,
            k=2,
        )
        assert result.metrics["recall_at_k"] == 1.0
        assert result.metrics["mrr"] == 0.5
        assert _ci_tuple(result.metrics["ndcg_ci95"])
        assert _ci_tuple(result.metrics["mrr_ci95"])
        assert result.metrics["mean_latency_sec"] == 0.19999999999999996


def test_citation_pairs_abstract_key_phrases_and_intro_filter() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    abstract = "Neural citation graph retrieval improves scientific search for medical evidence."
    with Session(engine) as session:
        session.add_all(
            [
                Paper(paper_id="p1", title="Citing", abstract=abstract),
                Paper(paper_id="p2", title="Cited A", abstract="target"),
                Paper(paper_id="p3", title="Cited B", abstract="target"),
                Citation(
                    citation_id="c1",
                    citing_paper_id="p1",
                    cited_paper_id="p2",
                    context_sentence="Context sentence wins.",
                    section_name="Introduction",
                ),
                Citation(
                    citation_id="c2",
                    citing_paper_id="p1",
                    cited_paper_id="p3",
                    section_name="Introduction",
                ),
                Citation(
                    citation_id="c3",
                    citing_paper_id="p1",
                    cited_paper_id="p2",
                    section_name="Methods",
                ),
            ]
        )
        session.commit()

        phrases = extract_key_phrases(abstract, max_phrases=2)
        assert phrases[0] == "neural citation graph retrieval"

        pairs = generate_citation_pairs(session)
        by_id = {pair["query_id"]: pair for pair in pairs}
        assert by_id["c1"]["query"] == "Context sentence wins."
        assert by_id["c2"]["query"] != abstract
        assert "neural citation graph retrieval" in by_id["c2"]["query"]

        intro_pairs = generate_citation_pairs(session, require_introduction=True)
        assert [pair["query_id"] for pair in intro_pairs] == ["c1", "c2"]

        benchmark = CitationPairsBenchmark(session=session, require_introduction=True)
        assert [pair["query_id"] for pair in benchmark.pairs] == ["c1", "c2"]


def test_citation_quality_loader_field_prf_and_bootstrap_ci(tmp_path: Path) -> None:
    gold_path = tmp_path / "gold.json"
    gold_path.write_text(
        json.dumps(
            {
                "papers": [
                    {
                        "paper_id": "paper-1",
                        "pdf_path": "paper-1.pdf",
                        "references": [
                            {
                                "author": "Smith",
                                "title": "Good Paper",
                                "venue": "ICML",
                                "year": 2020,
                                "doi": "10.1/x",
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert load_citation_gold(gold_path)[0]["paper_id"] == "paper-1"

    gold = [
        {
            "citing_paper_id": "a",
            "cited_paper_id": "b",
            "author": "Smith",
            "title": "Good Paper",
            "venue": "ICML",
            "year": 2020,
            "doi": "10.1/x",
        }
    ]
    predicted = [
        {
            "citing_paper_id": "a",
            "cited_paper_id": "b",
            "title": "good paper",
            "venue": "ICML",
            "year": 2021,
        },
        {
            "citing_paper_id": "a",
            "cited_paper_id": "c",
            "author": "Jones",
            "title": "Spurious Paper",
            "doi": "10.1/spurious",
            "malformed": True,
        },
    ]

    result = evaluate_citation_extraction(predicted, gold)

    assert result["field_accuracy"]["title"] == 1.0
    assert result["field_accuracy"]["author"] == 0.0
    assert result["field_precision_recall_f1"]["title"] == {
        "precision": 0.5,
        "recall": 1.0,
        "f1": 2 / 3,
    }
    assert result["field_precision_recall_f1"]["author"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }
    assert result["field_precision_recall_f1"]["year"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }
    assert result["edge_precision"] == 0.5
    assert result["edge_recall"] == 1.0
    assert result["doi_resolution_accuracy"] == 0.0
    assert result["failure_taxonomy"] == {
        "missing_author": 1,
        "wrong_year": 1,
        "unresolved_doi": 1,
        "malformed": 1,
        "wrong_link": 1,
    }
    assert bootstrap_ci([0.0, 1.0, 1.0], n_boot=20, seed=7) == bootstrap_ci(
        [0.0, 1.0, 1.0], n_boot=20, seed=7
    )


def test_citation_field_prf_does_not_positionally_pair_unmatched_records() -> None:
    gold = [
        {
            "citing_paper_id": "gold-citing",
            "cited_paper_id": "gold-cited",
            "title": "Gold Title",
            "year": 2020,
        }
    ]
    predicted = [
        {
            "citing_paper_id": "pred-citing",
            "cited_paper_id": "pred-cited",
            "title": "Predicted Title",
            "author": "Ada",
        }
    ]

    result = evaluate_citation_extraction(predicted, gold)

    assert result["field_precision_recall_f1"]["title"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }
    assert result["field_precision_recall_f1"]["year"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }
    assert result["field_precision_recall_f1"]["author"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }


def test_context_relevance_metric_with_fake_embedder() -> None:
    result = evaluate_context_relevance(
        [
            {"context_sentence": "same topic", "cited_abstract": "same abstract"},
            {"context_sentence": "same topic", "cited_abstract": "orthogonal abstract"},
        ],
        VectorEmbedder(),
        n_boot=20,
        seed=3,
    )

    assert result["mean_context_relevance"] == 0.5
    assert result["num_pairs"] == 2
    assert result["context_relevance_ci95"] == (0.0, 1.0)


def test_synthesis_eval_and_fleiss_kappa() -> None:
    results = [
        SynthesisResult(
            answer="answer",
            sources=[SourceRef(paper_id="p1")],
            source_map={"S1": "p1"},
            claims=[
                Claim(claim="supported", source_ids=["S1"], support_status="supported"),
                Claim(claim="bad source", source_ids=["missing"], support_status="unsupported"),
                Claim(claim="uncited", source_ids=[], support_status="unsupported"),
            ],
        ),
        SynthesisResult(answer="Cannot answer from the evidence.", claims=[], sources=[]),
    ]

    metrics = evaluate_synthesis(results)

    assert metrics["hallucination_rate"] == 2 / 3
    assert metrics["citation_validity_rate"] == 1 / 3
    assert metrics["support_distribution"] == {
        "direct": 1 / 3,
        "cited_unverified": 0.0,
        "unsupported": 2 / 3,
    }
    assert metrics["answers_refused"] == 1

    ratings = [
        [0, 0, 0, 0, 14],
        [0, 2, 6, 4, 2],
        [0, 0, 3, 5, 6],
        [0, 3, 9, 2, 0],
        [2, 2, 8, 1, 1],
        [7, 7, 0, 0, 0],
        [3, 2, 6, 3, 0],
        [2, 5, 3, 2, 2],
        [6, 5, 2, 1, 0],
        [0, 2, 2, 3, 7],
    ]
    assert round(fleiss_kappa(ratings), 3) == 0.210


class FixedBenchmark(BaseBenchmark):
    def run(self, retriever: BaseRetriever, mode: RetrievalMode, k: int = 10) -> EvalResult:
        del retriever, k
        ndcg = 1.0 if mode == RetrievalMode.hybrid else 0.5
        return EvalResult(
            benchmark_name="fixed",
            retrieval_mode=str(mode),
            metrics={"ndcg_at_k": ndcg, "mrr": ndcg},
            per_query={"q1": {"ndcg_at_k": ndcg}, "q2": {"ndcg_at_k": ndcg}},
        )


def test_ablation_comparison_structure() -> None:
    result = run_ablation(
        FakeRetriever({}),
        FixedBenchmark(),
        [RetrievalMode.hybrid, RetrievalMode.ablation_no_graph],
        k=10,
    )

    assert set(result["results"]) == {"hybrid", "ablation_no_graph"}
    assert result["comparison"]["hybrid"]["deltas_vs_hybrid"]["ndcg_at_k"] == 0.0
    assert result["comparison"]["ablation_no_graph"]["deltas_vs_hybrid"]["ndcg_at_k"] == -0.5
    assert result["comparison"]["ablation_no_graph"]["ndcg_p_value"] == 0.0
    assert "mrr" in result["comparison"]["ablation_no_graph"]["paired_t_tests"]
    assert set(result["comparison"]["ablation_no_graph"]["ci95"]) == {
        "precision_at_k",
        "recall_at_k",
        "ndcg_at_k",
        "mrr",
    }
    assert _ci_tuple(result["comparison"]["ablation_no_graph"]["ci95"]["ndcg_at_k"])


def test_no_synthesis_ablation_with_mock_llm_provider() -> None:
    provider = MockLLMProvider(["p1 [S1].", "p1 [S1]."])
    synthesizer = Synthesizer(
        provider,
        lambda paper_id: {"title": paper_id, "abstract": f"{paper_id} is relevant"},
    )

    result = run_no_synthesis_ablation(
        FakeRetriever({"query": ["p1", "p2"]}),
        synthesizer,
        [{"query_id": "q1", "query": "query", "relevant_paper_ids": ["p1"]}],
        k=2,
    )

    assert result["retrieval_only"]["metrics"]["recall_at_k"] == 1.0
    assert result["full_rag"]["metrics"]["citation_validity_rate"] == 1.0
    assert result["full_rag"]["metrics"]["hallucination_rate"] == 0.0
    assert len(provider.calls) <= 2


def test_self_consistency_with_mock_llm_and_fallback() -> None:
    provider = MockLLMProvider(["query one", "query two"])
    result = run_self_consistency(
        [
            {"paper_id": "p1", "title": "One", "abstract": "Neural retrieval search."},
            {"paper_id": "p2", "title": "Two", "abstract": "Citation graph search."},
        ],
        FakeRetriever({"query one": ["p1"], "query two": ["p3", "p2"]}),
        llm_provider=provider,
        sample_size=2,
        k=2,
    )

    assert result["metrics"]["top_1_rate"] == 0.5
    assert result["metrics"]["top_5_rate"] == 1.0
    assert result["metrics"]["mrr"] == 0.75
    assert fallback_query_from_abstract("Neural neural retrieval with citation graphs.") == (
        "neural retrieval citation graphs"
    )


class FakeClock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        self.value += 0.01
        return self.value


def test_load_test_fast_fake_clock() -> None:
    def request(query: str) -> str:
        if query == "bad":
            raise RuntimeError
        return query

    result = run_load_test(request, ["a", "bad", "b", "c"], concurrency=2, clock=FakeClock())

    assert result["failure_rate"] == 0.25
    assert result["p95_latency"] >= result["p50_latency"] >= 0.0
    assert result["p99_latency"] >= result["p95_latency"]
    assert result["throughput_qps"] > 0
    assert result["requests"] == 4
    assert result["failures"] == 1
    assert result["memory_peak_mb"] >= result["memory_before_mb"] >= 0.0
    assert result["memory_peak_mb"] >= result["memory_after_mb"] >= 0.0


def test_index_memory_profile_helpers() -> None:
    from scripts.profile_index_memory import format_markdown, synthetic_vectors

    vectors = synthetic_vectors(3, 2, seed=7)
    markdown = format_markdown(
        [
            {
                "docs": 3,
                "dim": 2,
                "index_count": 3,
                "index_capacity": 3,
                "rss_before_mb": 1.0,
                "rss_after_mb": 2.0,
                "rss_delta_mb": 1.0,
            }
        ]
    )

    assert vectors.shape == (3, 2)
    assert np.linalg.norm(vectors[0]) == pytest.approx(1.0)
    assert "| docs | dim | index_count |" in markdown


def test_multihop_loader_validates_fixture() -> None:
    records = load_multihop_queries()

    assert len(records) == 20
    assert {record["difficulty"] for record in records} <= {"easy", "medium", "hard"}
    for record in records:
        assert {"id", "query", "topic", "difficulty", "expected_capabilities", "notes"} <= set(
            record
        )
        assert "multi_hop" in record["expected_capabilities"]
        assert len(record["expected_capabilities"]) >= 2


def test_report_render_csv_and_save_run(tmp_path: Path) -> None:
    result = EvalResult(
        benchmark_name="bench",
        retrieval_mode="hybrid",
        metrics={"ndcg_at_k": 0.75, "mrr": 1.0},
        per_query={},
    )
    markdown = render_report({"run": result})
    assert "| name | benchmark | mrr | ndcg_at_k | retrieval_mode |" in markdown
    assert "| run | bench | 1.0000 | 0.7500 | hybrid |" in markdown

    csv_path = tmp_path / "report.csv"
    export_csv({"run": result}, csv_path)
    assert "ndcg_at_k" in csv_path.read_text(encoding="utf-8")

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        run = save_run(session, result, embedding_model="fake", index_version="v1")
        session.commit()
        saved = session.scalar(select(EvaluationRun).where(EvaluationRun.run_id == run.run_id))
    assert saved is not None
    assert saved.metrics == {"ndcg_at_k": 0.75, "mrr": 1.0}
