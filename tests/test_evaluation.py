from __future__ import annotations

import csv
import json
import math
import re
import zipfile
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from sciquery.api.container import AppState
from sciquery.api.routes.evaluate import (
    CorpusSnapshotRequest,
    RetrievalEvalRequest,
    create_corpus_snapshot,
    evaluate_retrieval,
)
from sciquery.embedding.base import BaseEmbedder
from sciquery.evaluation import (
    BeirBenchmark,
    CitationPairsBenchmark,
    average_precision_at_k,
    bootstrap_ci,
    evaluate_citation_extraction,
    evaluate_context_relevance,
    evaluate_synthesis,
    export_csv,
    export_html,
    extract_key_phrases,
    fleiss_kappa,
    generate_citation_pairs,
    git_provenance,
    hit_rate_at_k,
    load_citation_gold,
    load_multihop_queries,
    mask_leakage,
    mean_aggregate,
    mean_average_precision,
    mrr,
    ndcg_at_k,
    paired_permutation_test,
    paired_t_test,
    precision_at_k,
    recall_at_k,
    render_html,
    render_report,
    run_ablation,
    run_load_test,
    run_no_synthesis_ablation,
    run_self_consistency,
    save_run,
)
from sciquery.evaluation.base import BaseBenchmark, EvalResult
from sciquery.evaluation.beir_benchmark import DATASET_REGISTRY, resolve_beir_dataset
from sciquery.evaluation.self_consistency import (
    fallback_query_from_abstract,
    generate_self_consistency_query,
)
from sciquery.models import (
    Base,
    Citation,
    CorpusSnapshot,
    EvaluationRun,
    Paper,
    SnapshotSealedError,
    compute_corpus_manifest,
)
from sciquery.retrieval.base import BaseRetriever, ModePolicy, RetrievalMode, RetrievedItem
from sciquery.synthesis import BaseLLMProvider, MockLLMProvider, Synthesizer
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
        policy: ModePolicy | None = None,
        cancel_event: Event | None = None,
    ) -> list[RetrievedItem]:
        del mode, filters, max_hops, policy, cancel_event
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
    assert hit_rate_at_k(["x", "d4"], qrels, 1) == 0.0
    assert hit_rate_at_k(["x", "d4"], qrels, 2) == 1.0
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
    progress: list[tuple[int, int, str]] = []
    benchmark.progress_callback = lambda completed, total, query_id: progress.append(
        (completed, total, query_id)
    )
    retriever = FakeRetriever({"first": ["d1", "d3"], "second": ["d3", "d2"]})

    result = benchmark.run(retriever, RetrievalMode.hybrid, k=2)

    assert result.metrics["precision_at_k"] == 0.5
    assert result.metrics["recall_at_k"] == 1.0
    assert result.metrics["mrr"] == 0.75
    assert _ci_tuple(result.metrics["ndcg_ci95"])
    assert _ci_tuple(result.metrics["mrr_ci95"])
    assert result.metrics["mean_latency_sec"] == 0.15
    assert result.per_query["q2"]["ranked_doc_ids"] == ["d3", "d2"]
    assert progress == [(1, 2, "q1"), (2, 2, "q2")]
    assert not hasattr(benchmark, "corpus")


def test_beir_benchmark_rejects_empty_qrels(tmp_path: Path) -> None:
    _write_beir_fixture(tmp_path)
    (tmp_path / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\n", encoding="utf-8")

    with pytest.raises(ValueError, match="no 'test' qrels"):
        BeirBenchmark(tmp_path)


def test_beir_benchmark_rejects_qrels_without_matching_queries(tmp_path: Path) -> None:
    _write_beir_fixture(tmp_path)
    (tmp_path / "queries.jsonl").write_text(
        json.dumps({"_id": "other", "text": "unjudged"}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="no queries covered"):
        BeirBenchmark(tmp_path)


def test_beir_benchmark_scores_only_qrels_covered_queries(tmp_path: Path) -> None:
    _write_beir_fixture(tmp_path)
    queries_path = tmp_path / "queries.jsonl"
    extra = json.dumps({"_id": "q-train-only", "text": "unjudged train query"})
    queries_path.write_text(
        queries_path.read_text(encoding="utf-8") + "\n" + extra, encoding="utf-8"
    )
    benchmark = BeirBenchmark(tmp_path, clock=iter([0.0, 0.1, 0.1, 0.3]).__next__)
    retriever = FakeRetriever({"first": ["d1", "d3"], "second": ["d3", "d2"]})

    result = benchmark.run(retriever, RetrievalMode.hybrid, k=2)

    assert result.metrics["num_queries"] == 2.0
    assert "q-train-only" not in result.per_query
    # Means are unchanged by the unjudged query's presence in queries.jsonl.
    assert result.metrics["recall_at_k"] == 1.0


def test_beir_dataset_registry_resolves_independent_of_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DATASET_REGISTRY entries must resolve to a stable, absolute location
    # rather than being re-interpreted against whatever directory the
    # process happens to be running from.
    scifact_dir = DATASET_REGISTRY["scifact"]
    assert scifact_dir.is_absolute()

    # Use a guaranteed-missing absolute path so the test behaves the same
    # whether or not the real dataset has been downloaded locally.
    missing_dir = tmp_path / "registry-anchor" / "scifact"
    monkeypatch.setitem(DATASET_REGISTRY, "scifact", missing_dir)

    other_cwd = tmp_path / "somewhere-else"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    with pytest.raises(FileNotFoundError) as exc_info:
        resolve_beir_dataset("scifact")
    assert str(missing_dir) in str(exc_info.value)
    assert "scripts/download_beir.py scifact" in str(exc_info.value)
    # A CWD-relative resolution would have looked for the dataset under the
    # process's current directory instead of the stable anchored path.
    assert str(other_cwd) not in str(exc_info.value)


def test_download_beir_extract_zip_safe(tmp_path: Path) -> None:
    from scripts.download_beir import extract_zip

    zip_path = tmp_path / "scifact.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("scifact/corpus.jsonl", "{}\n")

    extracted = extract_zip(zip_path, tmp_path / "out")

    assert (extracted / "corpus.jsonl").read_text(encoding="utf-8") == "{}\n"

    unsafe_zip = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(unsafe_zip, "w") as archive:
        archive.writestr("../evil.txt", "escape")
    with pytest.raises(ValueError, match="Unsafe zip member path"):
        extract_zip(unsafe_zip, tmp_path / "unsafe-out")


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
                "citing_paper_id": "p1",
                "relevant_paper_ids": ["p2"],
                "held_out_context_ids": ["c1"],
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
        assert result.metrics["mean_latency_sec"] == pytest.approx(0.2)


def test_citation_pairs_benchmark_ci_seed_controls_bootstrap_draws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression test: recorded seeds must actually control the bootstrap CI's
    # RNG rather than the benchmark silently using its own fixed default seed.
    import sciquery.evaluation.citation_pairs as citation_pairs_module

    captured_seeds: list[int | None] = []
    original_bootstrap_ci = citation_pairs_module.bootstrap_ci

    def _spy(values: list[float], n_boot: int = 1000, alpha: float = 0.05, seed=None):
        captured_seeds.append(seed)
        return original_bootstrap_ci(values, n_boot=n_boot, alpha=alpha, seed=seed)

    monkeypatch.setattr(citation_pairs_module, "bootstrap_ci", _spy)

    pairs = [{"query_id": "q1", "query": "alpha", "relevant_paper_ids": ["d1"]}]
    retriever = FakeRetriever({"alpha": ["d1"]})

    CitationPairsBenchmark(pairs=pairs, ci_seed=42).run(retriever, RetrievalMode.hybrid, k=1)

    assert captured_seeds == [42, 42]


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
    # Coverage metrics: the lone source (p1) is cited by a claim, so source
    # coverage is 1/1; only 1 of 3 claims carries a valid citation.
    assert metrics["source_coverage"] == 1.0
    assert metrics["citation_completeness"] == 1 / 3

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


def test_synthesis_coverage_metrics_partial() -> None:
    # Two provided sources (p1, p2) but only p1 is cited; two claims but only
    # one carries a valid citation. Hand-computed: coverage 1/2, completeness 1/2.
    results = [
        SynthesisResult(
            answer="answer",
            sources=[SourceRef(paper_id="p1"), SourceRef(paper_id="p2")],
            source_map={"S1": "p1", "S2": "p2"},
            claims=[
                Claim(claim="cites p1", source_ids=["S1"], support_status="direct"),
                Claim(claim="uncited", source_ids=[], support_status="unsupported"),
            ],
        ),
    ]

    metrics = evaluate_synthesis(results)

    assert metrics["source_coverage"] == 0.5
    assert metrics["citation_completeness"] == 0.5


def test_synthesis_coverage_metrics_empty() -> None:
    metrics = evaluate_synthesis([])
    assert metrics["source_coverage"] == 0.0
    assert metrics["citation_completeness"] == 0.0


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
    benchmark_path = Path(__file__).resolve().parents[1] / "data/benchmarks/multihop_queries.json"
    records = load_multihop_queries(benchmark_path)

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


# --- WP3: corpus snapshots -------------------------------------------------


def test_corpus_snapshot_manifest_is_deterministic_and_order_independent() -> None:
    digest_a, count_a = compute_corpus_manifest(["p3", "p1", "p2"])
    digest_b, count_b = compute_corpus_manifest(["p1", "p2", "p3", "p3"])
    assert digest_a == digest_b
    assert count_a == count_b == 3
    # A different member set produces a different manifest.
    digest_c, _ = compute_corpus_manifest(["p1", "p2"])
    assert digest_c != digest_a


def test_corpus_snapshot_create_seal_and_immutability() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        snapshot = CorpusSnapshot(name="snap")
        snapshot.set_members(["p2", "p1"])
        session.add(snapshot)
        session.commit()

        expected_digest, expected_count = compute_corpus_manifest(["p1", "p2"])
        assert snapshot.member_ids == ["p1", "p2"]
        assert snapshot.member_count == expected_count
        assert snapshot.manifest_sha256 == expected_digest
        assert snapshot.sealed is False

        snapshot.seal()
        session.commit()
        assert snapshot.sealed is True
        assert snapshot.sealed_at is not None
        assert snapshot.manifest_sha256 == expected_digest

        with pytest.raises(SnapshotSealedError):
            snapshot.set_members(["p3"])
        with pytest.raises(SnapshotSealedError):
            snapshot.seal()


def test_create_corpus_snapshot_rejects_unknown_paper_ids() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(Paper(paper_id="p1", title="Known"))
        session.commit()
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    state = AppState(session_factory=factory)

    with pytest.raises(HTTPException) as exc_info:
        create_corpus_snapshot(
            CorpusSnapshotRequest(name="snap", paper_ids=["p1", "missing"]), state
        )
    assert exc_info.value.status_code == 422
    assert "missing" in exc_info.value.detail

    # Known paper_ids still succeed.
    snapshot = create_corpus_snapshot(CorpusSnapshotRequest(name="snap2", paper_ids=["p1"]), state)
    assert snapshot["member_count"] == 1


def test_evaluate_retrieval_rejects_unknown_corpus_snapshot_id() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    state = AppState(
        session_factory=factory,
        retriever=FakeRetriever({}),
        embedder=SimpleNamespace(model_name="fake"),
    )

    request = RetrievalEvalRequest(
        benchmark="citation_pairs", corpus_snapshot_id="missing-snapshot"
    )

    with pytest.raises(HTTPException) as exc_info:
        evaluate_retrieval(request, state)
    assert exc_info.value.status_code == 404


def test_evaluate_retrieval_threads_seed_into_benchmark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression test: the route recorded request.seed in config_hash/random_seed
    # but never passed it to the benchmark, so it never actually controlled the
    # bootstrap draws.
    import sciquery.api.routes.evaluate as evaluate_route

    captured: dict[str, object] = {}

    class RecordingBenchmark:
        def __init__(self, *, session: Session, ci_seed: int) -> None:
            del session
            captured["ci_seed"] = ci_seed

        def run(self, retriever: object, mode: object, k: int = 10) -> EvalResult:
            del retriever, k
            return EvalResult(
                benchmark_name="citation_pairs", retrieval_mode=str(mode), metrics={}, per_query={}
            )

    monkeypatch.setattr(evaluate_route, "CitationPairsBenchmark", RecordingBenchmark)

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    state = AppState(
        session_factory=factory,
        retriever=FakeRetriever({}),
        embedder=SimpleNamespace(model_name="fake"),
    )

    evaluate_retrieval(RetrievalEvalRequest(benchmark="citation_pairs", seed=77), state)

    assert captured["ci_seed"] == 77


# --- WP3: evaluation-run provenance ---------------------------------------


def test_save_run_populates_provenance_fields() -> None:
    result = EvalResult(
        benchmark_name="bench",
        retrieval_mode="hybrid",
        metrics={"ndcg_at_k": 0.5},
        per_query={},
    )
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        run = save_run(
            session,
            result,
            dataset_hash="dataset-abc",
            config_hash="config-xyz",
            random_seed=42,
            corpus_snapshot_id="snap-1",
        )
        session.commit()
        saved = session.scalar(select(EvaluationRun).where(EvaluationRun.run_id == run.run_id))

    assert saved is not None
    assert saved.dataset_hash == "dataset-abc"
    assert saved.config_hash == "config-xyz"
    assert saved.random_seed == 42
    assert saved.corpus_snapshot_id == "snap-1"
    # Code commit and hardware are auto-collected (git may be unavailable -> "unknown").
    assert isinstance(saved.code_commit, str) and saved.code_commit
    assert saved.hardware is not None
    assert "platform" in saved.hardware


# --- WP3: leakage masking --------------------------------------------------


def test_mask_leakage_strips_identity_signals() -> None:
    cited = Paper(
        paper_id="cited",
        title="Deep Residual Learning For Image Recognition",
        authors=["Kaiming He", "Xiangyu Zhang"],
        doi="10.1109/cvpr.2016.90",
        arxiv_id="1512.03385",
        year=2016,
        venue="Computer Vision and Pattern Recognition",
        external_ids={"semantic_scholar": "S2-12345"},
    )
    query = (
        "As shown in Deep Residual Learning For Image Recognition by Zhang et al. "
        "[12] (arXiv:1512.03385, doi:10.1109/cvpr.2016.90, S2-12345), the 2016 "
        "Computer Vision and Pattern Recognition paper says residual connections "
        "improve gradient flow in very deep networks."
    )
    masked = mask_leakage(query, cited)
    lowered = masked.lower()
    tokens = re.findall(r"[a-z]+", lowered)
    assert "deep residual learning for image recognition" not in lowered
    assert "1512.03385" not in lowered
    assert "10.1109/cvpr.2016.90" not in masked
    assert "[12]" not in masked
    assert "s2-12345" not in lowered
    assert "2016" not in lowered
    assert "computer vision and pattern recognition" not in lowered
    assert "zhang" not in tokens  # author surname stripped
    assert "residual connections" in lowered
    assert "gradient flow" in lowered


def test_generate_citation_pairs_rejects_leaky_context() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all(
            [
                Paper(paper_id="p1", title="Citing", abstract="a"),
                Paper(
                    paper_id="cited",
                    title="Attention Is All You Need",
                    abstract="target",
                ),
                # Leaky: after masking the title only trivial tokens remain.
                Citation(
                    citation_id="leaky",
                    citing_paper_id="p1",
                    cited_paper_id="cited",
                    context_sentence="See Attention Is All You Need.",
                ),
                # Clean: substantive context survives masking.
                Citation(
                    citation_id="clean",
                    citing_paper_id="p1",
                    cited_paper_id="cited",
                    context_sentence=(
                        "Transformer encoders replace recurrence with self-attention "
                        "over token sequences."
                    ),
                ),
            ]
        )
        session.commit()

        masked_pairs = generate_citation_pairs(session, mask=True)
        ids = {pair["query_id"] for pair in masked_pairs}
        assert ids == {"clean"}
        assert "attention is all you need" not in masked_pairs[0]["query"].lower()

        unmasked_ids = {pair["query_id"] for pair in generate_citation_pairs(session, mask=False)}
        assert unmasked_ids == {"leaky", "clean"}


def test_generate_citation_pairs_backfills_after_rejection_and_logs_shrinkage(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Regression test: an SQL-level LIMIT applied before mask-based rejection
    # would silently shrink the sample instead of backfilling from later rows.
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(Paper(paper_id="p1", title="Citing", abstract="a"))
        session.add(Paper(paper_id="cited", title="Attention Is All You Need", abstract="t"))
        for index in range(3):
            session.add(
                Citation(
                    citation_id=f"c0{index}-leaky",
                    citing_paper_id="p1",
                    cited_paper_id="cited",
                    context_sentence="See Attention Is All You Need.",
                )
            )
        for index in range(2):
            session.add(
                Citation(
                    citation_id=f"c1{index}-clean",
                    citing_paper_id="p1",
                    cited_paper_id="cited",
                    context_sentence=(
                        "Transformer encoders replace recurrence with self-attention "
                        f"over token sequences variant {index}."
                    ),
                )
            )
        session.commit()

        with caplog.at_level("INFO", logger="sciquery.evaluation.citation_pairs"):
            pairs = generate_citation_pairs(session, max_pairs=2)

    # The first three (leaky) citations are rejected but the two clean ones
    # further down the ordering backfill the sample up to max_pairs.
    assert {pair["query_id"] for pair in pairs} == {"c10-clean", "c11-clean"}
    assert "rejected 3 of 5" in caplog.text


# --- WP3: MAP and permutation test ----------------------------------------


def test_average_precision_hand_computed() -> None:
    qrels = {"d1": 1, "d2": 1, "d3": 0}
    ranked = ["d1", "d3", "d2"]
    # hits at rank 1 (1/1) and rank 3 (2/3), normalized by min(2 relevant, k=3).
    assert average_precision_at_k(ranked, qrels, 3) == pytest.approx((1.0 + 2 / 3) / 2)
    # A perfect ranking scores 1.0.
    assert average_precision_at_k(["d1", "d2", "d3"], qrels, 3) == pytest.approx(1.0)
    assert mean_average_precision([ranked, ["d1", "d2"]], [qrels, qrels], 3) == pytest.approx(
        (((1.0 + 2 / 3) / 2) + 1.0) / 2
    )


def test_permutation_test_sanity_and_determinism() -> None:
    # Identical samples -> no difference -> p == 1.
    assert paired_permutation_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == (0.0, 1.0)
    # Consistently shifted samples -> exact two-sided test yields the smallest p
    # (both the all-positive and all-negative sign flips clear the observed mean).
    stat, p_value = paired_permutation_test([5, 6, 7, 8, 9, 10], [1, 1, 1, 1, 1, 1])
    assert stat == pytest.approx(6.5)
    assert p_value == pytest.approx(2 / 64)
    assert p_value < 0.05
    # Monte Carlo path (n > exact threshold) is deterministic under a fixed seed.
    left = [float(i) for i in range(25)]
    right = [value + 0.3 for value in left]
    first = paired_permutation_test(left, right, seed=7)
    second = paired_permutation_test(left, right, seed=7)
    assert first == second


# --- WP3: HTML report export -----------------------------------------------


def test_html_report_contains_expected_sections(tmp_path: Path) -> None:
    result = EvalResult(
        benchmark_name="bench",
        retrieval_mode="hybrid",
        metrics={"ndcg_at_k": 0.75, "mrr": 1.0},
        per_query={},
    )
    html_text = render_html({"run": result}, provenance={"commit": "abc123", "seed": 42})
    assert "<title>Evaluation Report</title>" in html_text
    assert "<h1>Evaluation Report</h1>" in html_text
    assert "<h2>Metrics</h2>" in html_text
    assert "<h2>Provenance</h2>" in html_text
    assert "ndcg_at_k" in html_text
    assert "abc123" in html_text
    # Self-contained: no external asset references.
    assert "http://" not in html_text and "https://" not in html_text

    out = tmp_path / "report.html"
    export_html({"run": result}, out)
    assert "<h2>Metrics</h2>" in out.read_text(encoding="utf-8")


# --- metrics.py: k<=0 and no-relevant-docs guards --------------------------


def test_ranked_metrics_reject_non_positive_k() -> None:
    qrels = {"d1": 1}
    assert precision_at_k(["d1"], qrels, 0) == 0.0
    assert recall_at_k(["d1"], qrels, -1) == 0.0
    assert ndcg_at_k(["d1"], qrels, 0) == 0.0
    assert average_precision_at_k(["d1"], qrels, 0) == 0.0


def test_precision_at_k_empty_ranked_list_with_positive_k() -> None:
    assert precision_at_k([], {"d1": 1}, 2) == 0.0


def test_metrics_with_no_judged_relevant_docs() -> None:
    qrels = {"d1": 0, "d2": 0}
    assert recall_at_k(["d1"], qrels, 2) == 0.0
    assert ndcg_at_k(["d1"], qrels, 2) == 0.0
    assert average_precision_at_k(["d1"], qrels, 2) == 0.0


def test_mean_average_precision_empty_rankings_returns_zero() -> None:
    assert mean_average_precision([], [], 5) == 0.0


# --- metrics.py: paired_t_test edge cases and error paths -------------------


def test_paired_t_test_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        paired_t_test([1.0, 2.0], [1.0])


def test_paired_t_test_rejects_empty_samples() -> None:
    with pytest.raises(ValueError, match="not be empty"):
        paired_t_test([], [])


def test_paired_t_test_single_pair_returns_signed_infinite_statistic() -> None:
    assert paired_t_test([5.0], [1.0]) == (math.inf, 0.0)
    assert paired_t_test([1.0], [5.0]) == (-math.inf, 0.0)


def test_paired_t_test_zero_stdev_nonzero_mean_returns_signed_infinite_statistic() -> None:
    # Every pairwise difference is identically 1.0: stdev is 0 but the mean is not,
    # so the test must report a maximally significant (infinite) statistic rather
    # than dividing by zero.
    assert paired_t_test([2.0, 3.0, 4.0], [1.0, 2.0, 3.0]) == (math.inf, 0.0)


def test_paired_t_test_zero_observed_statistic_yields_p_value_one() -> None:
    # Diffs are [-2, -1, 0, 1, 2]: mean is exactly zero (t_stat == 0) but the
    # samples are not identical, exercising the incomplete-beta boundary at x == 1.
    assert paired_t_test([1.0, 2.0, 3.0, 4.0, 5.0], [3.0, 3.0, 3.0, 3.0, 3.0]) == (0.0, 1.0)


def test_paired_t_test_weak_effect_small_sample_takes_incomplete_beta_else_branch() -> None:
    # A small, noisy but nonzero difference with n=5 lands the incomplete-beta
    # argument above its branch threshold (the strong-effect test above lands
    # below it), exercising the incomplete-beta's other return path.
    a = [1.02, 0.98, 1.05, 0.97, 1.01]
    b = [1.0, 1.0, 1.0, 1.0, 1.0]
    t_stat, p_value = paired_t_test(a, b)
    assert t_stat == pytest.approx(0.4180398085749707)
    assert p_value == pytest.approx(0.6973848372768224)


def test_paired_t_test_uses_normal_approximation_for_large_samples() -> None:
    a = [30.0 + (0.1 if i % 2 == 0 else -0.1) for i in range(30)]
    b = [0.0] * 30
    t_stat, p_value = paired_t_test(a, b)
    assert t_stat > 0
    assert 0.0 <= p_value <= 1.0
    assert p_value < 0.01
    # Deterministic: no randomness involved in the closed-form computation.
    assert paired_t_test(a, b) == (t_stat, p_value)


# --- metrics.py: paired_permutation_test error paths and Monte Carlo path ---


def test_paired_permutation_test_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        paired_permutation_test([1.0, 2.0], [1.0])


def test_paired_permutation_test_rejects_empty_samples() -> None:
    with pytest.raises(ValueError, match="not be empty"):
        paired_permutation_test([], [])


def test_paired_permutation_test_monte_carlo_path_counts_extreme_permutations() -> None:
    # 19 pairs (above the exact-enumeration threshold of 18) with unit-magnitude
    # diffs: since 19 is odd, every random sign-flip sum is an odd integer, so its
    # magnitude is always >= 1 -- always at least as extreme as the observed
    # statistic. This deterministically exercises the Monte Carlo "count" branch
    # rather than leaving it structurally unreachable.
    a = ([1.0, -1.0] * 9) + [1.0]
    b = [0.0] * 19
    assert len(a) == 19

    stat, p_value = paired_permutation_test(a, b, seed=7)

    assert stat == pytest.approx(1 / 19)
    assert p_value == pytest.approx(1.0)
    assert paired_permutation_test(a, b, seed=7) == (stat, p_value)


# --- citation_quality.py: normalization, gold loader validation, PRF edges --


def test_norm_joins_list_valued_fields() -> None:
    gold = [
        {
            "citing_paper_id": "a",
            "cited_paper_id": "b",
            "author": ["Ada", "Bob"],
        }
    ]
    predicted = [
        {
            "citing_paper_id": "a",
            "cited_paper_id": "b",
            "author": ["Ada", "Bob"],
        }
    ]
    result = evaluate_citation_extraction(predicted, gold)
    assert result["field_accuracy"]["author"] == 1.0


def test_bootstrap_ci_empty_values_returns_zero_interval() -> None:
    assert bootstrap_ci([]) == (0.0, 0.0)


def test_field_precision_recall_f1_counts_predicted_only_field_as_false_positive() -> None:
    # Matched edge, but "venue" is present only on the predicted side: this must
    # count as a false positive without also counting a false negative.
    gold = [{"citing_paper_id": "a", "cited_paper_id": "b", "title": "Same Title"}]
    predicted = [
        {
            "citing_paper_id": "a",
            "cited_paper_id": "b",
            "title": "Same Title",
            "venue": "NeurIPS",
        }
    ]
    result = evaluate_citation_extraction(predicted, gold)
    assert result["field_precision_recall_f1"]["venue"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"not": "papers"}, "must be a list or an object with a 'papers' list"),
        (["not-a-dict"], "must be an object"),
        ([{"references": []}], "must include paper_id or pdf_path"),
        ([{"paper_id": "p1", "references": "nope"}], "must include a references list"),
        (
            [{"paper_id": "p1", "references": ["not-a-dict"]}],
            "must be an object",
        ),
        (
            [{"paper_id": "p1", "references": [{"author": "a"}]}],
            "missing keys",
        ),
    ],
)
def test_load_citation_gold_validation_errors(tmp_path: Path, payload: object, match: str) -> None:
    gold_path = tmp_path / "gold.json"
    gold_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_citation_gold(gold_path)


# --- report.py: plain-mapping results, git failure fallback, row shapes ----


def test_save_run_accepts_plain_mapping_result() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        run = save_run(
            session,
            {"benchmark_name": "b1", "retrieval_mode": "hybrid", "metrics": {"ndcg_at_k": 0.5}},
        )
        session.commit()
        saved = session.scalar(select(EvaluationRun).where(EvaluationRun.run_id == run.run_id))
    assert saved is not None
    assert saved.benchmark_name == "b1"
    assert saved.metrics == {"ndcg_at_k": 0.5}


def test_git_provenance_falls_back_when_git_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sciquery.evaluation.report as report_module

    def _raise(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git not installed")

    monkeypatch.setattr(report_module.subprocess, "run", _raise)
    assert report_module.git_provenance() == ("unknown", False)
    assert git_provenance() == ("unknown", False)


def test_render_report_handles_plain_mapping_and_bare_metrics_rows() -> None:
    results = {
        "mapping_with_metrics": {
            "benchmark_name": "b1",
            "retrieval_mode": "hybrid",
            "metrics": {"ndcg_at_k": 0.5},
        },
        "bare_metrics_dict": {"ndcg_at_k": 0.9},
    }
    markdown = render_report(results)
    assert "mapping_with_metrics" in markdown
    assert "bare_metrics_dict" in markdown
    assert "0.5000" in markdown
    assert "0.9000" in markdown


# --- load_test.py: input validation, empty-queries edge case, RSS fallbacks


def test_run_load_test_rejects_non_positive_concurrency() -> None:
    with pytest.raises(ValueError, match="concurrency must be positive"):
        run_load_test(lambda query: query, ["a"], concurrency=0)


def test_run_load_test_empty_queries_returns_zeroed_summary() -> None:
    result = run_load_test(lambda query: query, [], concurrency=2, clock=FakeClock())
    assert result["requests"] == 0
    assert result["failures"] == 0
    assert result["failure_rate"] == 0.0
    assert result["p50_latency"] == 0.0
    assert result["p95_latency"] == 0.0
    assert result["p99_latency"] == 0.0
    assert result["throughput_qps"] == 0.0


def test_rss_mb_falls_back_to_peak_rss_when_psutil_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sciquery.evaluation.load_test as load_test_module

    monkeypatch.setattr(load_test_module, "psutil", None)
    assert load_test_module._rss_mb() == load_test_module._peak_rss_mb()


def test_rss_mb_uses_psutil_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    import sciquery.evaluation.load_test as load_test_module

    class FakeMemInfo:
        rss = 2 * 1024 * 1024

    class FakeProcess:
        def memory_info(self) -> FakeMemInfo:
            return FakeMemInfo()

    class FakePsutil:
        @staticmethod
        def Process() -> FakeProcess:
            return FakeProcess()

    monkeypatch.setattr(load_test_module, "psutil", FakePsutil())
    assert load_test_module._rss_mb() == pytest.approx(2.0)


def test_peak_rss_mb_non_darwin_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    import sciquery.evaluation.load_test as load_test_module

    monkeypatch.setattr(load_test_module, "platform", "darwin")
    darwin = load_test_module._peak_rss_mb()
    monkeypatch.setattr(load_test_module, "platform", "linux")
    linux = load_test_module._peak_rss_mb()
    assert linux == pytest.approx(darwin * 1024, rel=1e-3)


# --- context_relevance.py: empty input and zero-vector cosine guard --------


class ZeroVectorEmbedder(BaseEmbedder):
    model_name = "zero"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.zeros((len(texts), 2), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.zeros(2, dtype=np.float32)


def test_evaluate_context_relevance_empty_records_returns_zeroed_result() -> None:
    result = evaluate_context_relevance([], VectorEmbedder())
    assert result == {
        "mean_context_relevance": 0.0,
        "context_relevance_ci95": (0.0, 0.0),
        "per_pair": [],
        "num_pairs": 0,
    }


def test_evaluate_context_relevance_records_missing_fields_are_dropped() -> None:
    result = evaluate_context_relevance(
        [{"context_sentence": "", "cited_abstract": "abstract"}], VectorEmbedder()
    )
    assert result["num_pairs"] == 0


def test_evaluate_context_relevance_zero_vectors_score_as_zero_similarity() -> None:
    result = evaluate_context_relevance(
        [{"context_sentence": "topic", "cited_abstract": "topic"}],
        ZeroVectorEmbedder(),
        n_boot=5,
        seed=1,
    )
    assert result["mean_context_relevance"] == 0.0
    per_pair = result["per_pair"]
    assert isinstance(per_pair, list)
    assert per_pair[0]["similarity"] == 0.0


# --- citation_pairs.py: masking edge cases and generation guards -----------


def test_mask_leakage_skips_authors_with_no_extractable_tokens() -> None:
    cited = SimpleNamespace(doi=None, arxiv_id=None, title="", authors=["", "  ", "Kim"])
    masked = mask_leakage("Kim et al. show deep learning models improve retrieval accuracy.", cited)
    assert "kim" not in masked.lower()
    assert "deep learning models improve retrieval accuracy" in masked.lower()


def test_generate_citation_pairs_safety_net_catches_title_surviving_whitespace_mismatch() -> None:
    # The title in the citation context has an irregular double space, so the
    # exact-match regex substitution in mask_leakage cannot strip it -- but the
    # final whitespace collapse still leaves the literal title recognizable, and
    # the leaky/short safety-net check must still reject the pair.
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all(
            [
                Paper(paper_id="p1", title="Citing", abstract="a"),
                Paper(paper_id="cited", title="Attention Is All You Need", abstract="t"),
                Citation(
                    citation_id="c1",
                    citing_paper_id="p1",
                    cited_paper_id="cited",
                    context_sentence=("See Attention  Is All You Need for gradient flow analysis."),
                ),
            ]
        )
        session.commit()
        pairs = generate_citation_pairs(session, mask=True)
    assert pairs == []


def test_extract_key_phrases_empty_input_returns_empty_list() -> None:
    assert extract_key_phrases("") == []
    assert extract_key_phrases("substantive words here", max_phrases=0) == []


def test_generate_citation_pairs_returns_the_first_max_pairs() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(Paper(paper_id="p1", title="Citing", abstract="a"))
        session.add(Paper(paper_id="cited", title="Target", abstract="t"))
        for index in range(3):
            session.add(
                Citation(
                    citation_id=f"c{index}",
                    citing_paper_id="p1",
                    cited_paper_id="cited",
                    context_sentence=f"Distinct substantive context about methods variant {index}.",
                )
            )
        session.commit()
        pairs = generate_citation_pairs(session, max_pairs=2, mask=False)
    assert {pair["query_id"] for pair in pairs} == {"c0", "c1"}


def test_generate_citation_pairs_rejects_when_context_and_abstract_both_empty() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(Paper(paper_id="p1", title="Citing", abstract=""))
        session.add(Paper(paper_id="cited", title="Target", abstract="t"))
        session.add(
            Citation(
                citation_id="c1",
                citing_paper_id="p1",
                cited_paper_id="cited",
                context_sentence=None,
            )
        )
        session.commit()
        pairs = generate_citation_pairs(session, mask=False)
    assert pairs == []


def test_is_introduction_treats_missing_or_blank_section_as_not_introduction() -> None:
    from sciquery.evaluation.citation_pairs import _is_introduction

    assert _is_introduction(None) is False
    assert _is_introduction("") is False
    assert _is_introduction("Intro") is True
    assert _is_introduction("INTRODUCTION") is True


def test_citation_pairs_benchmark_requires_pairs_or_session() -> None:
    with pytest.raises(ValueError, match="pairs or session is required"):
        CitationPairsBenchmark()


# --- synthesis_eval.py: fleiss_kappa edge cases -----------------------------


def test_fleiss_kappa_empty_matrix_returns_zero() -> None:
    assert fleiss_kappa([]) == 0.0


def test_fleiss_kappa_single_rater_returns_zero() -> None:
    assert fleiss_kappa([[1, 0, 0]]) == 0.0


def test_fleiss_kappa_rejects_inconsistent_rater_counts() -> None:
    with pytest.raises(ValueError, match="same number of ratings"):
        fleiss_kappa([[2, 0, 0], [1, 0, 0]])


def test_fleiss_kappa_perfect_one_hot_agreement_returns_one() -> None:
    # Every subject's ratings concentrate entirely on the same single category,
    # so p_e == 1.0 and the kappa formula's own denominator vanishes; the
    # special case must return 1.0 instead of dividing by zero.
    assert fleiss_kappa([[5, 0, 0], [5, 0, 0], [5, 0, 0]]) == 1.0


# --- ablation.py: baseline fallback when hybrid mode is absent -------------


def test_run_ablation_falls_back_to_first_mode_as_baseline_without_hybrid() -> None:
    result = run_ablation(
        FakeRetriever({}),
        FixedBenchmark(),
        [RetrievalMode.ablation_no_graph, RetrievalMode.ablation_no_reranker],
        k=10,
    )
    assert set(result["comparison"]) == {"ablation_no_graph", "ablation_no_reranker"}
    # The first mode in the list becomes the implicit baseline, so its own
    # delta against itself is zero.
    assert result["comparison"]["ablation_no_graph"]["deltas_vs_hybrid"]["ndcg_at_k"] == 0.0


# --- self_consistency.py: LLM provider failure falls back to heuristic -----


class RaisingLLMProvider(BaseLLMProvider):
    def complete(self, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
        del system, prompt, max_tokens, temperature
        raise RuntimeError("provider unavailable")


def test_generate_self_consistency_query_falls_back_when_provider_raises() -> None:
    abstract = "Neural retrieval search methods for scientific literature."
    query = generate_self_consistency_query(
        {"abstract": abstract}, llm_provider=RaisingLLMProvider()
    )
    assert query == fallback_query_from_abstract(abstract)


def test_run_self_consistency_subsamples_when_candidates_exceed_sample_size() -> None:
    papers = [
        {"paper_id": f"p{i}", "title": f"T{i}", "abstract": f"Neural retrieval search variant {i}."}
        for i in range(5)
    ]
    result = run_self_consistency(papers, FakeRetriever({}), sample_size=2, seed=1, k=2)
    assert result["metrics"]["num_queries"] == 2
    assert len(result["per_query"]) == 2
    # Sampling is deterministic given a fixed seed.
    repeat = run_self_consistency(papers, FakeRetriever({}), sample_size=2, seed=1, k=2)
    assert set(result["per_query"]) == set(repeat["per_query"])


# --- beir_benchmark.py: generic missing-dataset message --------------------


def test_resolve_beir_dataset_generic_message_for_unregistered_path(tmp_path: Path) -> None:
    from sciquery.evaluation.beir_benchmark import resolve_beir_dataset as _resolve

    missing = tmp_path / "totally-unknown-dataset"
    with pytest.raises(FileNotFoundError, match="BEIR dataset directory is missing"):
        _resolve(missing)


def test_beir_id_mapper_only_maps_papers_with_a_beir_id() -> None:
    from sciquery.evaluation.beir_benchmark import beir_id_mapper

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all(
            [
                Paper(paper_id="p1", title="Has beir id", external_ids={"beir_id": "d1"}),
                Paper(paper_id="p2", title="No external ids"),
                Paper(
                    paper_id="p3",
                    title="External ids without beir_id",
                    external_ids={"doi": "x"},
                ),
            ]
        )
        session.commit()
    factory = sessionmaker(bind=engine, expire_on_commit=False)

    mapper = beir_id_mapper(factory)

    assert mapper("p1") == "d1"
    assert mapper("p2") is None
    assert mapper("p3") is None
