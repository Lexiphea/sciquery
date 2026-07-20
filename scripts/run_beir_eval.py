from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import func, select

from sciquery.api.container import AppState
from sciquery.config import Settings
from sciquery.db import init_db
from sciquery.embedding import EmbeddingRegistry
from sciquery.evaluation import BeirBenchmark, config_hash, export_html, render_report, save_run
from sciquery.evaluation.beir_benchmark import beir_id_mapper, resolve_beir_dataset
from sciquery.index import Bm25Index, TfidfKeywordIndex
from sciquery.ingestion import load_corpus, upsert_paper
from sciquery.models import Paper, compute_corpus_manifest
from sciquery.retrieval import RetrievalMode

_DENSE_MODES = {
    RetrievalMode.semantic_only,
    RetrievalMode.citation_only,
    RetrievalMode.graph_expanded,
    RetrievalMode.hybrid,
    RetrievalMode.ablation_no_graph,
    RetrievalMode.ablation_no_reranker,
}
_BM25_MODES = {
    RetrievalMode.baseline_bm25,
    RetrievalMode.hybrid,
    RetrievalMode.ablation_no_graph,
    RetrievalMode.ablation_no_reranker,
}
_EMBED_PROGRESS_CHUNK = 4096


def _status(message: str) -> None:
    print(message, flush=True)


def _embed_with_progress(embedder: Any, texts: list[str], label: str) -> np.ndarray:
    total = len(texts)
    vectors: np.ndarray | None = None
    for start in range(0, total, _EMBED_PROGRESS_CHUNK):
        end = min(start + _EMBED_PROGRESS_CHUNK, total)
        chunk = embedder.embed_texts(texts[start:end])
        if vectors is None:
            vectors = np.empty((total, chunk.shape[1]), dtype=chunk.dtype)
        vectors[start:end] = chunk
        _status(f"[prepare] {label}: {end:,}/{total:,} documents")
    if vectors is None:
        return embedder.embed_texts([])
    return vectors


def ingest_beir_corpus(
    state: AppState, dataset_dir: Path, modes: list[RetrievalMode] | None = None
) -> dict[str, str]:
    mapping: dict[str, str] = {}
    _status("[prepare] Ingesting corpus into SQLite...")
    with state.session_factory() as session:
        for position, metadata in enumerate(load_corpus(dataset_dir), start=1):
            paper = upsert_paper(session, metadata)
            beir_id = metadata.external_ids.get("beir_id")
            if beir_id:
                mapping[paper.paper_id] = beir_id
            if position % 10_000 == 0:
                _status(f"[prepare] Ingested {position:,} documents")
        session.commit()
    _status(f"[prepare] Ingested {len(mapping):,} documents")
    _rebuild_indexes(state, modes or list(RetrievalMode))
    return mapping


def _rebuild_indexes(state: AppState, modes: list[RetrievalMode]) -> None:
    _status("[prepare] Loading papers for indexing...")
    with state.session_factory() as session:
        papers = session.scalars(select(Paper).order_by(Paper.paper_id)).all()
    paper_ids = [paper.paper_id for paper in papers]
    texts = [f"{paper.title or ''} {paper.abstract or ''}".strip() for paper in papers]

    selected = set(modes)
    if selected & _BM25_MODES:
        _status("[prepare] Building BM25 index...")
        bm25 = Bm25Index()
        bm25.build(paper_ids, texts)
        bm25.save(Path(state.settings.index_dir) / "bm25")
        state.set_bm25(bm25)

    if RetrievalMode.baseline_tfidf in selected:
        _status("[prepare] Building TF-IDF index...")
        tfidf = TfidfKeywordIndex()
        tfidf.build(paper_ids, texts)
        tfidf.save(Path(state.settings.index_dir) / "tfidf")
        state.set_tfidf(tfidf)

    if paper_ids and selected & _DENSE_MODES:
        vectors = _embed_with_progress(state.embedder, texts, "SPECTER embeddings")
        state.index_manager.rebuild("papers", paper_ids, vectors)
        state.index_manager.save_all(Path(state.settings.index_dir))
        EmbeddingRegistry(state.settings.index_dir).set_entry(
            "papers",
            getattr(state.embedder, "model_name", state.settings.paper_embedding_model),
            int(vectors.shape[1]),
            count=len(paper_ids),
        )
    if paper_ids and RetrievalMode.baseline_dense_general in selected:
        general_vectors = _embed_with_progress(state.general_embedder, texts, "MiniLM embeddings")
        state.index_manager.rebuild("general_papers", paper_ids, general_vectors)
        state.index_manager.save_all(Path(state.settings.index_dir))
        EmbeddingRegistry(state.settings.index_dir).set_entry(
            "general_papers",
            getattr(
                state.general_embedder,
                "model_name",
                state.settings.general_embedding_model,
            ),
            int(general_vectors.shape[1]),
            count=len(paper_ids),
        )
    state.refresh_retrieval()
    _status("[prepare] Indexes ready")


def build_isolated_settings(
    name: str,
    *,
    dataset_dir: Path | None = None,
    workdir: Path | None = None,
    reuse: bool = False,
) -> Settings:
    dataset_dir = dataset_dir or resolve_beir_dataset(name)
    workdir = workdir or (dataset_dir / "workdir")
    data_dir = workdir / "data"
    index_dir = workdir / "index"
    db_dir = workdir / "db"
    db_path = db_dir / "sciquery.db"

    _ensure_empty_or_reusable(index_dir, "index directory", reuse=reuse)
    _ensure_empty_or_reusable(db_dir, "database directory", reuse=reuse)

    data_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)
    db_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        data_dir=str(data_dir),
        index_dir=str(index_dir),
        db_url=f"sqlite:///{db_path}",
    )


def _ensure_empty_or_reusable(path: Path, label: str, *, reuse: bool) -> None:
    if reuse or not path.exists() or not any(path.iterdir()):
        return
    msg = (
        f"Refusing to run BEIR evaluation with non-empty {label} at {path}. "
        "Pass --reuse to reuse it or remove the directory."
    )
    raise RuntimeError(msg)


def _stored_beir_mapping(state: AppState) -> dict[str, str]:
    with state.session_factory() as session:
        rows = session.execute(select(Paper.paper_id, Paper.external_ids)).all()
        paper_count = session.scalar(select(func.count()).select_from(Paper)) or 0
    mapping = {
        paper_id: beir_id
        for paper_id, external_ids in rows
        if external_ids and (beir_id := external_ids.get("beir_id"))
    }
    if paper_count and not mapping:
        raise RuntimeError("The reusable BEIR database contains no BEIR document IDs")
    if len(set(mapping.values())) != len(mapping):
        msg = (
            "The reusable BEIR database contains duplicate documents from earlier runs. "
            "Remove its workdir or choose a new --workdir before retrying."
        )
        raise RuntimeError(msg)
    return mapping


def _indexes_ready(state: AppState, modes: list[RetrievalMode], expected_ids: set[str]) -> bool:
    selected = set(modes)
    if selected & _DENSE_MODES:
        papers = state.index_manager.namespaces["papers"]
        if set(papers.entity_to_int) != expected_ids:
            return False
    if RetrievalMode.baseline_dense_general in selected:
        general_papers = state.index_manager.namespaces["general_papers"]
        if set(general_papers.entity_to_int) != expected_ids:
            return False
    if selected & _BM25_MODES:
        if state.bm25 is None or set(state.bm25.doc_ids) != expected_ids:
            return False
    if RetrievalMode.baseline_tfidf in selected:
        if state.tfidf is None or set(state.tfidf.doc_ids) != expected_ids:
            return False
    return True


def run_beir_evals(
    name: str,
    modes: list[RetrievalMode],
    k: int,
    reports_dir: Path,
    *,
    reuse: bool = False,
    workdir: Path | None = None,
    seed: int = 42,
) -> list[Path]:
    if not modes:
        raise ValueError("at least one retrieval mode is required")

    dataset_dir = resolve_beir_dataset(name)
    settings = build_isolated_settings(name, dataset_dir=dataset_dir, workdir=workdir, reuse=reuse)
    engine = init_db(settings)
    state = AppState(settings=settings, engine=engine)
    mapping = _stored_beir_mapping(state) if reuse else {}
    if mapping:
        _status(f"[prepare] Found {len(mapping):,} cached documents")
        dataset_ids = {
            beir_id
            for metadata in load_corpus(dataset_dir)
            if (beir_id := metadata.external_ids.get("beir_id"))
        }
        if set(mapping.values()) != dataset_ids:
            msg = "The reusable BEIR database does not match the requested dataset"
            raise RuntimeError(msg)
        if not _indexes_ready(state, modes, set(mapping)):
            _status("[prepare] Cached indexes are incomplete; rebuilding them")
            _rebuild_indexes(state, modes)
        else:
            _status("[prepare] Reusing cached indexes")
    else:
        mapping = ingest_beir_corpus(state, dataset_dir, modes)

    dataset_hash, _ = compute_corpus_manifest(list(mapping.values()))
    benchmark = BeirBenchmark(
        dataset_dir, id_mapper=beir_id_mapper(state.session_factory), ci_seed=seed
    )
    reports_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = reports_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_paths: list[Path] = []
    for position, mode in enumerate(modes, start=1):
        _status(f"[eval {position}/{len(modes)}] Running {mode}...")
        result = benchmark.run(state.retriever, mode=mode, k=k)
        with state.session_factory() as session:
            save_run(
                session,
                result,
                embedding_model=getattr(state.embedder, "model_name", None),
                dataset_hash=dataset_hash,
                config_hash=config_hash({"name": name, "mode": str(mode), "k": k, "seed": seed}),
                random_seed=seed,
            )
            session.commit()
        result_name = f"beir_{name}_{mode}"
        output_path = reports_dir / f"{result_name}.md"
        output_path.write_text(render_report({str(mode): result}) + "\n", encoding="utf-8")
        export_html({str(mode): result}, reports_dir / f"{result_name}.html")
        (raw_dir / f"{result_name}.json").write_text(
            result.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        output_paths.append(output_path)
        _status(f"[eval {position}/{len(modes)}] Wrote {output_path}")
    return output_paths


def run_beir_eval(
    name: str,
    mode: RetrievalMode,
    k: int,
    reports_dir: Path,
    *,
    reuse: bool = False,
    workdir: Path | None = None,
    seed: int = 42,
) -> Path:
    return run_beir_evals(
        name,
        [mode],
        k,
        reports_dir,
        reuse=reuse,
        workdir=workdir,
        seed=seed,
    )[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a BEIR retrieval benchmark.")
    parser.add_argument("name", choices=["scifact", "trec-covid"])
    parser.add_argument(
        "--mode",
        dest="modes",
        action="append",
        choices=[mode.value for mode in RetrievalMode],
        help="Retrieval mode to evaluate; repeat to evaluate several modes after one index build.",
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument(
        "--reports-dir",
        default="evals",
        help="Output directory for readable reports (raw JSON is saved under <dir>/raw).",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="Scratch directory for isolated BEIR data, index, and SQLite files.",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Reuse a non-empty BEIR workdir instead of failing fast.",
    )
    args = parser.parse_args()
    modes = [RetrievalMode(mode) for mode in args.modes or [RetrievalMode.hybrid.value]]
    try:
        paths = run_beir_evals(
            args.name,
            modes,
            args.k,
            Path(args.reports_dir),
            reuse=args.reuse,
            workdir=args.workdir,
        )
    except RuntimeError as exc:
        parser.error(str(exc))
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
