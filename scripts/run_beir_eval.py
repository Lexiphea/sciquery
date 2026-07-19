from __future__ import annotations

import argparse
from pathlib import Path

from sqlalchemy import select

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


def ingest_beir_corpus(state: AppState, dataset_dir: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with state.session_factory() as session:
        for metadata in load_corpus(dataset_dir):
            paper = upsert_paper(session, metadata)
            beir_id = metadata.external_ids.get("beir_id")
            if beir_id:
                mapping[paper.paper_id] = beir_id
        session.commit()
    _rebuild_indexes(state)
    return mapping


def _rebuild_indexes(state: AppState) -> None:
    with state.session_factory() as session:
        papers = session.scalars(select(Paper).order_by(Paper.paper_id)).all()
    paper_ids = [paper.paper_id for paper in papers]
    texts = [f"{paper.title or ''} {paper.abstract or ''}".strip() for paper in papers]

    bm25 = Bm25Index()
    bm25.build(paper_ids, texts)
    bm25.save(Path(state.settings.index_dir) / "bm25")
    state.set_bm25(bm25)

    tfidf = TfidfKeywordIndex()
    tfidf.build(paper_ids, texts)
    tfidf.save(Path(state.settings.index_dir) / "tfidf")
    state.set_tfidf(tfidf)

    if paper_ids:
        vectors = state.embedder.embed_texts(texts)
        state.index_manager.rebuild("papers", paper_ids, vectors)
        state.index_manager.save_all(Path(state.settings.index_dir))
        EmbeddingRegistry(state.settings.index_dir).set_entry(
            "papers",
            getattr(state.embedder, "model_name", state.settings.paper_embedding_model),
            int(vectors.shape[1]),
            count=len(paper_ids),
        )
    if state.settings.enable_general_baseline_index and paper_ids:
        general_vectors = state.general_embedder.embed_texts(texts)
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
    dataset_dir = resolve_beir_dataset(name)
    settings = build_isolated_settings(name, dataset_dir=dataset_dir, workdir=workdir, reuse=reuse)
    engine = init_db(settings)
    state = AppState(settings=settings, engine=engine)
    mapping = ingest_beir_corpus(state, dataset_dir)
    dataset_hash, _ = compute_corpus_manifest(mapping.values())
    benchmark = BeirBenchmark(
        dataset_dir, id_mapper=beir_id_mapper(state.session_factory), ci_seed=seed
    )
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
    reports_dir.mkdir(parents=True, exist_ok=True)
    output_path = reports_dir / f"beir_{name}_{mode}.md"
    output_path.write_text(render_report({str(mode): result}), encoding="utf-8")
    export_html({str(mode): result}, reports_dir / f"beir_{name}_{mode}.html")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a BEIR retrieval benchmark.")
    parser.add_argument("name", choices=["scifact", "trec-covid"])
    parser.add_argument(
        "--mode",
        default=RetrievalMode.hybrid,
        choices=[mode.value for mode in RetrievalMode],
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--reports-dir", default="reports")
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
    try:
        path = run_beir_eval(
            args.name,
            RetrievalMode(args.mode),
            args.k,
            Path(args.reports_dir),
            reuse=args.reuse,
            workdir=args.workdir,
        )
    except RuntimeError as exc:
        parser.error(str(exc))
    print(path)


if __name__ == "__main__":
    main()
