from __future__ import annotations

import argparse
import json
from pathlib import Path

from sqlalchemy import select

from sciquery.api.container import AppState
from sciquery.evaluation import render_report, run_self_consistency
from sciquery.models import Paper
from sciquery.retrieval import RetrievalMode


def run_self_consistency_cli(
    *,
    sample_size: int,
    mode: RetrievalMode,
    k: int,
    seed: int,
    use_llm: bool,
    reports_dir: Path,
) -> Path:
    state = AppState()
    with state.session_factory() as session:
        papers = [
            {
                "paper_id": paper.paper_id,
                "title": paper.title,
                "abstract": paper.abstract,
            }
            for paper in session.scalars(select(Paper).order_by(Paper.paper_id)).all()
        ]
    result = run_self_consistency(
        papers,
        state.retriever,
        llm_provider=state.llm_provider if use_llm else None,
        sample_size=sample_size,
        mode=mode,
        k=k,
        seed=seed,
    )
    reports_dir.mkdir(parents=True, exist_ok=True)
    output_path = reports_dir / f"self_consistency_{mode}.md"
    output_path.write_text(
        render_report(
            {
                "self_consistency": {
                    "benchmark_name": "self_consistency",
                    "retrieval_mode": str(mode),
                    "metrics": result["metrics"],
                }
            }
        )
        + "\n\n```json\n"
        + json.dumps(result["per_query"], indent=2, sort_keys=True)
        + "\n```\n",
        encoding="utf-8",
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run self-consistency retrieval simulation.")
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument(
        "--mode",
        default=RetrievalMode.hybrid,
        choices=[mode.value for mode in RetrievalMode],
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--use-llm", action="store_true")
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args()
    path = run_self_consistency_cli(
        sample_size=args.sample_size,
        mode=RetrievalMode(args.mode),
        k=args.k,
        seed=args.seed,
        use_llm=args.use_llm,
        reports_dir=Path(args.reports_dir),
    )
    print(path)


if __name__ == "__main__":
    main()
