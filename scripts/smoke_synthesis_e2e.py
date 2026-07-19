#!/usr/bin/env python3
"""Disposable ingest-to-cited-synthesis smoke test.

The default mode is fully local and deterministic. Pass ``--provider pi`` to
exercise the operator's authenticated pi subscription through the real
PiSynthesisProvider. Each run uses a fresh temporary database and index.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path

import fitz
import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from sciquery.api.app import create_app
from sciquery.api.container import AppState
from sciquery.config import Settings
from sciquery.embedding.base import BaseEmbedder
from sciquery.models import Base, EvidencePackageRecord, SearchRun
from sciquery.synthesis import MockLLMProvider, PiSynthesisProvider

_TERMS = ("citation", "grounded", "retrieval", "evidence", "research", "answer")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_QUERY = "How does grounded retrieval support research answers?"
_FIXTURE_TEXT = (
    "Abstract\n"
    "Grounded retrieval connects research answers to cited evidence.\n"
    "Results\n"
    "Citation provenance lets readers inspect the evidence used for an answer."
)


class SmokeEmbedder(BaseEmbedder):
    """Small deterministic embedder; no model download is required."""

    model_name = "sciquery-smoke-embedder-v1"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.embed_query(text) for text in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        tokens = _TOKEN_RE.findall(text.lower())
        vector = np.asarray([tokens.count(term) for term in _TERMS], dtype=np.float32)
        norm = np.linalg.norm(vector)
        if norm == 0:
            vector[0] = 1.0
            return vector
        return vector / norm


def _write_fixture_pdf(path: Path) -> None:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), _FIXTURE_TEXT)
    document.save(path)
    document.close()


def _mock_document() -> str:
    return json.dumps(
        {
            "answer": "Grounded retrieval connects research answers to cited evidence [S1].",
            "claims": [
                {
                    "claim_id": "C1",
                    "text": "Grounded retrieval connects research answers to cited evidence.",
                    "citations": [
                        {
                            "source_id": "S1",
                            "span_ids": ["S1-C1"],
                            "support": "direct",
                        }
                    ],
                    "confidence": "high",
                }
            ],
            "agreements": [],
            "disagreements_or_uncertainties": [],
            "coverage": {"sources_used": ["S1"], "sources_not_used": []},
            "limitations": [],
        }
    )


def run_smoke(provider_name: str) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="sciquery-e2e-") as temp:
        root = Path(temp)
        database = root / "smoke.db"
        engine = create_engine(f"sqlite:///{database}", connect_args={"check_same_thread": False})
        Base.metadata.create_all(engine)
        factory = sessionmaker(bind=engine, expire_on_commit=False)
        settings = Settings(
            db_url=f"sqlite:///{database}",
            data_dir=str(root / "data"),
            index_dir=str(root / "index"),
            llm_provider=provider_name,
            synthesis_nli_enabled=False,
            enable_general_baseline_index=False,
        )
        embedder = SmokeEmbedder()
        provider = (
            PiSynthesisProvider(
                model=settings.pi_model,
                provider=settings.pi_provider,
                timeout_seconds=settings.pi_timeout_seconds,
                pi_path=settings.pi_path,
            )
            if provider_name == "pi"
            else MockLLMProvider([_mock_document()])
        )
        state = AppState(
            settings=settings,
            engine=engine,
            session_factory=factory,
            embedder=embedder,
            general_embedder=embedder,
            reranker=None,
            llm_provider=provider,
        )
        fixture = root / "grounded-retrieval.pdf"
        _write_fixture_pdf(fixture)

        with TestClient(create_app(state)) as client, fixture.open("rb") as handle:
            upload = client.post(
                "/v1/ingest/upload",
                data={
                    "title": "Grounded Retrieval Smoke Fixture",
                    "authors": "SciQuery",
                    "year": "2026",
                },
                files={"file": (fixture.name, handle.read(), "application/pdf")},
            )
            upload.raise_for_status()
            uploaded = upload.json()
            if not uploaded["indexed"]:
                raise RuntimeError(f"fixture was not indexed: {uploaded['indexing']}")

            retrieval = client.post(
                "/v1/retrieve",
                json={
                    "query": _QUERY,
                    "retrieval_mode": "hybrid",
                    "top_k": 1,
                    "expand_citations": False,
                },
            )
            retrieval.raise_for_status()
            retrieved = retrieval.json()
            if not retrieved or retrieved[0]["paper_id"] != uploaded["paper_id"]:
                raise RuntimeError("uploaded fixture was not retrieved")

            synthesis = client.post(
                "/v1/synthesize",
                json={
                    "query": _QUERY,
                    "retrieval_mode": "hybrid",
                    "top_k": 1,
                    "expand_citations": False,
                    "output_format": "direct_answer",
                },
            )
            synthesis.raise_for_status()
            result = synthesis.json()

        evidence_id = result.get("evidence_package_id")
        search_run_id = result.get("search_run_id")
        if not evidence_id or not search_run_id:
            raise RuntimeError("synthesis response omitted provenance identifiers")
        document = result.get("document") or {}
        claims = document.get("claims") or []
        citations = claims[0].get("citations") if claims else []
        if not result.get("sources") or not citations:
            raise RuntimeError(
                f"synthesis response was not cited: {json.dumps(result, sort_keys=True)}"
            )
        if result.get("verification_status") == "failed":
            raise RuntimeError(
                f"synthesis verification failed: {json.dumps(result, sort_keys=True)}"
            )

        with factory() as session:
            evidence = session.get(EvidencePackageRecord, evidence_id)
            search_run = session.get(SearchRun, search_run_id)
            if evidence is None or search_run is None:
                raise RuntimeError("synthesis provenance was not persisted")
            if evidence.search_run_id != search_run.search_run_id:
                raise RuntimeError("evidence package is not linked to its retrieval run")

        return {
            "provider": provider_name,
            "paper_id": uploaded["paper_id"],
            "retrieved_paper_id": retrieved[0]["paper_id"],
            "search_run_id": search_run_id,
            "evidence_package_id": evidence_id,
            "verification_status": result.get("verification_status"),
            "answer": result["answer"],
            "provenance_persisted": True,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--provider",
        choices=("mock", "pi"),
        default="mock",
        help="mock is deterministic/offline; pi uses the local subscription auth",
    )
    args = parser.parse_args()
    print(json.dumps(run_smoke(args.provider), indent=2))


if __name__ == "__main__":
    main()
