from __future__ import annotations

from fastapi.testclient import TestClient

from sciquery.main import app


def test_health_and_search() -> None:
    with TestClient(app) as client:
        health = client.get("/health/live")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        response = client.post(
            "/v1/search",
            json={"query": "retrieval augmented generation", "mode": "fast", "limit": 5},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["results"]
        assert body["results"][0]["paper"]["arxiv_id"] in {"2005.11401v4", "2312.10997v5"}
        assert "dense" in body["diagnostics"]["degraded_components"]


def test_search_then_synthesis() -> None:
    with TestClient(app) as client:
        search = client.post("/v1/search", json={"query": "attention transformer", "limit": 3})
        search_run_id = search.json()["search_run_id"]
        synthesis = client.post(
            "/v1/syntheses",
            headers={"Idempotency-Key": "0123456789abcdef0123456789abcdef"},
            json={"search_run_id": search_run_id, "intent": "overview"},
        )
        assert synthesis.status_code == 202
        body = synthesis.json()
        assert body["status"] == "VERIFIED"
        assert body["claims"]
        assert body["verification"]["provider"] == "fake"


def test_unknown_paper() -> None:
    with TestClient(app) as client:
        response = client.get("/v1/papers/00000000-0000-0000-0000-000000000000")
        assert response.status_code == 404
