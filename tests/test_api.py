from __future__ import annotations

from pathlib import Path

import pytest

from docpipe.api import create_app
from docpipe.config import Settings

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402


def _client(tmp_path: Path) -> TestClient:
    settings = Settings(
        data_dir=tmp_path / "data",
        embedder="tfidf",
        workers=1,
        native=False,
    )
    return TestClient(create_app(settings))


def test_health_and_empty_search(tmp_path) -> None:
    client = _client(tmp_path)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["ok"] is True

    # Common probe path used by container platforms and load balancers.
    alias = client.get("/health")
    assert alias.status_code == 200
    assert alias.json()["ok"] is True

    response = client.post("/api/search", json={"query": "anything", "k": 3})
    assert response.status_code == 200
    assert response.json()["hits"] == []


def test_index_page_and_stats(tmp_path) -> None:
    client = _client(tmp_path)
    page = client.get("/")
    assert page.status_code == 200
    assert "docpipe" in page.text
    stats = client.get("/api/stats").json()
    assert stats["documents"] == 0
    assert stats["chunks"] == 0


def test_search_validation(tmp_path) -> None:
    client = _client(tmp_path)
    assert client.post("/api/search", json={"query": "", "k": 3}).status_code == 422
    assert client.post("/api/search", json={"query": "x", "k": 999}).status_code == 422


def test_unknown_route_is_404(tmp_path) -> None:
    # Local AI tools probe OpenAI-compatible paths such as /v1/models.
    # docpipe is not an LLM API, so it must answer 404 without breaking.
    client = _client(tmp_path)
    response = client.get("/v1/models")
    assert response.status_code == 404
