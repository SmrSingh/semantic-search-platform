"""
test_api.py
-----------
Integration tests for all FastAPI endpoints defined in :mod:`app.api.routes`.

Approach:
  - Tests use ``httpx.AsyncClient`` with ``ASGITransport(app=app)`` so that
    the lifespan startup/shutdown hooks execute exactly as in production.
  - The lifespan will fail to load artifacts (build pipeline not run in CI),
    setting all state to None.  The ``client`` fixture then injects stub
    components so tests run without real model weights or FAISS artifacts.
  - The real ``SemanticCache`` is used so cache hit/miss behaviour is genuine.
  - Embedder, VectorDB, and FuzzyClusterer are replaced with ``MagicMock``
    objects that return reproducible canned data.
"""

from __future__ import annotations

from typing import Dict
from unittest.mock import MagicMock

import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.cache.semantic_cache import SemanticCache
from app.main import app
from app.services.query_service import QueryService

EMBED_DIM = 384
FAKE_DOCS = [
    {"id": i, "text": f"document {i}", "original_label": "sci.space", "score": 0.9 - i * 0.01}
    for i in range(5)
]
FAKE_CLUSTER_PROBS: Dict[int, float] = {0: 0.7, 1: 0.2, 2: 0.1}


def _unit_vec(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(EMBED_DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def _make_stub_service(cache: SemanticCache) -> QueryService:
    """Build a QueryService backed by mocks and a real SemanticCache."""
    embedder = MagicMock()
    embedder.embed.return_value = _unit_vec(seed=1)

    vectordb = MagicMock()
    vectordb.search.return_value = FAKE_DOCS

    clusterer = MagicMock()
    clusterer.assign.return_value = FAKE_CLUSTER_PROBS
    clusterer.get_dominant_cluster.return_value = 0

    return QueryService(
        embedder=embedder,
        vectordb=vectordb,
        clusterer=clusterer,
        cache=cache,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture(scope="module")
async def client():
    """Async HTTP client wired to the FastAPI app with stub components."""
    # Use a single real cache shared across all tests in this module so
    # the cache-hit test can see what the cache-miss test inserted.
    cache = SemanticCache(threshold=0.85, ttl=0, max_entries=0)
    stub_service = _make_stub_service(cache)

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        # Override state after lifespan has run (it sets everything to None
        # because artifacts are absent in the test environment).
        app.state.cache = cache
        app.state.query_service = stub_service
        yield ac


# ---------------------------------------------------------------------------
# POST /query
# ---------------------------------------------------------------------------

async def test_query_returns_200(client) -> None:
    """A valid query should return HTTP 200."""
    resp = await client.post("/query", json={"query": "space exploration", "k": 5})
    assert resp.status_code == 200


async def test_query_cache_miss_first_call(client) -> None:
    """First call for a novel query should be a cache miss."""
    app.state.cache.clear()
    resp = await client.post("/query", json={"query": "hockey championship"})
    body = resp.json()
    assert body["cache_hit"] is False
    assert body["matched_query"] is None


async def test_query_cache_hit_second_call(client) -> None:
    """Identical second call (same embedding) should be served from cache."""
    app.state.cache.clear()
    q = "computer graphics algorithms"
    await client.post("/query", json={"query": q})
    resp2 = await client.post("/query", json={"query": q})
    body = resp2.json()
    assert body["cache_hit"] is True
    assert body["similarity_score"] >= 0.85


async def test_query_top_documents_non_empty(client) -> None:
    """top_documents should contain at least one result."""
    resp = await client.post("/query", json={"query": "religion debate"})
    body = resp.json()
    assert len(body["top_documents"]) >= 1


async def test_query_dominant_cluster_non_negative(client) -> None:
    """dominant_cluster must be a non-negative integer."""
    resp = await client.post("/query", json={"query": "network security"})
    body = resp.json()
    assert isinstance(body["dominant_cluster"], int)
    assert body["dominant_cluster"] >= 0


async def test_query_validation_missing_query(client) -> None:
    """Missing ``query`` field should return 422 Unprocessable Entity."""
    resp = await client.post("/query", json={"k": 5})
    assert resp.status_code == 422


async def test_query_validation_k_out_of_range(client) -> None:
    """k=0 and k=51 should both return 422."""
    for bad_k in [0, 51]:
        resp = await client.post("/query", json={"query": "test", "k": bad_k})
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# GET /cache/stats
# ---------------------------------------------------------------------------

async def test_cache_stats_returns_200(client) -> None:
    """GET /cache/stats should return HTTP 200."""
    resp = await client.get("/cache/stats")
    assert resp.status_code == 200


async def test_cache_stats_structure(client) -> None:
    """GET /cache/stats response must include all required keys."""
    resp = await client.get("/cache/stats")
    body = resp.json()
    for key in ("total_entries", "hit_count", "miss_count", "hit_rate"):
        assert key in body
    assert 0.0 <= body["hit_rate"] <= 1.0


# ---------------------------------------------------------------------------
# DELETE /cache
# ---------------------------------------------------------------------------

async def test_delete_cache_returns_204(client) -> None:
    """DELETE /cache should return 204 No Content."""
    resp = await client.delete("/cache")
    assert resp.status_code == 204


async def test_delete_cache_resets_stats(client) -> None:
    """After DELETE /cache, stats should show zero entries and zero counts."""
    await client.post("/query", json={"query": "some query to populate cache"})
    await client.delete("/cache")
    stats = (await client.get("/cache/stats")).json()
    assert stats["total_entries"] == 0
    assert stats["hit_count"] == 0
    assert stats["miss_count"] == 0


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

async def test_health_returns_200(client) -> None:
    """GET /health should return HTTP 200."""
    resp = await client.get("/health")
    assert resp.status_code == 200


async def test_health_status_ok(client) -> None:
    """GET /health body must contain status='ok'."""
    resp = await client.get("/health")
    assert resp.json()["status"] == "ok"


async def test_health_version_present(client) -> None:
    """GET /health body must include a version string."""
    resp = await client.get("/health")
    assert "version" in resp.json()
    assert resp.json()["version"] != ""
