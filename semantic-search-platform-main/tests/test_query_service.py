"""
test_query_service.py
---------------------
Unit tests for :class:`app.services.query_service.QueryService`.

All four dependencies (Embedder, VectorDB, FuzzyClusterer, SemanticCache) are
replaced with lightweight mocks so these tests run without loading any model
weights or FAISS artifacts.

Test coverage goals:
  - Cache miss: vector search is called, result is cached, QueryResult reflects miss.
  - Cache hit: vector search is NOT called, QueryResult reflects hit with matched_query.
  - Input validation: empty text and out-of-range k raise ValueError.
  - cluster_probs and dominant_cluster are populated correctly on both hit and miss.
  - cache.add() is called with the correct arguments after a miss.
  - cache.add() is NOT called on a cache hit.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

from app.services.query_service import QueryResult, QueryService


# ---------------------------------------------------------------------------
# Helpers / constants
# ---------------------------------------------------------------------------

EMBED_DIM = 384
K = 5
FAKE_DOCS = [{"id": i, "text": f"doc {i}", "original_label": "sci.space", "score": 0.9 - i * 0.01} for i in range(K)]
FAKE_CLUSTER_PROBS: Dict[int, float] = {0: 0.7, 1: 0.2, 2: 0.1}
FAKE_DOMINANT = 0


def _unit_vec(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(EMBED_DIM).astype(np.float32)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_embedder():
    m = MagicMock()
    m.embed.return_value = _unit_vec(seed=1)
    return m


@pytest.fixture
def mock_vectordb():
    m = MagicMock()
    m.search.return_value = FAKE_DOCS
    return m


@pytest.fixture
def mock_clusterer():
    m = MagicMock()
    m.assign.return_value = FAKE_CLUSTER_PROBS
    m.get_dominant_cluster.return_value = FAKE_DOMINANT
    return m


@pytest.fixture
def mock_cache_miss():
    """Cache that always returns None (miss)."""
    m = MagicMock()
    m.lookup.return_value = None
    return m


@pytest.fixture
def mock_cache_hit():
    """Cache that always returns a pre-fabricated hit."""
    from app.cache.semantic_cache import CacheEntry
    entry = CacheEntry(
        query_text="original query",
        embedding=_unit_vec(seed=1),
        result=FAKE_DOCS,
        dominant_cluster=FAKE_DOMINANT,
    )
    m = MagicMock()
    m.lookup.return_value = (entry, 0.93)
    return m


@pytest.fixture
def service_miss(mock_embedder, mock_vectordb, mock_clusterer, mock_cache_miss):
    return QueryService(
        embedder=mock_embedder,
        vectordb=mock_vectordb,
        clusterer=mock_clusterer,
        cache=mock_cache_miss,
    )


@pytest.fixture
def service_hit(mock_embedder, mock_vectordb, mock_clusterer, mock_cache_hit):
    return QueryService(
        embedder=mock_embedder,
        vectordb=mock_vectordb,
        clusterer=mock_clusterer,
        cache=mock_cache_hit,
    )


# ---------------------------------------------------------------------------
# Cache miss path
# ---------------------------------------------------------------------------

def test_miss_returns_query_result(service_miss) -> None:
    """A cache miss should return a QueryResult with cache_hit=False."""
    result = service_miss.query("space shuttle launch", k=K)
    assert isinstance(result, QueryResult)
    assert result.cache_hit is False


def test_miss_matched_query_is_none(service_miss) -> None:
    """On a miss, matched_query and similarity_score must be None."""
    result = service_miss.query("space shuttle launch", k=K)
    assert result.matched_query is None
    assert result.similarity_score is None


def test_miss_calls_vector_search(service_miss, mock_vectordb) -> None:
    """On a miss, vectordb.search() must be called exactly once."""
    service_miss.query("space shuttle launch", k=K)
    mock_vectordb.search.assert_called_once()


def test_miss_calls_cache_add(service_miss, mock_cache_miss) -> None:
    """After a miss, cache.add() must be called to store the result."""
    service_miss.query("space shuttle launch", k=K)
    mock_cache_miss.add.assert_called_once()


def test_miss_top_documents_filled(service_miss) -> None:
    """top_documents should contain the documents returned by vectordb.search()."""
    result = service_miss.query("space shuttle launch", k=K)
    assert result.top_documents == FAKE_DOCS


def test_miss_cluster_probs_populated(service_miss) -> None:
    """cluster_probs and dominant_cluster must be populated correctly."""
    result = service_miss.query("space shuttle launch", k=K)
    assert result.cluster_probs == FAKE_CLUSTER_PROBS
    assert result.dominant_cluster == FAKE_DOMINANT


# ---------------------------------------------------------------------------
# Cache hit path
# ---------------------------------------------------------------------------

def test_hit_returns_cache_hit_true(service_hit) -> None:
    """A cache hit should return a QueryResult with cache_hit=True."""
    result = service_hit.query("rocket launch into space", k=K)
    assert result.cache_hit is True


def test_hit_matched_query_populated(service_hit) -> None:
    """On a hit, matched_query and similarity_score must be set."""
    result = service_hit.query("rocket launch into space", k=K)
    assert result.matched_query == "original query"
    assert result.similarity_score == pytest.approx(0.93)


def test_hit_does_not_call_vector_search(service_hit, mock_vectordb) -> None:
    """On a cache hit, vectordb.search() must NOT be called."""
    service_hit.query("rocket launch into space", k=K)
    mock_vectordb.search.assert_not_called()


def test_hit_does_not_call_cache_add(service_hit, mock_cache_hit) -> None:
    """On a cache hit, cache.add() must NOT be called."""
    service_hit.query("rocket launch into space", k=K)
    mock_cache_hit.add.assert_not_called()


def test_hit_top_documents_from_cache(service_hit) -> None:
    """On a hit, top_documents should come from the cached entry."""
    result = service_hit.query("rocket launch into space", k=K)
    assert result.top_documents == FAKE_DOCS


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_empty_text_raises(service_miss) -> None:
    """Empty or whitespace-only query text must raise ValueError."""
    with pytest.raises(ValueError):
        service_miss.query("", k=5)


def test_whitespace_text_raises(service_miss) -> None:
    """Query consisting only of whitespace must raise ValueError."""
    with pytest.raises(ValueError):
        service_miss.query("   ", k=5)


def test_k_too_small_raises(service_miss) -> None:
    """k=0 must raise ValueError."""
    with pytest.raises(ValueError):
        service_miss.query("valid query", k=0)


def test_k_too_large_raises(service_miss) -> None:
    """k=51 must raise ValueError."""
    with pytest.raises(ValueError):
        service_miss.query("valid query", k=51)


def test_k_boundary_valid(service_miss) -> None:
    """k=1 and k=50 must not raise."""
    service_miss.query("valid query", k=1)
    service_miss.query("valid query", k=50)


# ---------------------------------------------------------------------------
# Embedding and clustering calls
# ---------------------------------------------------------------------------

def test_embedder_called_with_query_text(service_miss, mock_embedder) -> None:
    """embedder.embed() must be called with the exact query string."""
    service_miss.query("test query", k=5)
    mock_embedder.embed.assert_called_once_with("test query")


def test_clusterer_assign_called(service_miss, mock_clusterer) -> None:
    """clusterer.assign() must be called once per query."""
    service_miss.query("test query", k=5)
    mock_clusterer.assign.assert_called_once()


def test_cache_lookup_called_with_dominant_cluster(service_miss, mock_cache_miss) -> None:
    """cache.lookup() must be called with the dominant cluster ID."""
    service_miss.query("test query", k=5)
    args, _ = mock_cache_miss.lookup.call_args
    assert args[1] == FAKE_DOMINANT
