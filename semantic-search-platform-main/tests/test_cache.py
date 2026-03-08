"""
test_cache.py
-------------
Unit tests for :class:`app.cache.semantic_cache.SemanticCache`.

Test coverage goals:
  - ``add()`` then ``lookup()`` with the same vector → hit.
  - ``lookup()`` with a slightly different vector below threshold → miss.
  - ``clear()`` empties the cache and resets counters.
  - ``stats()`` returns accurate hit/miss/hit_rate values.
  - TTL expiry — expired entries are not returned on lookup.
  - Max-size eviction — oldest entry is removed when capacity is exceeded.
  - Cluster isolation — entries in different buckets are not compared.

Note: these tests do NOT depend on the Embedder model being loaded.
Vectors are created synthetically with ``numpy``.
"""

from __future__ import annotations

import time

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _unit_vec(dim: int = 384, seed: int = 0) -> np.ndarray:
    """Return a reproducible unit L2 norm vector of length ``dim``."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def cache():
    """Return a fresh SemanticCache with a threshold of 0.85."""
    from app.cache.semantic_cache import SemanticCache
    return SemanticCache(threshold=0.85, ttl=0, max_entries=0)


@pytest.fixture
def dummy_result():
    """A minimal fake search result for cache entries."""
    return [{"id": 0, "text": "test", "label": "sci.space", "score": 0.99}]


# ---------------------------------------------------------------------------
# Basic add / lookup
# ---------------------------------------------------------------------------

def test_lookup_hit_exact(cache, dummy_result) -> None:
    """Looking up the exact same vector as a stored entry should be a hit."""
    vec = _unit_vec(seed=1)
    cache.add("query", vec, dummy_result, dominant_cluster=0)
    result = cache.lookup(vec, dominant_cluster=0)
    assert result is not None
    entry, sim = result
    assert sim >= 0.85
    assert entry.query_text == "query"


def test_lookup_miss_below_threshold(cache, dummy_result) -> None:
    """A vector sufficiently different from all stored vectors should be a miss."""
    vec1 = _unit_vec(seed=1)
    vec2 = _unit_vec(seed=99)   # orthogonal in high dim, cosine ≈ 0
    cache.add("original query", vec1, dummy_result, dominant_cluster=0)
    result = cache.lookup(vec2, dominant_cluster=0)
    assert result is None


def test_lookup_miss_different_cluster(cache, dummy_result) -> None:
    """Entries in cluster 0 should not be returned when looking up cluster 1."""
    vec = _unit_vec(seed=1)
    cache.add("query", vec, dummy_result, dominant_cluster=0)
    result = cache.lookup(vec, dominant_cluster=1)   # different bucket
    assert result is None


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def test_stats_after_hit_and_miss(cache, dummy_result) -> None:
    """stats() should reflect the correct hit/miss counts."""
    vec = _unit_vec(seed=1)
    other = _unit_vec(seed=99)
    cache.add("q", vec, dummy_result, dominant_cluster=0)
    cache.lookup(vec, 0)    # hit
    cache.lookup(other, 0)  # miss
    s = cache.stats()
    assert s["hit_count"] == 1
    assert s["miss_count"] == 1
    assert s["hit_rate"] == 0.5


# ---------------------------------------------------------------------------
# Clear
# ---------------------------------------------------------------------------

def test_clear_resets_state(cache, dummy_result) -> None:
    """clear() should empty entries and reset all counters to zero."""
    vec = _unit_vec(seed=1)
    cache.add("q", vec, dummy_result, dominant_cluster=0)
    cache.lookup(vec, 0)   # generate a hit
    cache.clear()
    s = cache.stats()
    assert s["total_entries"] == 0
    assert s["hit_count"] == 0
    assert s["miss_count"] == 0


# ---------------------------------------------------------------------------
# TTL eviction
# ---------------------------------------------------------------------------

def test_ttl_eviction(dummy_result) -> None:
    """An entry added with TTL=1 should be a miss after 2 seconds."""
    from app.cache.semantic_cache import SemanticCache
    cache = SemanticCache(threshold=0.85, ttl=1, max_entries=0)
    vec = _unit_vec(seed=1)
    cache.add("q", vec, dummy_result, dominant_cluster=0)
    time.sleep(2)
    result = cache.lookup(vec, dominant_cluster=0)
    assert result is None   # entry should have been evicted


# ---------------------------------------------------------------------------
# Capacity eviction
# ---------------------------------------------------------------------------

def test_max_entries_eviction(dummy_result) -> None:
    """When max_entries=2 and a 3rd entry is added, the oldest should be gone."""
    from app.cache.semantic_cache import SemanticCache
    cache = SemanticCache(threshold=0.85, ttl=0, max_entries=2)
    v1, v2, v3 = _unit_vec(1), _unit_vec(2), _unit_vec(3)
    cache.add("q1", v1, dummy_result, 0)
    cache.add("q2", v2, dummy_result, 0)
    cache.add("q3", v3, dummy_result, 0)  # should evict q1
    assert cache.stats()["total_entries"] == 2
    # v1 should now be a miss (evicted)
    assert cache.lookup(v1, 0) is None
