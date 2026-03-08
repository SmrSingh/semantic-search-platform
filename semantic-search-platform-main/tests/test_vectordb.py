"""
test_vectordb.py
----------------
Unit tests for :class:`app.vector_store.vectordb.VectorDB`.

Test coverage goals:
  - ``index_documents()`` populates the FAISS index without errors.
  - ``search()`` returns exactly ``k`` results when the corpus is large enough.
  - Returned documents include the ``score`` key with a value in [0, 1].
  - Results are ordered by descending score.
  - A query whose vector is identical to a stored document returns that document
    first with a score near 1.0.
  - ``save()`` / ``load()`` round-trip: search results are identical before and
    after persisting to disk.

Note: tests use a small synthetic corpus (100 random unit vectors) and a
temporary directory for artifact storage so they run fast without touching
the real 20 Newsgroups artifacts.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

EMBED_DIM = 384
CORPUS_SIZE = 200   # large enough to train IVF with nlist=100


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _random_unit_corpus(n: int, dim: int, seed: int = 42):
    """Return (embeddings, docs) with normalised random vectors."""
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((n, dim)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    docs = [{"id": i, "text": f"doc {i}", "original_label": "test"} for i in range(n)]
    return emb, docs


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tmp_artifacts(tmp_path_factory):
    """Temporary directory for FAISS artifacts."""
    return tmp_path_factory.mktemp("artifacts")


@pytest.fixture(scope="module")
def populated_vdb(tmp_artifacts):
    """Return a VectorDB loaded with CORPUS_SIZE random documents."""
    from app.vector_store.vectordb import VectorDB
    emb, docs = _random_unit_corpus(CORPUS_SIZE, EMBED_DIM)
    vdb = VectorDB(artifacts_dir=tmp_artifacts)
    vdb.index_documents(emb, docs)
    return vdb, emb, docs


# ---------------------------------------------------------------------------
# Indexing tests
# ---------------------------------------------------------------------------

def test_index_documents_no_error(populated_vdb) -> None:
    """index_documents() should complete without raising.

    TODO (Step 4): implicit — the fixture creation confirms no exception.
    """
    pass  # If fixture runs, this passes


# ---------------------------------------------------------------------------
# Search tests
# ---------------------------------------------------------------------------

def test_search_returns_k_results(populated_vdb) -> None:
    """search() with k=5 should return exactly 5 documents."""
    vdb, emb, docs = populated_vdb
    results = vdb.search(emb[0], k=5)
    assert len(results) == 5


def test_search_score_in_range(populated_vdb) -> None:
    """All cosine scores should be in [0, 1] for normalised vectors."""
    vdb, emb, _ = populated_vdb
    results = vdb.search(emb[0], k=10)
    for r in results:
        assert 0.0 <= r["score"] <= 1.0 + 1e-5


def test_search_ordered_by_score(populated_vdb) -> None:
    """Results should be in descending score order."""
    vdb, emb, _ = populated_vdb
    results = vdb.search(emb[0], k=10)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_search_exact_match_top_result(populated_vdb) -> None:
    """Querying with doc[0]'s own vector should return doc[0] first."""
    vdb, emb, docs = populated_vdb
    results = vdb.search(emb[0], k=1)
    assert results[0]["id"] == docs[0]["id"]
    assert results[0]["score"] >= 0.99


# ---------------------------------------------------------------------------
# Persistence round-trip
# ---------------------------------------------------------------------------

def test_save_and_load_roundtrip(tmp_path) -> None:
    """save() then load() should return the same search results."""
    from app.vector_store.vectordb import VectorDB
    emb, docs = _random_unit_corpus(CORPUS_SIZE, EMBED_DIM, seed=7)
    vdb1 = VectorDB(artifacts_dir=tmp_path)
    vdb1.index_documents(emb, docs)
    vdb1.save()

    vdb2 = VectorDB(artifacts_dir=tmp_path)
    vdb2.load()
    q = emb[5]
    r1 = vdb1.search(q, k=5)
    r2 = vdb2.search(q, k=5)
    assert [r["id"] for r in r1] == [r["id"] for r in r2]
