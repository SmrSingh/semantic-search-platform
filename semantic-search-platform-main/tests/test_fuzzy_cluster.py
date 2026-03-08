"""
test_fuzzy_cluster.py
---------------------
Unit tests for :class:`app.clustering.fuzzy_cluster.FuzzyClusterer`.

Test coverage goals:
  - ``fit()`` completes without error on a synthetic float32 corpus.
  - ``assign()`` returns a probability dict that sums to ~1.0 with K entries.
  - ``get_dominant_cluster()`` returns a valid cluster ID in [0, K).
  - Posteriors have shape (N, K) and all rows sum to 1.0.
  - ``get_boundary_docs()`` returns docs sorted by descending entropy.
  - ``get_keywords()`` returns the requested number of strings.
  - ``save()`` / ``load()`` round-trip: assign() gives the same result.

Note: GMM_MIN_K and GMM_MAX_K are patched to a tiny range (2–4) so the BIC
sweep finishes in milliseconds even on CI.  Corpus size is 150 to stay above
the PCA(50) and FAISS nlist=100 minimums.
"""

from __future__ import annotations

import numpy as np
import pytest

EMBED_DIM = 384
CORPUS_SIZE = 150


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _random_unit_corpus(n: int, dim: int, seed: int = 0):
    """Return (embeddings float32, docs list) with L2-normalised vectors."""
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((n, dim)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    docs = [{"id": i, "text": f"document number {i} about various topics", "original_label": "test"} for i in range(n)]
    return emb, docs


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def patch_k_range(module_mocker):
    """Patch GMM_MIN_K=2 / GMM_MAX_K=4 for the whole module scope."""
    import app.clustering.fuzzy_cluster as fc
    module_mocker.setattr(fc, "GMM_MIN_K", 2)
    module_mocker.setattr(fc, "GMM_MAX_K", 4)


@pytest.fixture(scope="module")
def fitted_clusterer(tmp_path_factory, patch_k_range):
    """Return a FuzzyClusterer fitted on a synthetic corpus."""
    from app.clustering.fuzzy_cluster import FuzzyClusterer
    artifacts = tmp_path_factory.mktemp("cluster_artifacts")
    emb, docs = _random_unit_corpus(CORPUS_SIZE, EMBED_DIM)
    clusterer = FuzzyClusterer(artifacts_dir=artifacts)
    clusterer.fit(emb, docs)
    return clusterer, emb, docs


# ---------------------------------------------------------------------------
# Fit tests
# ---------------------------------------------------------------------------

def test_fit_sets_n_clusters(fitted_clusterer) -> None:
    """fit() should set n_clusters to a value in [GMM_MIN_K, GMM_MAX_K]."""
    clusterer, _, _ = fitted_clusterer
    assert clusterer.n_clusters is not None
    assert 2 <= clusterer.n_clusters <= 4


def test_fit_posteriors_shape(fitted_clusterer) -> None:
    """_posteriors should be shape (N, K) after fit."""
    clusterer, emb, _ = fitted_clusterer
    k = clusterer.n_clusters
    assert clusterer._posteriors is not None
    assert clusterer._posteriors.shape == (len(emb), k)


def test_fit_posteriors_sum_to_one(fitted_clusterer) -> None:
    """Every row of _posteriors must sum to 1.0 (it is a probability distribution)."""
    clusterer, _, _ = fitted_clusterer
    row_sums = clusterer._posteriors.sum(axis=1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)


def test_fit_cluster_assignments_keys(fitted_clusterer) -> None:
    """_cluster_assignments should have one entry per document."""
    clusterer, _, docs = fitted_clusterer
    assert len(clusterer._cluster_assignments) == len(docs)


# ---------------------------------------------------------------------------
# Assign tests
# ---------------------------------------------------------------------------

def test_assign_returns_dict_with_k_entries(fitted_clusterer) -> None:
    """assign() should return a dict with exactly K entries."""
    clusterer, emb, _ = fitted_clusterer
    probs = clusterer.assign(emb[0])
    assert len(probs) == clusterer.n_clusters


def test_assign_probabilities_sum_to_one(fitted_clusterer) -> None:
    """Probabilities returned by assign() must sum to ~1.0."""
    clusterer, emb, _ = fitted_clusterer
    probs = clusterer.assign(emb[0])
    assert abs(sum(probs.values()) - 1.0) < 1e-5


def test_assign_all_probabilities_non_negative(fitted_clusterer) -> None:
    """All returned probabilities must be >= 0."""
    clusterer, emb, _ = fitted_clusterer
    probs = clusterer.assign(emb[0])
    assert all(p >= 0.0 for p in probs.values())


def test_assign_raises_when_not_fitted() -> None:
    """assign() should raise RuntimeError if called before fit/load."""
    from app.clustering.fuzzy_cluster import FuzzyClusterer
    clusterer = FuzzyClusterer()
    rng = np.random.default_rng(0)
    vec = rng.standard_normal(EMBED_DIM).astype(np.float32)
    with pytest.raises(RuntimeError):
        clusterer.assign(vec)


# ---------------------------------------------------------------------------
# get_dominant_cluster tests
# ---------------------------------------------------------------------------

def test_get_dominant_cluster_valid_id(fitted_clusterer) -> None:
    """get_dominant_cluster() should return an int in [0, K)."""
    clusterer, emb, _ = fitted_clusterer
    dominant = clusterer.get_dominant_cluster(emb[0])
    assert isinstance(dominant, int)
    assert 0 <= dominant < clusterer.n_clusters


def test_dominant_cluster_consistent_with_assign(fitted_clusterer) -> None:
    """The dominant cluster id should match the argmax of assign()."""
    clusterer, emb, _ = fitted_clusterer
    probs = clusterer.assign(emb[0])
    expected = max(probs, key=lambda cid: probs[cid])
    assert clusterer.get_dominant_cluster(emb[0]) == expected


# ---------------------------------------------------------------------------
# get_boundary_docs tests
# ---------------------------------------------------------------------------

def test_get_boundary_docs_count(fitted_clusterer) -> None:
    """get_boundary_docs(top_n=5) should return exactly 5 documents."""
    clusterer, _, _ = fitted_clusterer
    boundary = clusterer.get_boundary_docs(top_n=5)
    assert len(boundary) == 5


def test_get_boundary_docs_has_entropy_key(fitted_clusterer) -> None:
    """Each boundary doc dict must include an 'entropy' float key."""
    clusterer, _, _ = fitted_clusterer
    boundary = clusterer.get_boundary_docs(top_n=3)
    for doc in boundary:
        assert "entropy" in doc
        assert isinstance(doc["entropy"], float)


def test_get_boundary_docs_sorted_descending(fitted_clusterer) -> None:
    """Boundary docs must be ordered by descending entropy."""
    clusterer, _, _ = fitted_clusterer
    boundary = clusterer.get_boundary_docs(top_n=10)
    entropies = [d["entropy"] for d in boundary]
    assert entropies == sorted(entropies, reverse=True)


# ---------------------------------------------------------------------------
# get_keywords tests
# ---------------------------------------------------------------------------

def test_get_keywords_returns_correct_count(fitted_clusterer) -> None:
    """get_keywords(top_n=5) should return exactly 5 strings."""
    clusterer, _, _ = fitted_clusterer
    keywords = clusterer.get_keywords(cluster_id=0, top_n=5)
    assert len(keywords) == 5
    assert all(isinstance(w, str) for w in keywords)


def test_get_keywords_invalid_cluster_raises(fitted_clusterer) -> None:
    """get_keywords() should raise ValueError for an out-of-range cluster_id."""
    clusterer, _, _ = fitted_clusterer
    with pytest.raises(ValueError):
        clusterer.get_keywords(cluster_id=999, top_n=5)


# ---------------------------------------------------------------------------
# Save / load round-trip
# ---------------------------------------------------------------------------

def test_save_load_roundtrip(tmp_path, patch_k_range) -> None:
    """save() then load() should produce identical assign() output."""
    from app.clustering.fuzzy_cluster import FuzzyClusterer

    emb, docs = _random_unit_corpus(CORPUS_SIZE, EMBED_DIM, seed=7)

    c1 = FuzzyClusterer(artifacts_dir=tmp_path)
    c1.fit(emb, docs)
    c1.save()

    c2 = FuzzyClusterer(artifacts_dir=tmp_path)
    c2.load()

    query = emb[10]
    p1 = c1.assign(query)
    p2 = c2.assign(query)

    assert p1.keys() == p2.keys()
    for cid in p1:
        assert abs(p1[cid] - p2[cid]) < 1e-5


def test_load_missing_artifact_raises(tmp_path) -> None:
    """load() should raise FileNotFoundError when artifacts are absent."""
    from app.clustering.fuzzy_cluster import FuzzyClusterer
    clusterer = FuzzyClusterer(artifacts_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        clusterer.load()
