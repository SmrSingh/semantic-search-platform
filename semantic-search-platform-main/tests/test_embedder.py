"""
test_embedder.py
----------------
Unit tests for :class:`app.embeddings.embedder.Embedder`.

Test coverage goals:
  - Single embedding returns a float32 vector of the expected shape.
  - Batch embedding returns a 2-D array with the correct number of rows.
  - All output vectors have unit L2 norm (ensures cosine == dot product).
  - Two semantically similar strings produce a high cosine similarity.
  - Two semantically dissimilar strings produce a low cosine similarity.
"""

from __future__ import annotations

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def embedder():
    """Load the Embedder once for all tests in this module."""
    from app.embeddings.embedder import Embedder
    return Embedder()


# ---------------------------------------------------------------------------
# Shape and dtype tests
# ---------------------------------------------------------------------------

def test_embed_single_shape(embedder) -> None:
    """embed() returns a 1-D array of the expected embedding dimension."""
    vec = embedder.embed("test sentence")
    assert vec.shape == (384,)
    assert vec.dtype == np.float32


def test_embed_batch_shape(embedder) -> None:
    """embed_batch() returns a 2-D array: (N, embed_dim)."""
    texts = ["first", "second", "third"]
    vecs = embedder.embed_batch(texts)
    assert vecs.shape == (3, 384)


# ---------------------------------------------------------------------------
# Normalisation test
# ---------------------------------------------------------------------------

def test_embed_unit_norm(embedder) -> None:
    """All embeddings should have unit L2 norm (required for dot == cosine)."""
    vecs = embedder.embed_batch(["hello", "world", "space"])
    norms = np.linalg.norm(vecs, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)


# ---------------------------------------------------------------------------
# Semantic quality tests
# ---------------------------------------------------------------------------

def test_similar_texts_high_cosine(embedder) -> None:
    """Paraphrased sentences should have cosine similarity >= 0.85."""
    v1 = embedder.embed("space shuttle launch")
    v2 = embedder.embed("rocket launch into space")
    sim = float(np.dot(v1, v2))
    assert sim >= 0.85


def test_dissimilar_texts_low_cosine(embedder) -> None:
    """Topically unrelated sentences should have cosine similarity <= 0.5."""
    v1 = embedder.embed("space shuttle launch")
    v2 = embedder.embed("homemade chocolate chip cookies recipe")
    sim = float(np.dot(v1, v2))
    assert sim <= 0.5


# ---------------------------------------------------------------------------
# Error handling tests
# ---------------------------------------------------------------------------

def test_embed_type_error(embedder) -> None:
    """embed() raises TypeError when given a non-string."""
    with pytest.raises(TypeError):
        embedder.embed(42)  # type: ignore[arg-type]


def test_embed_batch_type_error_not_list(embedder) -> None:
    """embed_batch() raises TypeError when given a non-list."""
    with pytest.raises(TypeError):
        embedder.embed_batch("not a list")  # type: ignore[arg-type]


def test_embed_batch_type_error_non_string_element(embedder) -> None:
    """embed_batch() raises TypeError when any element is not a string."""
    with pytest.raises(TypeError):
        embedder.embed_batch(["valid", 99])  # type: ignore[list-item]


def test_embed_batch_invalid_batch_size(embedder) -> None:
    """embed_batch() raises ValueError when batch_size < 1."""
    with pytest.raises(ValueError):
        embedder.embed_batch(["text"], batch_size=0)


def test_embed_batch_empty_list(embedder) -> None:
    """embed_batch() returns shape (0, 384) for an empty input list."""
    result = embedder.embed_batch([])
    assert result.shape == (0, 384)
    assert result.dtype == np.float32
