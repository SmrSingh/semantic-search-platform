"""
embedder.py
-----------
Module responsibilities:
  - Wrap ``sentence-transformers`` to produce dense text embeddings.
  - L2-normalise every output vector so dot product == cosine similarity.
  - Support both single-string and batch encoding.
  - Expose a stable ``Embedder`` class that is instantiated once at startup
    and shared across all requests via ``app.state``.

Model choice — ``sentence-transformers/all-MiniLM-L6-v2``:
  - 384-dimensional output — compact but high quality.
  - Trained on > 1 B sentence pairs with contrastive (MultipleNegativesRanking) loss.
  - Captures paraphrase equivalence — essential for a semantic cache.
  - ~80 MB on disk, < 5 s load time on CPU.
  - Apache 2.0 licence — safe for production use.
  - Outperforms ``bge-small-en`` on semantic similarity benchmarks while
    remaining similarly sized.

L2 normalisation rationale:
  Storing and comparing normalised vectors means FAISS's ``METRIC_INNER_PRODUCT``
  equals cosine similarity.  The same property allows the cache to use a plain
  ``numpy.dot`` for similarity without extra division.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import List

import numpy as np
import tqdm as tqdm_lib
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level constants (may be overridden via environment variables)
# ---------------------------------------------------------------------------

EMBED_MODEL_NAME: str = os.getenv(
    "EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
)
"""HuggingFace model identifier.  Override with EMBED_MODEL_NAME env var."""

EMBED_BATCH_SIZE: int = int(os.getenv("EMBED_BATCH_SIZE", "256"))
"""Number of texts encoded per forward pass.  Tune to available RAM / VRAM."""

EMBED_DIM: int = 384
"""Output dimensionality of the chosen model.  Update if model is swapped."""


# ---------------------------------------------------------------------------
# Embedder class
# ---------------------------------------------------------------------------

class Embedder:
    """Wraps a SentenceTransformer model to produce L2-normalised embeddings.

    Intended to be used as a singleton — create one instance at application
    startup and reuse it for every query.

    Attributes
    ----------
    model_name:
        The HuggingFace / sentence-transformers model identifier.
    _model:
        The loaded ``SentenceTransformer`` instance (private).

    Examples
    --------
    >>> embedder = Embedder()
    >>> vec = embedder.embed("space shuttle launch")
    >>> vec.shape
    (384,)
    >>> vecs = embedder.embed_batch(["query one", "query two"])
    >>> vecs.shape
    (2, 384)
    """

    def __init__(self, model_name: str = EMBED_MODEL_NAME) -> None:
        """Load the SentenceTransformer model.

        Parameters
        ----------
        model_name:
            Model identifier passed to ``SentenceTransformer()``.
            Downloaded to the HuggingFace cache on first use.

        Raises
        ------
        RuntimeError
            If the model cannot be loaded (network unavailable, bad name, etc.).
        """
        self.model_name = model_name
        logger.info("Loading embedding model: %s", model_name)
        try:
            self._model = SentenceTransformer(model_name)
        except Exception as exc:  # broad catch: OSError, HTTPError, ValueError …
            raise RuntimeError(
                f"Failed to load embedding model '{model_name}': {exc}"
            ) from exc
        device: str = self._model.device.type
        logger.info("Embedder ready — model=%s  device=%s", model_name, device)

    # ------------------------------------------------------------------

    def embed(self, text: str) -> np.ndarray:
        """Encode a single string to a normalised embedding vector.

        Parameters
        ----------
        text:
            Input string.  May be a raw query or a cleaned document.

        Returns
        -------
        np.ndarray
            Float32 array of shape ``(EMBED_DIM,)`` with unit L2 norm.

        Raises
        ------
        TypeError
            If *text* is not a string.

        Notes
        -----
        Delegates to :meth:`embed_batch` with a single-element list to
        avoid code duplication.
        """
        if not isinstance(text, str):
            raise TypeError(f"embed() expects a str, got {type(text).__name__}")
        return self.embed_batch([text])[0]

    # ------------------------------------------------------------------

    def embed_batch(
        self,
        texts: List[str],
        batch_size: int = EMBED_BATCH_SIZE,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode a list of strings to a matrix of normalised embeddings.

        Parameters
        ----------
        texts:
            Input strings.  Empty strings are accepted but return a zero
            vector (which after normalisation becomes NaN — callers should
            filter empty texts upstream).
        batch_size:
            Number of texts per forward pass.  Defaults to
            :data:`EMBED_BATCH_SIZE`.
        show_progress:
            If ``True``, display a ``tqdm`` progress bar.  Useful during
            the offline build pipeline for large corpora.

        Returns
        -------
        np.ndarray
            Float32 array of shape ``(len(texts), EMBED_DIM)`` where every
            row has unit L2 norm.

        Raises
        ------
        TypeError
            If *texts* is not a list or any element is not a string.
        ValueError
            If *batch_size* is less than 1.
        """
        if not isinstance(texts, list):
            raise TypeError(f"embed_batch() expects a list, got {type(texts).__name__}")
        if not all(isinstance(t, str) for t in texts):
            raise TypeError("All elements of 'texts' must be strings.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if not texts:
            return np.empty((0, EMBED_DIM), dtype=np.float32)

        if show_progress:
            # Explicit outer loop so tqdm writes to sys.stdout (visible in
            # PowerShell and piped environments).  SentenceTransformer's own
            # show_progress_bar is disabled to prevent a duplicate bar.
            chunks = range(0, len(texts), batch_size)
            all_vecs: List[np.ndarray] = []
            for i in tqdm_lib.tqdm(
                chunks,
                total=len(chunks),
                desc=f"Embedding [{len(texts):,} docs]",
                unit="batch",
                file=sys.stdout,
                dynamic_ncols=True,
                ncols=80,
            ):
                chunk = texts[i : i + batch_size]
                vecs = self._model.encode(
                    chunk,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
                all_vecs.append(vecs.astype(np.float32))
            return np.vstack(all_vecs)

        # No progress display — single call is slightly faster.
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return vectors.astype(np.float32)
