"""
vectordb.py
-----------
Module responsibilities:
  - Store document embeddings in a FAISS index for fast approximate nearest-
    neighbour retrieval.
  - Map FAISS integer IDs back to full document metadata (text, label, id).
  - Persist the index and the ID→doc map to disk so the server restarts
    instantly without re-embedding.
  - Expose a clean ``search(query_embedding, k)`` interface used by
    :class:`~app.services.query_service.QueryService`.

FAISS index choice — ``IndexIVFFlat`` with ``METRIC_INNER_PRODUCT``:
  - **IVF structure**: partitions the embedding space into ``nlist`` Voronoi
    cells.  At search time only ``nprobe`` cells are visited, making retrieval
    sub-linear in corpus size (O(N / nlist * nprobe)).
  - **Inner product metric**: because all vectors are L2-normalised,
    ``inner_product(a, b) == cosine_similarity(a, b)``.  No post-processing needed.
  - **FlatIP quantiser**: the IVF centroids are stored exactly (Flat) so
    quantisation error is zero.  The approximation comes only from cell pruning.

Thread safety:
  After :meth:`VectorDB.index_documents` completes, the index is read-only.
  FAISS search calls are safe to call from multiple coroutines concurrently.
"""

from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NLIST: int = int(os.getenv("FAISS_NLIST", "100"))
"""Number of Voronoi cells (IVF partitions).  Higher = faster search, lower recall."""

NPROBE: int = int(os.getenv("FAISS_NPROBE", "10"))
"""Cells visited per query.  Higher = better recall, slower search."""

EMBEDDING_DIM: int = 384
"""Dimensionality of input vectors.  Must match the Embedder model output."""

FAISS_INDEX_NAME: str = "faiss.index"
"""Filename for the serialised FAISS index."""

DOCS_PICKLE_NAME: str = "docs.pkl"
"""Filename for the serialised document metadata list."""

DEFAULT_ARTIFACTS_DIR: Path = Path(__file__).resolve().parents[2] / "artifacts"


# ---------------------------------------------------------------------------
# VectorDB class
# ---------------------------------------------------------------------------

class VectorDB:
    """FAISS-backed vector database for document similarity search.

    Lifecycle
    ---------
    **Build time** (offline)::

        vdb = VectorDB()
        vdb.index_documents(embeddings, docs)
        vdb.save()

    **Serve time** (startup)::

        vdb = VectorDB()
        vdb.load()  # fast — reads from disk
        results = vdb.search(query_vec, k=10)

    Attributes
    ----------
    artifacts_dir:
        Directory for persisted index files.
    _index:
        The FAISS ``IndexIVFFlat`` instance (``None`` until :meth:`index_documents`
        or :meth:`load` is called).
    _docs:
        List of document dicts in insertion order.  Position ``i`` corresponds
        to FAISS internal ID ``i``.
    """

    def __init__(self, artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> None:
        """Initialise an empty VectorDB.

        Parameters
        ----------
        artifacts_dir:
            Directory where ``faiss.index`` and ``docs.pkl`` are stored.
            Created automatically by :meth:`save` if absent.

        TODO (Step 4):
            Set ``self.artifacts_dir``, ``self._index = None``,
            ``self._docs: List[dict] = []``.
        """
        self.artifacts_dir = artifacts_dir
        self._index: Optional[Any] = None  # faiss.IndexIVFFlat, set by index_documents/load
        self._docs: List[dict] = []        # parallel to FAISS internal IDs

    # ------------------------------------------------------------------

    def index_documents(
        self, embeddings: np.ndarray, docs: List[dict]
    ) -> None:
        """Train and populate the FAISS index with document embeddings.

        Parameters
        ----------
        embeddings:
            Float32 array of shape ``(N, EMBEDDING_DIM)``, L2-normalised.
        docs:
            Parallel list of document dicts.  ``docs[i]`` describes the
            document whose embedding is ``embeddings[i]``.

        Notes
        -----
        - A ``IndexFlatIP`` quantiser is created first and used to train
          the ``IndexIVFFlat``.
        - Training requires at least ``nlist`` vectors; an informative
          ``ValueError`` is raised otherwise.
        - After training, all vectors are added in a single batch.

        Raises
        ------
        ValueError
            If the corpus is too small to train the IVF index (need >= ``NLIST``
            vectors; ``NLIST`` defaults to 100).
        TypeError
            If *embeddings* is not a float32 array.
        """
        import faiss  # imported lazily — not available at module level in all envs

        if not isinstance(embeddings, np.ndarray) or embeddings.dtype != np.float32:
            raise TypeError("embeddings must be a float32 numpy array.")
        n_docs = len(embeddings)
        if n_docs < NLIST:
            raise ValueError(
                f"Need at least {NLIST} documents to train the IVFFlat index, "
                f"got {n_docs}.  Reduce FAISS_NLIST or add more documents."
            )
        if len(docs) != n_docs:
            raise ValueError(
                f"embeddings and docs must have the same length "
                f"({n_docs} vs {len(docs)})."
            )

        # IndexFlatIP is the quantiser (coarse centroid store) — it holds the
        # IVF cell centroids exactly (no lossy compression), so recall is only
        # limited by how many cells we probe, not by quantisation error.
        quantiser = faiss.IndexFlatIP(EMBEDDING_DIM)

        # IndexIVFFlat partitions the space into NLIST Voronoi cells.  At query
        # time we only search NPROBE cells, giving O(N * NPROBE / NLIST) cost.
        self._index = faiss.IndexIVFFlat(
            quantiser, EMBEDDING_DIM, NLIST, faiss.METRIC_INNER_PRODUCT
        )

        logger.info("Training FAISS index on %d vectors (%d cells) …", n_docs, NLIST)
        self._index.train(embeddings)
        self._index.add(embeddings)
        self._index.nprobe = NPROBE  # controls recall vs. speed at search time
        self._docs = list(docs)
        logger.info(
            "FAISS index built — %d vectors, nlist=%d, nprobe=%d",
            self._index.ntotal, NLIST, NPROBE,
        )

    # ------------------------------------------------------------------

    def search(
        self, query_embedding: np.ndarray, k: int = 10
    ) -> List[dict]:
        """Find the ``k`` most similar documents to ``query_embedding``.

        Parameters
        ----------
        query_embedding:
            Float32 array of shape ``(EMBEDDING_DIM,)`` or ``(1, EMBEDDING_DIM)``.
            Must be L2-normalised (same invariant as stored embeddings).
        k:
            Number of results to return.  Capped at corpus size.

        Returns
        -------
        List[dict]
            Each element is a copy of the matched document dict with an extra
            ``"score"`` key containing the cosine similarity (float, 0–1).
            Ordered by descending similarity score.

        Raises
        ------
        RuntimeError
            If the index has not been built or loaded yet.

        """
        if self._index is None:
            raise RuntimeError(
                "VectorDB index is not initialised. "
                "Call index_documents() or load() first."
            )

        # Ensure (1, D) shape — FAISS search always expects a 2-D matrix.
        q = np.asarray(query_embedding, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)

        # Cap k at corpus size to avoid FAISS returning -1 sentinels for all.
        k = min(k, self._index.ntotal)

        distances, indices = self._index.search(q, k)

        results: List[dict] = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx == -1:  # FAISS uses -1 when fewer than k neighbours exist
                continue
            doc = self._docs[idx]
            results.append({**doc, "score": float(dist)})

        # Results are already ordered by descending inner product (== cosine)
        # because FAISS sorts by descending score for METRIC_INNER_PRODUCT.
        return results

    # ------------------------------------------------------------------

    def save(self) -> None:
        """Persist the FAISS index and document list to ``artifacts_dir``.

        Creates ``artifacts_dir`` if it does not exist.

        Raises
        ------
        RuntimeError
            If called before the index has been built.
        """
        import faiss

        if self._index is None:
            raise RuntimeError("Cannot save — index has not been built yet.")

        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        index_path = self.artifacts_dir / FAISS_INDEX_NAME
        docs_path = self.artifacts_dir / DOCS_PICKLE_NAME

        faiss.write_index(self._index, str(index_path))
        logger.info("FAISS index saved to %s", index_path)

        with docs_path.open("wb") as fh:
            pickle.dump(self._docs, fh, protocol=4)
        logger.info("Document store saved to %s (%d docs)", docs_path, len(self._docs))

    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load the FAISS index and document list from ``artifacts_dir``.

        Raises
        ------
        FileNotFoundError
            If ``faiss.index`` or ``docs.pkl`` is missing.  Run
            ``python scripts/build_index.py`` first.

        """
        import faiss

        index_path = self.artifacts_dir / FAISS_INDEX_NAME
        docs_path = self.artifacts_dir / DOCS_PICKLE_NAME

        if not index_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found at '{index_path}'. "
                "Run 'python scripts/build_index.py' to build it."
            )
        if not docs_path.exists():
            raise FileNotFoundError(
                f"Document store not found at '{docs_path}'. "
                "Run 'python scripts/build_index.py' to build it."
            )

        self._index = faiss.read_index(str(index_path))
        self._index.nprobe = NPROBE  # restore runtime search parameter
        logger.info("FAISS index loaded from %s (%d vectors)", index_path, self._index.ntotal)

        with docs_path.open("rb") as fh:
            self._docs = pickle.load(fh)  # noqa: S301 — trusted local artifact
        logger.info("Document store loaded — %d documents", len(self._docs))
