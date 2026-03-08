"""
query_service.py
----------------
Module responsibilities:
  - Orchestrate the end-to-end query processing pipeline, wiring together
    the Embedder, VectorDB, FuzzyClusterer, and SemanticCache.
  - Act as the single point of entry for all query logic so that the FastAPI
    layer stays thin (validation + serialisation only).
  - Be stateless with respect to individual requests — all mutable state
    lives in :class:`~app.cache.semantic_cache.SemanticCache` and is injected
    at construction.

Pipeline (per request)::

    user query (str)
         │
         ▼
    1.  embedder.embed(query)          → q_vec  (384-d, normalised)
         │
         ▼
    2.  clusterer.assign(q_vec)        → cluster_probs  Dict[int, float]
        clusterer.get_dominant_cluster → dominant_cluster  int
         │
         ▼
    3.  cache.lookup(q_vec, dominant_cluster)
         │
    ┌────┴─────────────────────────────────────┐
    │ HIT  (cosine ≥ threshold)                │ MISS
    │  return QueryResult(cache_hit=True, …)   │
    └──────────────────────────────────────────┘  │
                                                  ▼
                                    4. vectordb.search(q_vec, k)
                                                  │
                                    5. cache.add(query, q_vec, result, cluster)
                                                  │
                                    6. return QueryResult(cache_hit=False, …)

Design decisions:
  - Constructor injection of all four dependencies — makes the service easy
    to unit-test by substituting mocks.
  - CPU-bound calls are synchronous; the FastAPI route wraps ``query()`` in
    ``asyncio.run_in_executor`` to avoid blocking the event loop.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    # Avoid circular imports at runtime; types are only needed for static analysis
    from app.embeddings.embedder import Embedder
    from app.vector_store.vectordb import VectorDB
    from app.clustering.fuzzy_cluster import FuzzyClusterer
    from app.cache.semantic_cache import SemanticCache

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# QueryResult dataclass
# ---------------------------------------------------------------------------

@dataclass
class QueryResult:
    """Structured result returned by :meth:`QueryService.query`.

    Attributes
    ----------
    query:
        The original query string submitted by the user.
    cache_hit:
        ``True`` if the result was served from the semantic cache.
    matched_query:
        The cached query string that produced the hit (``None`` on miss).
    similarity_score:
        Cosine similarity between the incoming query and the matched cached
        query (``None`` on miss).
    top_documents:
        Ranked list of matching documents.  Each element is a dict with
        keys ``id``, ``text``, ``original_label``, ``score``.
    dominant_cluster:
        The cluster ID with the highest GMM posterior probability for this
        query — useful for debugging and cluster analysis.
    cluster_probs:
        Full probability distribution over all K clusters.
    """

    query: str
    cache_hit: bool
    matched_query: Optional[str]
    similarity_score: Optional[float]
    top_documents: List[dict]
    dominant_cluster: int
    cluster_probs: Dict[int, float]


# ---------------------------------------------------------------------------
# QueryService class
# ---------------------------------------------------------------------------

class QueryService:
    """Orchestrates the full query processing pipeline.

    Parameters
    ----------
    embedder:
        :class:`~app.embeddings.embedder.Embedder` instance.
    vectordb:
        :class:`~app.vector_store.vectordb.VectorDB` instance with a loaded index.
    clusterer:
        :class:`~app.clustering.fuzzy_cluster.FuzzyClusterer` instance with a
        loaded model.
    cache:
        :class:`~app.cache.semantic_cache.SemanticCache` instance (mutable,
        shared across requests).

    Examples
    --------
    >>> service = QueryService(embedder, vectordb, clusterer, cache)
    >>> result = service.query("space exploration news", k=5)
    >>> result.cache_hit
    False
    >>> result2 = service.query("news about space exploration", k=5)
    >>> result2.cache_hit  # near-duplicate → cache hit
    True
    """

    def __init__(
        self,
        embedder: "Embedder",
        vectordb: "VectorDB",
        clusterer: "FuzzyClusterer",
        cache: "SemanticCache",
    ) -> None:
        """Store injected dependencies.

        TODO (Step 7):
            Assign ``self.embedder``, ``self.vectordb``,
            ``self.clusterer``, ``self.cache``.
            Log initialisation at INFO level.
        """
        self.embedder = embedder
        self.vectordb = vectordb
        self.clusterer = clusterer
        self.cache = cache
        logger.info("QueryService initialised.")

    # ------------------------------------------------------------------

    def query(self, text: str, k: int = 10) -> QueryResult:
        """Execute the full query pipeline and return a structured result.

        Parameters
        ----------
        text:
            Natural language query string from the user.  Non-empty.
        k:
            Maximum number of documents to return (1 – 50).

        Returns
        -------
        QueryResult
            Fully populated result including cache metadata and top documents.

        Raises
        ------
        ValueError
            If ``text`` is empty or ``k`` is out of range.
        RuntimeError
            If the vector DB or cluster model is not loaded.

        TODO (Step 7):
            1. Validate ``text`` and ``k``.
            2. ``q_vec = self.embedder.embed(text)``.
            3. ``cluster_probs = self.clusterer.assign(q_vec)``.
            4. ``dominant = self.clusterer.get_dominant_cluster(q_vec)``.
            5. ``hit = self.cache.lookup(q_vec, dominant)``.
            6. If hit:
                   return QueryResult(cache_hit=True,
                                      matched_query=hit[0].query_text,
                                      similarity_score=hit[1],
                                      top_documents=hit[0].result, …).
            7. ``docs = self.vectordb.search(q_vec, k)``.
            8. ``self.cache.add(text, q_vec, docs, dominant)``.
            9. return QueryResult(cache_hit=False, top_documents=docs, …).
        """
        # ── 1. Input validation ─────────────────────────────────────────────────
        if not text or not text.strip():
            raise ValueError("Query text must not be empty.")
        if not (1 <= k <= 50):
            raise ValueError(f"k must be between 1 and 50, got {k}.")

        logger.debug("Query: '%s'  k=%d", text, k)

        # ── 2. Embed the query ────────────────────────────────────────────────
        q_vec: np.ndarray = self.embedder.embed(text)

        # ── 3 & 4. Cluster assignment ───────────────────────────────────────────
        # assign() returns the full soft distribution; get_dominant_cluster()
        # returns the argmax.  Both are cheap (PCA transform + predict_proba).
        cluster_probs: Dict[int, float] = self.clusterer.assign(q_vec)
        dominant: int = self.clusterer.get_dominant_cluster(q_vec)

        # ── 5. Cache lookup ───────────────────────────────────────────────────
        # Restricting lookup to the dominant cluster keeps this O(bucket_size)
        # rather than O(total_cache_size).
        hit = self.cache.lookup(q_vec, dominant)

        # ── 6. Cache HIT path ────────────────────────────────────────────────
        if hit is not None:
            cached_entry, sim = hit
            logger.debug(
                "Cache HIT  sim=%.4f  matched='%s'", sim, cached_entry.query_text
            )
            return QueryResult(
                query=text,
                cache_hit=True,
                matched_query=cached_entry.query_text,
                similarity_score=sim,
                top_documents=cached_entry.result,
                dominant_cluster=dominant,
                cluster_probs=cluster_probs,
            )

        # ── 7. Vector search (cache MISS path) ───────────────────────────────
        docs: List[dict] = self.vectordb.search(q_vec, k)
        logger.debug("Vector search returned %d documents.", len(docs))

        # ── 8. Populate cache for future near-duplicate queries ────────────────
        self.cache.add(text, q_vec, docs, dominant)

        # ── 9. Return fresh result ───────────────────────────────────────────────
        return QueryResult(
            query=text,
            cache_hit=False,
            matched_query=None,
            similarity_score=None,
            top_documents=docs,
            dominant_cluster=dominant,
            cluster_probs=cluster_probs,
        )
