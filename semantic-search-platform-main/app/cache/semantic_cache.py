"""
semantic_cache.py
-----------------
Module responsibilities:
  - Cache the results of semantic search queries so that near-duplicate or
    paraphrased queries return instantly without touching the FAISS index.
  - Detect semantic equivalence using cosine similarity on L2-normalised
    embedding vectors — no string matching.
  - Organise cached entries in per-cluster buckets to keep lookup cost
    sub-linear in cache size.
  - Evict entries that exceed a configurable TTL or when the cache is full.
  - Track and expose hit/miss statistics for monitoring and threshold tuning.

This module is implemented **from first principles** — no Redis, memcached, or
external caching library is used.  The entire implementation is a plain Python
object backed by a ``list`` and a ``dict`` of bucket lists.

Cache lookup algorithm::

    1.  embed(query)              → q_vec  (L2-normalised)
    2.  get_dominant_cluster(q_vec) → bucket_id
    3.  for entry in cluster_index[bucket_id]:
            if expired(entry):  evict and skip
            sim = dot(q_vec, entry.embedding)   # cosine (both normalised)
            if sim >= threshold:
                hit_count += 1
                return entry
    4.  miss_count += 1
    5.  return None

Threshold guidance:
  ==================  =========================================================
  Threshold           Effect
  ==================  =========================================================
  0.75                Aggressive — high hit rate; risk of semantically adjacent
                      but topically different queries sharing a cached result.
  0.80                Balanced — recommended for exploratory use.
  **0.85**            **Default** — reliable without being overly strict.
  0.90                Strict — only near-identical phrasings hit.
  ==================  =========================================================
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CACHE_THRESHOLD: float = float(os.getenv("CACHE_THRESHOLD", "0.85"))
"""Minimum cosine similarity for a cache hit.  Configurable via env var."""

CACHE_TTL_SECONDS: int = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
"""Seconds before a cache entry is considered stale (0 = no TTL)."""

CACHE_MAX_ENTRIES: int = int(os.getenv("CACHE_MAX_ENTRIES", "1000"))
"""Maximum total entries before oldest are evicted (0 = unlimited)."""


# ---------------------------------------------------------------------------
# CacheEntry dataclass
# ---------------------------------------------------------------------------

@dataclass
class CacheEntry:
    """A single record stored in the semantic cache.

    Attributes
    ----------
    query_text:
        The original query string that produced this entry.
    embedding:
        L2-normalised embedding of ``query_text``, shape ``(384,)``.
        Stored so cosine similarity can be computed with a dot product.
    result:
        The list of top-k document dicts returned by :meth:`VectorDB.search`.
    dominant_cluster:
        The cluster ID used to route this entry to its bucket.  Lookup
        restricts comparison to the same bucket for efficiency.
    timestamp:
        Unix timestamp of insertion.  Used for TTL eviction.
    """

    query_text: str
    embedding: np.ndarray          # shape (384,), L2-normalised
    result: List[dict]
    dominant_cluster: int
    timestamp: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# SemanticCache class
# ---------------------------------------------------------------------------

class SemanticCache:
    """From-first-principles semantic cache with cluster-bucketed lookup.

    Internal storage
    ----------------
    - ``_entries``: flat ``List[CacheEntry]`` — authoritative store, ordered
      by insertion time for LRU eviction.
    - ``_cluster_index``: ``Dict[int, List[CacheEntry]]`` — maps cluster ID
      to the ``CacheEntry`` objects in that bucket.  Allows O(bucket_size)
      lookup without scanning the whole cache.
    - ``_hit_count``, ``_miss_count``: monotonic counters.

    Examples
    --------
    >>> cache = SemanticCache(threshold=0.85)
    >>> cache.add("space shuttle", vec, results, dominant_cluster=7)
    >>> hit = cache.lookup(similar_vec, dominant_cluster=7)
    >>> hit is not None
    True
    >>> cache.stats()
    {'total_entries': 1, 'hit_count': 1, 'miss_count': 0, 'hit_rate': 1.0}
    """

    def __init__(
        self,
        threshold: float = CACHE_THRESHOLD,
        ttl: int = CACHE_TTL_SECONDS,
        max_entries: int = CACHE_MAX_ENTRIES,
    ) -> None:
        """Initialise an empty semantic cache.

        Parameters
        ----------
        threshold:
            Cosine similarity required to classify a lookup as a hit.
        ttl:
            Entry lifetime in seconds.  ``0`` disables TTL expiry.
        max_entries:
            Hard capacity limit.  ``0`` means unlimited.  When the limit is
            reached, the oldest entry is evicted before the new one is inserted.

        TODO (Step 6):
            Store ``self.threshold``, ``self.ttl``, ``self.max_entries``.
            Initialise ``self._entries: List[CacheEntry] = []``.
            Initialise ``self._cluster_index: Dict[int, List[int]] = {}``.
            Set ``self._hit_count = 0`` and ``self._miss_count = 0``.
        """
        self.threshold = threshold
        self.ttl = ttl
        self.max_entries = max_entries
        self._entries: List[CacheEntry] = []
        # Maps cluster_id → list of CacheEntry objects in that bucket.
        # Restricting lookup to a single cluster keeps comparison cost
        # proportional to bucket size rather than total cache size.
        self._cluster_index: Dict[int, List[CacheEntry]] = {}
        self._hit_count: int = 0
        self._miss_count: int = 0

    # ------------------------------------------------------------------

    def add(
        self,
        query_text: str,
        embedding: np.ndarray,
        result: List[dict],
        dominant_cluster: int,
    ) -> None:
        """Insert a new entry into the cache.

        Parameters
        ----------
        query_text:
            Original query string for debugging / ``matched_query`` field.
        embedding:
            L2-normalised query vector, shape ``(384,)``.
        result:
            Top-k document dicts from the vector search.
        dominant_cluster:
            Cluster bucket to file this entry under.

        Notes
        -----
        - If ``max_entries > 0`` and the cache is at capacity, the oldest
          entry is evicted before inserting the new one.  The cluster index
          is updated accordingly.
        - Duplicate insertion (same ``query_text``) is not explicitly
          prevented; near-duplicate suppression is handled at lookup time.

        TODO (Step 6):
            1. If at capacity: pop ``self._entries[0]``, remove its index
               from ``self._cluster_index``.
            2. Append a new ``CacheEntry`` to ``self._entries``.
            3. Record the new entry's list index in
               ``self._cluster_index[dominant_cluster]``.
            4. Log at DEBUG level.
        """
        # ── Capacity eviction: remove the oldest entry (FIFO / LRU) ──────────
        # Keeps memory bounded when max_entries is set. O(n) removal from the
        # flat list is acceptable for the expected cache sizes (≤ 1000 entries).
        if self.max_entries > 0 and len(self._entries) >= self.max_entries:
            oldest = self._entries.pop(0)
            bucket = self._cluster_index.get(oldest.dominant_cluster, [])
            try:
                bucket.remove(oldest)
            except ValueError:
                pass  # already evicted by TTL during a previous lookup
            logger.debug(
                "Cache capacity eviction: removed '%s' (cluster %d)",
                oldest.query_text, oldest.dominant_cluster,
            )

        # ── Insert new entry ──────────────────────────────────────────────────
        entry = CacheEntry(
            query_text=query_text,
            embedding=embedding,
            result=result,
            dominant_cluster=dominant_cluster,
        )
        self._entries.append(entry)
        self._cluster_index.setdefault(dominant_cluster, []).append(entry)
        logger.debug(
            "Cache add: '%s' → cluster %d  (total=%d)",
            query_text, dominant_cluster, len(self._entries),
        )

    # ------------------------------------------------------------------

    def lookup(
        self,
        embedding: np.ndarray,
        dominant_cluster: int,
    ) -> Optional[Tuple[CacheEntry, float]]:
        """Search for a semantically similar cached query.

        Parameters
        ----------
        embedding:
            L2-normalised query vector to look up, shape ``(384,)``.
        dominant_cluster:
            Restricts the search to this cluster's bucket.

        Returns
        -------
        Optional[Tuple[CacheEntry, float]]
            ``(entry, cosine_similarity)`` if a hit is found,
            ``None`` on a miss.  Always the **best** (highest-similarity)
            hit in the bucket above the threshold.

        Notes
        -----
        - Expired entries (age > ``self.ttl``) encountered during scanning
          are evicted lazily and excluded from consideration.
        - Updates ``self._hit_count`` or ``self._miss_count``.

        TODO (Step 6):
            1. Look up ``indices = self._cluster_index.get(dominant_cluster, [])``.
            2. Iterate entries using those indices.
            3. Skip expired entries; remove them from the bucket and
               ``self._entries``.
            4. Compute ``sim = float(np.dot(embedding, entry.embedding))``.
            5. Track best ``(entry, sim)``.
            6. After the loop: if ``best_sim >= self.threshold``,
               increment ``_hit_count`` and return ``(best_entry, best_sim)``.
            7. Otherwise increment ``_miss_count`` and return ``None``.
        """
        now = time.time()
        bucket: List[CacheEntry] = self._cluster_index.get(dominant_cluster, [])

        best_entry: Optional[CacheEntry] = None
        best_sim: float = -1.0
        expired: List[CacheEntry] = []

        for entry in bucket:
            # ── TTL check ────────────────────────────────────────────────────
            # Lazy eviction: mark expired entries during the scan, remove them
            # after the loop so we never mutate the list we are iterating over.
            if self.ttl > 0 and (now - entry.timestamp) > self.ttl:
                expired.append(entry)
                continue

            # ── Cosine similarity via dot product ────────────────────────────
            # Both vectors are L2-normalised so dot product == cosine similarity.
            sim = float(np.dot(embedding, entry.embedding))
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        # ── Evict expired entries found during this scan ──────────────────────
        for stale in expired:
            bucket.remove(stale)
            try:
                self._entries.remove(stale)
            except ValueError:
                pass

        # ── Return hit or miss ────────────────────────────────────────────────
        if best_entry is not None and best_sim >= self.threshold:
            self._hit_count += 1
            logger.debug(
                "Cache HIT  sim=%.4f cluster=%d  matched='%s'",
                best_sim, dominant_cluster, best_entry.query_text,
            )
            return best_entry, best_sim

        self._miss_count += 1
        logger.debug("Cache MISS  cluster=%d", dominant_cluster)
        return None

    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Flush all entries and reset all counters.

        TODO (Step 6):
            Clear ``self._entries``, ``self._cluster_index``.
            Reset ``self._hit_count = 0``, ``self._miss_count = 0``.
            Log at INFO level.
        """
        self._entries.clear()
        self._cluster_index.clear()
        self._hit_count = 0
        self._miss_count = 0
        logger.info("SemanticCache cleared.")

    # ------------------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        """Return current cache performance statistics.

        Returns
        -------
        Dict[str, Any]
            Keys: ``total_entries``, ``hit_count``, ``miss_count``,
            ``hit_rate`` (float, 0.0 if no requests yet),
            ``threshold``, ``ttl``, ``max_entries``.

        TODO (Step 6):
            Compute ``total = hit + miss``.
            ``hit_rate = hit / total if total > 0 else 0.0``.
            Return the full stats dict.
        """
        total = self._hit_count + self._miss_count
        return {
            "total_entries": len(self._entries),
            "hit_count": self._hit_count,
            "miss_count": self._miss_count,
            "hit_rate": self._hit_count / total if total > 0 else 0.0,
            "threshold": self.threshold,
            "ttl": self.ttl,
            "max_entries": self.max_entries,
        }
