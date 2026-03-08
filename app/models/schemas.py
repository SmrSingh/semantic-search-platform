"""
schemas.py
----------
Module responsibilities:
  - Define all Pydantic v2 request and response models for the FastAPI layer.
  - Provide automatic input validation (Pydantic raises ``422 Unprocessable
    Entity`` for malformed requests before the route handler is called).
  - Power the auto-generated OpenAPI / Swagger UI documentation via field
    descriptions and example values.
  - Control serialisation — response models expose only the fields the API
    contract promises, preventing accidental leakage of internal state.

Model overview::

    ┌─────────────────────┐     ┌──────────────────────────────┐
    │   REQUEST           │     │   RESPONSE                   │
    ├─────────────────────┤     ├──────────────────────────────┤
    │ QueryRequest        │     │ DocumentResult               │
    │   .query: str       │     │   .id, .text, .label, .score │
    │   .k: int (1-50)    │     ├──────────────────────────────┤
    └─────────────────────┘     │ QueryResponse                │
                                │   .query, .cache_hit, …      │
                                ├──────────────────────────────┤
                                │ CacheStatsResponse           │
                                │   .total_entries, .hit_rate  │
                                ├──────────────────────────────┤
                                │ HealthResponse               │
                                │   .status, .version          │
                                └──────────────────────────────┘
"""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    """Request body for ``POST /query``.

    TODO (Step 8):
        Keep this definition as-is — no implementation work needed beyond
        confirming the imports resolve after Steps 3-7 are complete.
    """

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Natural language search query",
        examples=["What are the latest developments in space exploration?"],
    )
    k: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of documents to return (1–50)",
    )


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class DocumentResult(BaseModel):
    """A single document returned within a :class:`QueryResponse`.

    TODO (Step 8):
        Keep as-is; populated from VectorDB search results in the service layer.
    """

    id: int = Field(description="Document ID (0-based index in the corpus)")
    text: str = Field(description="Cleaned document body (truncated for readability)")
    label: str = Field(description="Original newsgroup category label")
    score: float = Field(
        description="Cosine similarity score (0.0–1.0) relative to the query"
    )


class QueryResponse(BaseModel):
    """Response body for ``POST /query``.

    Fields are always present; ``matched_query`` and ``similarity_score`` are
    ``None`` on a cache miss.

    TODO (Step 8):
        Keep as-is; serialised from :class:`~app.services.query_service.QueryResult`
        in ``routes.py``.
    """

    query: str = Field(description="The original query submitted by the user")
    cache_hit: bool = Field(
        description="``true`` if the result was served from the semantic cache"
    )
    matched_query: Optional[str] = Field(
        default=None,
        description="The cached query that triggered the hit (null on miss)",
    )
    similarity_score: Optional[float] = Field(
        default=None,
        description="Cosine similarity to the matched cached query (null on miss)",
    )
    top_documents: List[DocumentResult] = Field(
        description="Ranked list of matching documents"
    )
    dominant_cluster: int = Field(
        description="Cluster with the highest GMM posterior probability for this query"
    )
    cluster_probs: Dict[str, float] = Field(
        description="Full probability distribution over all clusters {cluster_id: prob}"
    )


class CacheStatsResponse(BaseModel):
    """Response body for ``GET /cache/stats``.

    TODO (Step 8):
        Keep as-is; populated from :meth:`~app.cache.semantic_cache.SemanticCache.stats`.
    """

    total_entries: int = Field(description="Current number of entries in the cache")
    hit_count: int = Field(description="Cumulative number of cache hits since startup")
    miss_count: int = Field(description="Cumulative number of cache misses since startup")
    hit_rate: float = Field(
        description="hit_count / (hit_count + miss_count); 0.0 if no requests yet"
    )
    threshold: float = Field(description="Configured cosine similarity threshold")
    ttl: int = Field(description="Configured entry TTL in seconds (0 = no expiry)")
    max_entries: int = Field(
        description="Configured capacity limit (0 = unlimited)"
    )


class HealthResponse(BaseModel):
    """Response body for ``GET /health``.

    TODO (Step 8):
        Keep as-is.
    """

    status: str = Field(description="\"ok\" when the server is ready")
    version: str = Field(description="Application version string")
