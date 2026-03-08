"""
routes.py
---------
Module responsibilities:
  - Define all FastAPI route handlers using an ``APIRouter``.
  - Keep handlers thin: validate input (Pydantic), delegate to
    :class:`~app.services.query_service.QueryService`, and serialise the response.
  - Offload CPU-bound work (embedding, FAISS, GMM) to a thread pool so the
    async event loop is never blocked.
  - Access all shared singletons via ``request.app.state`` — no module-level
    globals, which would break when multiple FastAPI ``TestClient`` instances
    are used in parallel tests.

Endpoints
---------
+--------+----------------+---------------------------------------------+
| Method | Path           | Description                                 |
+========+================+=============================================+
| POST   | /query         | Semantic search with semantic cache         |
+--------+----------------+---------------------------------------------+
| GET    | /cache/stats   | Cache performance metrics                   |
+--------+----------------+---------------------------------------------+
| DELETE | /cache         | Flush cache + reset counters                |
+--------+----------------+---------------------------------------------+
| GET    | /health        | Liveness probe                              |
+--------+----------------+---------------------------------------------+

HTTP status codes:
  - ``200`` — success
  - ``204`` — DELETE /cache (no body)
  - ``422`` — validation failure (Pydantic / FastAPI automatic)
  - ``503`` — artifacts not built (index / model missing)
  - ``500`` — unexpected internal error
"""

from __future__ import annotations

import asyncio
import logging
from functools import partial
from typing import Callable

from fastapi import APIRouter, HTTPException, Request, status
from starlette.responses import Response

from app.models.schemas import (
    CacheStatsResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    DocumentResult,
)

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _run_in_executor(func: Callable, *args) -> object:
    """Run a synchronous callable in the default thread pool.

    FastAPI's event loop must not be blocked by CPU-bound work (embedding,
    FAISS search, GMM inference).  This helper wraps such calls.

    TODO (Step 8): keep this helper as-is.
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, partial(func, *args))


# ---------------------------------------------------------------------------
# POST /query
# ---------------------------------------------------------------------------

@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Semantic search with cache",
    description=(
        "Embed the query, assign it to a fuzzy cluster, and check the semantic "
        "cache.  Returns a cached result (cache_hit=true) if a similar query was "
        "previously executed; otherwise performs a full FAISS vector search and "
        "stores the result for future hits."
    ),
)
async def query_endpoint(
    body: QueryRequest, request: Request
) -> QueryResponse:
    """Main semantic search endpoint."""
    service = request.app.state.query_service
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Search index not loaded. "
                "Run 'python scripts/build_index.py' then restart the server."
            ),
        )

    try:
        result = await _run_in_executor(service.query, body.query, body.k)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error processing query '%s'", body.query)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error.",
        ) from exc

    # Map VectorDB doc dicts to DocumentResult — original_label → label
    top_docs = [
        DocumentResult(
            id=doc["id"],
            text=doc["text"],
            label=doc.get("original_label", doc.get("label", "")),
            score=doc.get("score", 0.0),
        )
        for doc in result.top_documents
    ]

    return QueryResponse(
        query=result.query,
        cache_hit=result.cache_hit,
        matched_query=result.matched_query,
        similarity_score=result.similarity_score,
        top_documents=top_docs,
        dominant_cluster=result.dominant_cluster,
        # cluster_probs schema uses str keys for JSON compatibility
        cluster_probs={str(k): v for k, v in result.cluster_probs.items()},
    )


# ---------------------------------------------------------------------------
# GET /cache/stats
# ---------------------------------------------------------------------------

@router.get(
    "/cache/stats",
    response_model=CacheStatsResponse,
    summary="Cache statistics",
    description="Return cumulative hit/miss counts and hit rate for the semantic cache.",
)
async def cache_stats(request: Request) -> CacheStatsResponse:
    """Return semantic cache performance metrics."""
    cache = request.app.state.cache
    if cache is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Cache not initialised. Run the build pipeline first.",
        )
    return CacheStatsResponse(**cache.stats())


# ---------------------------------------------------------------------------
# DELETE /cache
# ---------------------------------------------------------------------------

@router.delete(
    "/cache",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
    response_class=Response,
    summary="Flush cache",
    description="Delete all entries from the semantic cache and reset all counters.",
)
async def clear_cache(request: Request) -> None:
    """Flush the semantic cache."""
    cache = request.app.state.cache
    if cache is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Cache not initialised. Run the build pipeline first.",
        )
    cache.clear()
    logger.info("Semantic cache flushed via DELETE /cache.")


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Liveness probe — returns HTTP 200 with status=ok when the server is ready.",
)
async def health(request: Request) -> HealthResponse:
    """Liveness probe used by Docker / load balancers."""
    # request.app.version is the version string passed to FastAPI(version=...)
    return HealthResponse(status="ok", version=request.app.version)
