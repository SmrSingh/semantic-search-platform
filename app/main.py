"""
main.py
-------
Module responsibilities:
  - Serve as the FastAPI application entry point and factory.
  - Manage the full startup / shutdown lifecycle via the ``lifespan`` context
    manager (the current FastAPI best practice — avoids deprecated ``on_event``).
  - Load all heavy, shared objects **once** at startup and attach them to
    ``app.state`` so route handlers can access them without re-loading.
  - Register the API router so all endpoints are available under the root prefix.

Startup sequence::

    1. Embedder()           — downloads model to HuggingFace cache on first run
    2. VectorDB().load()    — reads artifacts/faiss.index + artifacts/docs.pkl
    3. FuzzyClusterer().load() — reads artifacts/cluster_model.pkl + pca_model.pkl
    4. SemanticCache()      — empty in-memory cache, ready for queries
    5. QueryService(…)      — wires the four components above
    6. Attach all to app.state.*

Shutdown sequence::

    - Log final cache statistics (hit rate, total entries).
    - No disk flush needed — the cache is intentionally ephemeral.
      Clear persistence can be added later by pickling SemanticCache._entries.

Usage::

    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

State management design:
  All mutable server state lives in ``app.state`` which is a single namespace
  shared across all requests within one server process.  This means:
    - One Embedder model loaded in memory — not reloaded per request.
    - One FAISS index — all reads are concurrent-safe after build.
    - One SemanticCache — cache is persistent for the server lifetime.
  FastAPI workers share this state within the same process.  The async event
  loop is never blocked because CPU-heavy calls are dispatched to a thread
  pool via ``asyncio.run_in_executor`` in the route handlers.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from dotenv import load_dotenv
from fastapi import FastAPI

# Load .env before any module-level os.getenv() calls execute in sub-modules.
# This must happen before the component modules are imported inside lifespan().
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

APP_VERSION: str = "1.0.0"
"""Semantic versioning string — reflected in GET /health and OpenAPI docs."""


# ---------------------------------------------------------------------------
# Lifespan context manager — startup and shutdown hooks
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application-level resources across the server lifetime.

    All ``app.state.*`` assignments happen here so they are available to
    every request handler without module-level globals.

    Startup
    -------
    Loads all heavy components once and attaches them to ``app.state``.
    If the FAISS index or cluster model is missing (build pipeline not run),
    a clear error is logged and state is left as ``None`` so every request
    returns ``HTTP 503`` rather than crashing the process.

    Shutdown
    --------
    Logs final cache statistics for operational visibility.
    The cache itself is intentionally ephemeral — it resets on every restart,
    which is correct for a semantic cache (stale entries should not survive
    model or data updates).
    """
    logger.info("Starting Semantic Search Platform v%s …", APP_VERSION)

    # ------------------------------------------------------------------
    # Startup — load all components
    # ------------------------------------------------------------------
    try:
        from app.embeddings.embedder import Embedder
        from app.vector_store.vectordb import VectorDB
        from app.clustering.fuzzy_cluster import FuzzyClusterer
        from app.cache.semantic_cache import SemanticCache
        from app.services.query_service import QueryService

        # Step 1: Embedding model (~80 MB, downloaded to HuggingFace cache)
        app.state.embedder = Embedder()

        # Step 2: FAISS index (persisted by scripts/build_index.py)
        app.state.vectordb = VectorDB()
        app.state.vectordb.load()

        # Step 3: GMM + PCA cluster model (persisted by scripts/build_index.py)
        app.state.clusterer = FuzzyClusterer()
        app.state.clusterer.load()

        # Step 4: Semantic cache — starts empty, persists for server lifetime
        # This is the singleton shared across all requests.
        app.state.cache = SemanticCache()

        # Step 5: Query service wires the four components above
        app.state.query_service = QueryService(
            app.state.embedder,
            app.state.vectordb,
            app.state.clusterer,
            app.state.cache,
        )

        logger.info("All components loaded. Server ready.")

    except FileNotFoundError as exc:
        # Artifacts missing — build pipeline has not been run yet.
        # The server starts in degraded mode: /query returns 503 until rebuilt.
        logger.error(
            "Startup failed — artifact not found: %s\n"
            "Run 'python scripts/build_index.py' before starting the server.",
            exc,
        )
        app.state.embedder = None
        app.state.vectordb = None
        app.state.clusterer = None
        app.state.cache = None
        app.state.query_service = None

    except Exception as exc:
        logger.exception("Unexpected error during startup: %s", exc)
        app.state.embedder = None
        app.state.vectordb = None
        app.state.clusterer = None
        app.state.cache = None
        app.state.query_service = None

    # =================== server is running ===================
    yield
    # =========================================================

    # ------------------------------------------------------------------
    # Shutdown — log final stats
    # ------------------------------------------------------------------
    logger.info("Shutting down …")
    if app.state.cache is not None:
        logger.info("Final cache stats: %s", app.state.cache.stats())
    logger.info("Shutdown complete.")


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Semantic Search Platform",
    description=(
        "Semantic search over the 20 Newsgroups dataset using dense embeddings "
        "(all-MiniLM-L6-v2), FAISS IVFFlat vector retrieval, fuzzy GMM clustering, "
        "and a from-scratch semantic cache.  "
        "Run ``python scripts/build_index.py`` before starting the server."
    ),
    version=APP_VERSION,
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Router registration
# ---------------------------------------------------------------------------

from app.api.routes import router  # noqa: E402  (import after app creation avoids circular refs)
app.include_router(router)
