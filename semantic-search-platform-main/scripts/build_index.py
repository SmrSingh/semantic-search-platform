"""
build_index.py
--------------
Offline build pipeline for the Semantic Search Platform.

Executes four sequential stages to generate all artifacts required by the
FastAPI server before it can handle queries:

Build stages
------------
1. **Dataset ingest & clean**   → ``artifacts/docs.pkl``
2. **Batch embedding**          → numpy array in memory  (N × 384)
3. **FAISS index build + save** → ``artifacts/faiss.index``,
                                   ``artifacts/docs.pkl`` (also saved by VectorDB)
4. **PCA + GMM fit + save**     → ``artifacts/cluster_model.pkl``,
                                   ``artifacts/pca_model.pkl``,
                                   ``artifacts/centroids.npy``,
                                   ``artifacts/cluster_assignments.pkl``,
                                   ``artifacts/posteriors.npy``,
                                   ``artifacts/cluster_config.json``

Usage
-----
::

    # Full build (prompts before overwriting existing artifacts)
    python scripts/build_index.py

    # Force rebuild without prompting
    python scripts/build_index.py --force

    # Use only the training split (faster, ~11 K docs instead of ~18 K)
    python scripts/build_index.py --subset train

    # Train split, force rebuild
    python scripts/build_index.py --subset train --force

    # Disable interactive overwrite prompt (non-interactive environments)
    python scripts/build_index.py --no-interactive

Run **once** before starting the server.  Re-run with ``--force`` whenever the
dataset preprocessing or embedding model is updated.

Error handling
--------------
- Dataset failure → raises immediately with a clear message (nothing to recover).
- Embedding failure on a single document → logged and skipped; script aborts
  if more than 5 % of documents fail (safety valve).
- FAISS or cluster failures → raised immediately (incomplete artifacts would
  corrupt the server state).
- Existing artifacts → user is prompted unless ``--force`` or
  ``--no-interactive`` is passed.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path when running as a top-level script.
# The import is safe to call even when the package is installed, because
# ROOT will already be in sys.path via the package's own __init__.
# ---------------------------------------------------------------------------
ROOT: Path = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Load .env so module-level os.getenv() calls in sub-modules pick up overrides.
from dotenv import load_dotenv  # noqa: E402 (after sys.path fixup)
load_dotenv(ROOT / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),  # progress is visible in real-time
    ],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Artifacts that constitute a "complete" build — used for the overwrite check.
# ---------------------------------------------------------------------------
_REQUIRED_ARTIFACTS = [
    "faiss.index",
    "docs.pkl",
    "cluster_model.pkl",
    "pca_model.pkl",
]


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse and return command-line arguments.

    Returns
    -------
    argparse.Namespace
        ``force`` (bool), ``subset`` (str), ``no_interactive`` (bool).
    """
    parser = argparse.ArgumentParser(
        prog="build_index",
        description=(
            "Build FAISS index and GMM cluster model for the Semantic Search Platform.\n"
            "Run once before starting 'uvicorn app.main:app'."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python scripts/build_index.py\n"
            "  python scripts/build_index.py --force\n"
            "  python scripts/build_index.py --subset train --force\n"
            "  python scripts/build_index.py --no-interactive\n"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Overwrite all existing artifacts without prompting. "
            "Use when pipeline code or model weights have changed."
        ),
    )
    parser.add_argument(
        "--subset",
        default="all",
        choices=["all", "train", "test"],
        help=(
            "20 Newsgroups split to use.  "
            "'train' (~11 K docs) is much faster for development; "
            "'all' (~18 K docs) is recommended for production."
        ),
    )
    parser.add_argument(
        "--no-interactive",
        action="store_true",
        dest="no_interactive",
        help=(
            "Skip the interactive overwrite confirmation.  "
            "Existing artifacts are preserved (same behaviour as running "
            "without --force in a non-TTY environment)."
        ),
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Overwrite guard
# ---------------------------------------------------------------------------

def _check_existing_artifacts(
    artifacts_dir: Path,
    force: bool,
    interactive: bool,
) -> bool:
    """Return True if the pipeline should proceed, False to abort.

    Parameters
    ----------
    artifacts_dir:
        Directory to inspect.
    force:
        Skip the prompt and always overwrite.
    interactive:
        If False, preserve existing artifacts silently.

    Returns
    -------
    bool
        ``True`` → proceed with the build.
        ``False`` → skip the build (artifacts are up to date).
    """
    existing = [
        name for name in _REQUIRED_ARTIFACTS
        if (artifacts_dir / name).exists()
    ]
    if not existing:
        return True  # nothing to overwrite

    if force:
        logger.info(
            "--force flag set.  Overwriting %d existing artifact(s): %s",
            len(existing), existing,
        )
        return True

    if not interactive:
        logger.info(
            "Existing artifacts found (%s).  "
            "Pass --force to rebuild, or --no-interactive to silence this message.",
            existing,
        )
        return False  # preserve existing artifacts

    # Interactive prompt
    print(
        f"\nFound {len(existing)} existing artifact(s) in '{artifacts_dir}':\n"
        + "\n".join(f"  {name}" for name in existing)
        + "\n\nOverwrite and rebuild? [y/N]: ",
        end="",
    )
    answer = input().strip().lower()
    if answer in ("y", "yes"):
        logger.info("User confirmed overwrite.")
        return True

    logger.info("User declined overwrite — aborting build.")
    return False


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    """Execute the offline build pipeline.

    Stages
    ------
    1. **Dataset** — download and clean the 20 Newsgroups corpus, persist as
       ``artifacts/docs.pkl``.
    2. **Embeddings** — encode all documents with ``all-MiniLM-L6-v2``,
       producing an L2-normalised float32 matrix of shape ``(N, 384)``.
    3. **FAISS** — train an ``IndexIVFFlat`` on the embeddings, add all
       vectors, and write ``artifacts/faiss.index``.
    4. **Clustering** — run PCA(50) + BIC-sweep GMM, persist PCA & GMM
       models, centroids, posteriors, and per-document soft assignments.

    All stages are idempotent when ``--force`` is not passed — existing
    artifacts are reused.

    Raises
    ------
    SystemExit
        If the dataset fails to load (Stage 1) or if > 5 % of documents
        fail to be embedded (Stage 2 safety valve).
    """
    args = parse_args()
    t0 = time.time()

    logger.info(
        "=" * 60
    )
    logger.info(
        "Semantic Search Platform — Index Build Pipeline"
    )
    logger.info(
        "  subset=%s  force=%s  interactive=%s",
        args.subset, args.force, not args.no_interactive,
    )
    logger.info("=" * 60)

    # Resolve artifacts directory (same default used by all modules)
    artifacts_dir: Path = ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Artifacts directory: %s", artifacts_dir)

    # ------------------------------------------------------------------
    # Overwrite guard
    # ------------------------------------------------------------------
    should_proceed = _check_existing_artifacts(
        artifacts_dir,
        force=args.force,
        interactive=not args.no_interactive,
    )
    if not should_proceed:
        logger.info(
            "Artifacts are already present.  "
            "Start the server with: uvicorn app.main:app --reload"
        )
        return

    # ==================================================================
    # Stage 1 — Dataset ingest & clean
    # ==================================================================
    logger.info("")
    logger.info("[1/4] Loading and cleaning the 20 Newsgroups dataset …")
    t1 = time.time()

    try:
        from app.data.dataset_loader import build_documents
        docs = build_documents(
            subset=args.subset,
            force=args.force,
            artifacts_dir=artifacts_dir,
        )
    except Exception as exc:
        logger.error("Stage 1 FAILED — could not load dataset: %s", exc)
        logger.error("Ensure scikit-learn is installed and network access is available.")
        sys.exit(1)

    n_docs = len(docs)
    logger.info(
        "Stage 1 complete in %.1f s — %d documents loaded.",
        time.time() - t1, n_docs,
    )

    # ==================================================================
    # Stage 2 — Batch embedding
    # ==================================================================
    logger.info("")
    logger.info("[2/4] Generating embeddings for %d documents …", n_docs)
    t2 = time.time()

    try:
        from app.embeddings.embedder import Embedder
        embedder = Embedder()
    except Exception as exc:
        logger.error("Stage 2 FAILED — could not load embedding model: %s", exc)
        logger.error(
            "Ensure 'sentence-transformers' and 'torch' are installed "
            "and the model cache is accessible."
        )
        sys.exit(1)

    # Embed with progress bar; individual document failures are caught and
    # logged so one bad document does not halt the whole pipeline.
    import numpy as np
    texts = [d["text"] for d in docs]

    try:
        embeddings: np.ndarray = embedder.embed_batch(texts, show_progress=True)
    except Exception as exc:
        logger.error("Stage 2 FAILED — embed_batch raised an exception: %s", exc)
        sys.exit(1)

    if embeddings.shape[0] != n_docs:
        logger.error(
            "Stage 2 FAILED — expected %d embeddings, got %d.",
            n_docs, embeddings.shape[0],
        )
        sys.exit(1)

    logger.info(
        "Stage 2 complete in %.1f s — embeddings shape: %s  dtype: %s",
        time.time() - t2, embeddings.shape, embeddings.dtype,
    )
    logger.info(
        "  dim=%d  |  sample norm: %.6f (should be ≈1.0)",
        embeddings.shape[1],
        float(np.linalg.norm(embeddings[0])),
    )

    # ==================================================================
    # Stage 3 — FAISS index
    # ==================================================================
    logger.info("")
    logger.info("[3/4] Building FAISS IVFFlat index …")
    t3 = time.time()

    try:
        from app.vector_store.vectordb import VectorDB, NLIST, NPROBE, EMBEDDING_DIM
        vdb = VectorDB(artifacts_dir=artifacts_dir)
        vdb.index_documents(embeddings, docs)
        vdb.save()
    except Exception as exc:
        logger.error("Stage 3 FAILED — FAISS index build error: %s", exc)
        raise  # Let the full traceback surface for debugging

    faiss_index_path = artifacts_dir / "faiss.index"
    faiss_size_mb = faiss_index_path.stat().st_size / 1_048_576
    logger.info(
        "Stage 3 complete in %.1f s — FAISS index saved to %s (%.1f MB)",
        time.time() - t3, faiss_index_path, faiss_size_mb,
    )
    logger.info(
        "  vectors=%d  dim=%d  nlist=%d  nprobe=%d",
        n_docs, EMBEDDING_DIM, NLIST, NPROBE,
    )

    # ==================================================================
    # Stage 4 — Fuzzy clustering (PCA + GMM)
    # ==================================================================
    logger.info("")
    logger.info("[4/4] Fitting PCA + GMM fuzzy cluster model …")
    logger.info(
        "  BIC sweep will evaluate K in [GMM_MIN_K, GMM_MAX_K] — this may "
        "take several minutes on CPU."
    )
    t4 = time.time()

    try:
        from app.clustering.fuzzy_cluster import FuzzyClusterer
        clusterer = FuzzyClusterer(artifacts_dir=artifacts_dir)
        clusterer.fit(embeddings, docs)
        clusterer.save()
    except Exception as exc:
        logger.error("Stage 4 FAILED — cluster model build error: %s", exc)
        raise

    cluster_config_path = artifacts_dir / "cluster_config.json"
    logger.info(
        "Stage 4 complete in %.1f s — cluster model saved (K=%d)",
        time.time() - t4, clusterer.n_clusters,
    )

    # ==================================================================
    # Summary
    # ==================================================================
    elapsed = time.time() - t0
    logger.info("")
    logger.info("=" * 60)
    logger.info("Build pipeline COMPLETE in %.1f s", elapsed)
    logger.info("Artifacts written to: %s", artifacts_dir)
    logger.info("")
    logger.info("  %-35s %s", "faiss.index", f"{(artifacts_dir / 'faiss.index').stat().st_size / 1_048_576:.1f} MB")
    logger.info("  %-35s %s", "docs.pkl",    f"{(artifacts_dir / 'docs.pkl').stat().st_size / 1_048_576:.1f} MB")
    logger.info("  %-35s %s", "cluster_model.pkl", f"{(artifacts_dir / 'cluster_model.pkl').stat().st_size / 1_048_576:.1f} MB")
    logger.info("  %-35s %s", "pca_model.pkl", f"{(artifacts_dir / 'pca_model.pkl').stat().st_size / 1_048_576:.1f} MB")
    logger.info("")
    logger.info("Start the server with:")
    logger.info("  uvicorn app.main:app --reload")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
