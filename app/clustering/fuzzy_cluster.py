"""
fuzzy_cluster.py
----------------
Module responsibilities:
  - Reduce 384-d document embeddings to a lower-dimensional space suitable
    for covariance estimation (PCA, 50 components).
  - Fit a Gaussian Mixture Model (GMM) to the reduced embeddings, yielding
    soft cluster memberships — each document has a *probability distribution*
    over all K clusters.
  - Automatically select the optimal number of clusters K by minimising BIC.
  - Persist models to disk and reload them at API startup.
  - At query time, project a new query embedding and return its cluster
    probability distribution and dominant cluster.
  - Support cluster interpretation: top TF-IDF keywords per cluster,
    example documents, and high-entropy boundary documents.

Why GMM over hard clustering (K-Means, DBSCAN):
  Newsgroup posts often span multiple topics.  GMM's posterior probabilities
  represent genuine uncertainty: a post discussing ``hockey equipment injuries``
  legitimately belongs to both ``rec.sport.hockey`` and ``sci.med``.
  Hard clustering discards this information; the semantic cache exploits it by
  routing cache lookups to the dominant cluster bucket while still allowing
  cross-cluster queries to be handled correctly.

Why PCA before GMM:
  Estimating full covariance matrices in 384 dimensions with ~18 K training
  points is numerically unreliable.  PCA(50) retains ≥ 90 % of variance and
  reduces the covariance parameter count from 384² to 50² per component.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PCA_COMPONENTS: int = int(os.getenv("PCA_COMPONENTS", "50"))
"""Target dimensionality for the PCA projection step."""

GMM_MIN_K: int = int(os.getenv("GMM_MIN_K", "5"))
"""Minimum number of GMM components evaluated during K selection."""

GMM_MAX_K: int = int(os.getenv("GMM_MAX_K", "30"))
"""Maximum number of GMM components evaluated during K selection."""

GMM_COVARIANCE_TYPE: str = os.getenv("GMM_COVARIANCE_TYPE", "full")
"""Covariance structure.  ``"full"`` is the most expressive; ``"diag"`` is faster."""

GMM_N_INIT: int = int(os.getenv("GMM_N_INIT", "3"))
"""Number of random initialisations per K — reduces sensitivity to local optima."""

DEFAULT_ARTIFACTS_DIR: Path = Path(__file__).resolve().parents[2] / "artifacts"


# ---------------------------------------------------------------------------
# FuzzyClusterer class
# ---------------------------------------------------------------------------

class FuzzyClusterer:
    """Soft document clusterer: PCA dimensionality reduction + GMM.

    Lifecycle
    ---------
    **Build time** (offline)::

        clusterer = FuzzyClusterer()
        clusterer.fit(embeddings, docs)   # fits PCA + GMM, builds keyword index
        clusterer.save()

    **Serve time** (startup)::

        clusterer = FuzzyClusterer()
        clusterer.load()
        probs = clusterer.assign(query_vec)         # {cluster_id: probability}
        dominant = clusterer.get_dominant_cluster(query_vec)

    Attributes
    ----------
    artifacts_dir:
        Directory for persisted model files.
    n_clusters:
        Number of GMM components (set after :meth:`fit` or :meth:`load`).
    _pca:
        Fitted ``sklearn.decomposition.PCA`` instance.
    _gmm:
        Fitted ``sklearn.mixture.GaussianMixture`` instance.
    _docs:
        Reference to the document list (used for keyword extraction).
    _posteriors:
        ``np.ndarray`` of shape ``(N, K)`` — posterior probabilities for
        each document over all clusters (stored after ``fit``).
    """

    def __init__(self, artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> None:
        """Initialise an empty FuzzyClusterer.

        Parameters
        ----------
        artifacts_dir:
            Directory for ``cluster_model.pkl``, ``pca_model.pkl``,
            ``centroids.npy``, ``cluster_assignments.pkl``,
            ``cluster_config.json``.

        TODO (Step 5):
            Set ``self.artifacts_dir``.
            Initialise ``self.n_clusters = None``.
            Set ``self._pca = None``, ``self._gmm = None``,
            ``self._docs = []``, ``self._posteriors = None``.
        """
        self.artifacts_dir = artifacts_dir
        self.n_clusters: Optional[int] = None
        self._pca = None
        self._gmm = None
        self._docs: List[dict] = []
        self._posteriors: Optional[np.ndarray] = None
        self._cluster_assignments: Dict[int, Dict[int, float]] = {}
        self._centroids: Optional[np.ndarray] = None

    # ------------------------------------------------------------------

    def find_optimal_k(
        self, reduced: np.ndarray
    ) -> int:
        """Select the optimal number of GMM components using BIC.

        Trains a GMM for each K in ``[GMM_MIN_K, GMM_MAX_K]`` and returns
        the K whose fitted model has the lowest BIC (Bayesian Information
        Criterion).  AIC and per-K Silhouette scores are logged at DEBUG
        level for diagnostic use.

        Parameters
        ----------
        reduced:
            PCA-projected embeddings of shape ``(N, PCA_COMPONENTS)``.

        Returns
        -------
        int
            The K that minimises BIC.

        TODO (Step 5):
            Iterate K from ``GMM_MIN_K`` to ``GMM_MAX_K``.
            For each K: fit ``GaussianMixture(n_components=K, covariance_type=
            GMM_COVARIANCE_TYPE, n_init=GMM_N_INIT)``.
            Record BIC and AIC.
            After the loop, return the K with the lowest BIC.
            Log a table of K / BIC / AIC at INFO level.
        """
        from sklearn.mixture import GaussianMixture

        bic_scores: List[Tuple[int, float, float]] = []
        logger.info(
            "BIC sweep: K in [%d, %d], covariance=%s, n_init=%d …",
            GMM_MIN_K, GMM_MAX_K, GMM_COVARIANCE_TYPE, GMM_N_INIT,
        )
        for k in range(GMM_MIN_K, GMM_MAX_K + 1):
            gmm = GaussianMixture(
                n_components=k,
                covariance_type=GMM_COVARIANCE_TYPE,
                n_init=GMM_N_INIT,
                random_state=42,
            )
            gmm.fit(reduced)
            bic = gmm.bic(reduced)
            aic = gmm.aic(reduced)
            bic_scores.append((k, bic, aic))
            logger.debug("  K=%3d  BIC=%12.1f  AIC=%12.1f", k, bic, aic)

        # Log summary table at INFO so operators can review the sweep.
        logger.info("K-selection results:")
        for k, bic, aic in bic_scores:
            logger.info("  K=%3d  BIC=%12.1f  AIC=%12.1f", k, bic, aic)

        best_k = min(bic_scores, key=lambda x: x[1])[0]
        logger.info("Selected K=%d (lowest BIC)", best_k)
        return best_k

    # ------------------------------------------------------------------

    def fit(
        self,
        embeddings: np.ndarray,
        docs: List[dict],
    ) -> None:
        """Fit PCA + GMM on document embeddings and build the keyword index.

        Parameters
        ----------
        embeddings:
            Float32 array of shape ``(N, 384)``, L2-normalised.
        docs:
            Parallel list of document dicts with at least ``"text"`` key.

        Side effects
        ------------
        - Sets ``self._pca``, ``self._gmm``, ``self.n_clusters``.
        - Computes ``self._posteriors`` (shape ``(N, K)``).
        - Stores ``self._docs`` reference for keyword extraction.
        - Writes ``artifacts_dir/cluster_config.json`` with ``{"n_clusters": K}``.

        TODO (Step 5):
            1. Fit ``PCA(n_components=PCA_COMPONENTS)`` on ``embeddings``.
            2. Project: ``reduced = pca.transform(embeddings)``.
            3. Call :meth:`find_optimal_k` to determine K.
            4. Fit ``GaussianMixture(K, ...)`` on ``reduced``.
            5. Compute posteriors with ``gmm.predict_proba(reduced)``.
            6. Compute ``centroids = gmm.means_``.
            7. Build ``cluster_assignments`` dict:
               ``{doc['id']: {0: p0, 1: p1, ...}}`` for each doc.
            8. Save ``cluster_config.json``.
        """
        from sklearn.decomposition import PCA
        from sklearn.mixture import GaussianMixture

        if not isinstance(embeddings, np.ndarray) or embeddings.dtype != np.float32:
            raise TypeError("embeddings must be a float32 numpy array.")
        if len(docs) != len(embeddings):
            raise ValueError(
                f"embeddings and docs must have the same length "
                f"({len(embeddings)} vs {len(docs)})."
            )

        # ── Step 1 & 2: PCA dimensionality reduction ─────────────────────────
        # Reduces 384-d → PCA_COMPONENTS-d so GMM covariance estimation is
        # numerically stable and converges in reasonable time.
        logger.info(
            "Fitting PCA: %d dims → %d dims on %d documents …",
            embeddings.shape[1], PCA_COMPONENTS, len(embeddings),
        )
        self._pca = PCA(n_components=PCA_COMPONENTS, random_state=42)
        reduced = self._pca.fit_transform(embeddings).astype(np.float32)
        explained = float(self._pca.explained_variance_ratio_.sum())
        logger.info("PCA explained variance: %.1f%%", explained * 100)

        # ── Step 3: BIC sweep to find optimal K ───────────────────────────────
        k = self.find_optimal_k(reduced)
        self.n_clusters = k

        # ── Step 4: Final GMM fit with optimal K ──────────────────────────────
        logger.info("Fitting final GMM with K=%d …", k)
        self._gmm = GaussianMixture(
            n_components=k,
            covariance_type=GMM_COVARIANCE_TYPE,
            n_init=GMM_N_INIT,
            random_state=42,
        )
        self._gmm.fit(reduced)

        # ── Step 5: Soft cluster assignments (N × K posterior matrix) ────────
        # Each row is a probability distribution over K clusters.
        # A document with high probability in multiple clusters genuinely spans
        # those topics — the cache exploits the dominant cluster for fast lookup.
        self._posteriors = self._gmm.predict_proba(reduced).astype(np.float32)

        # ── Step 6: Centroids in PCA space ────────────────────────────────────
        self._centroids = self._gmm.means_.astype(np.float32)  # (K, PCA_COMPONENTS)

        # ── Step 7: Per-document assignment dict ─────────────────────────────
        self._docs = list(docs)
        self._cluster_assignments = {
            doc["id"]: {ci: float(self._posteriors[i, ci]) for ci in range(k)}
            for i, doc in enumerate(docs)
        }

        # ── Step 8: Write config for fast inspection without unpickling ───────
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        config_path = self.artifacts_dir / "cluster_config.json"
        with config_path.open("w", encoding="utf-8") as fh:
            json.dump({"n_clusters": k, "pca_components": PCA_COMPONENTS}, fh)

        logger.info(
            "FuzzyClusterer fit complete — K=%d, posteriors shape=%s",
            k, self._posteriors.shape,
        )

    # ------------------------------------------------------------------

    def assign(self, embedding: np.ndarray) -> Dict[int, float]:
        """Return the cluster probability distribution for a single embedding.

        Parameters
        ----------
        embedding:
            Float32 array of shape ``(384,)`` or ``(1, 384)``.

        Returns
        -------
        Dict[int, float]
            ``{cluster_id: probability}`` for all K clusters.
            Probabilities sum to 1.0.

        Raises
        ------
        RuntimeError
            If the model has not been fitted or loaded.

        TODO (Step 5):
            Project ``embedding`` through ``self._pca.transform``.
            Call ``self._gmm.predict_proba`` and return as a dict.
        """
        if self._pca is None or self._gmm is None:
            raise RuntimeError(
                "FuzzyClusterer is not fitted. Call fit() or load() first."
            )
        vec = np.asarray(embedding, dtype=np.float32)
        if vec.ndim == 1:
            vec = vec.reshape(1, -1)
        reduced = self._pca.transform(vec)          # (1, PCA_COMPONENTS)
        probs = self._gmm.predict_proba(reduced)[0]  # (K,)
        return {i: float(p) for i, p in enumerate(probs)}

    # ------------------------------------------------------------------

    def get_dominant_cluster(self, embedding: np.ndarray) -> int:
        """Return the cluster ID with the highest posterior probability.

        Parameters
        ----------
        embedding:
            Float32 array of shape ``(384,)``.

        Returns
        -------
        int
            Cluster ID (0-indexed) with the highest probability.

        TODO (Step 5):
            Call ``self.assign(embedding)`` and return
            ``max(probs, key=probs.get)``.
        """
        probs = self.assign(embedding)
        return max(probs, key=lambda cid: probs[cid])

    # ------------------------------------------------------------------

    def get_keywords(
        self, cluster_id: int, top_n: int = 10
    ) -> List[str]:
        """Return the top TF-IDF keywords characterising a cluster.

        Document contributions are weighted by their posterior probability
        for ``cluster_id`` so that peripheral documents have less influence
        than core members.

        Parameters
        ----------
        cluster_id:
            Target cluster (0-indexed).
        top_n:
            Number of keywords to return.

        Returns
        -------
        List[str]
            Keywords ordered by descending weighted TF-IDF score.

        TODO (Step 5):
            Use ``sklearn.feature_extraction.text.TfidfVectorizer`` on
            ``self._docs`` texts weighted by ``self._posteriors[:, cluster_id]``.
            Aggregate scores and return the ``top_n`` terms.
        """
        from sklearn.feature_extraction.text import TfidfVectorizer

        if self._posteriors is None or not self._docs:
            raise RuntimeError(
                "Document corpus not available. Call fit() before get_keywords()."
            )
        if cluster_id < 0 or cluster_id >= self.n_clusters:  # type: ignore[operator]
            raise ValueError(
                f"cluster_id {cluster_id} out of range [0, {self.n_clusters})."
            )

        texts = [doc["text"] for doc in self._docs]
        weights = self._posteriors[:, cluster_id]  # (N,) soft membership weights

        # TF-IDF on the full corpus; then aggregate columns weighted by posterior.
        # This gives higher scores to terms that are both frequent within the
        # cluster and rare across the corpus — standard TF-IDF interpretation.
        vectorizer = TfidfVectorizer(max_features=5_000, stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(texts)  # (N, vocab)
        weighted_scores = np.asarray(tfidf_matrix.T.dot(weights)).ravel()  # (vocab,)
        terms = vectorizer.get_feature_names_out()
        top_indices = np.argsort(weighted_scores)[::-1][:top_n]
        return [terms[i] for i in top_indices]

    # ------------------------------------------------------------------

    def get_boundary_docs(self, top_n: int = 10) -> List[dict]:
        """Return documents with the highest entropy cluster distribution.

        High-entropy documents are ``boundary cases`` — they belong weakly
        to many clusters simultaneously, indicating cross-topic content.

        Parameters
        ----------
        top_n:
            Number of boundary documents to return.

        Returns
        -------
        List[dict]
            Document dicts with an extra ``"entropy"`` key, ordered by
            descending entropy.

        TODO (Step 5):
            Compute ``entropy = -sum(p * log(p))`` per row of
            ``self._posteriors``.  Return the ``top_n`` docs with highest entropy.
        """
        if self._posteriors is None or not self._docs:
            raise RuntimeError(
                "Document corpus not available. Call fit() before get_boundary_docs()."
            )
        eps = 1e-12  # prevent log(0)
        p = self._posteriors
        # Shannon entropy (nats) per document row
        entropy = -(p * np.log(p + eps)).sum(axis=1)  # (N,)
        top_indices = np.argsort(entropy)[::-1][:top_n]
        return [{**self._docs[i], "entropy": float(entropy[i])} for i in top_indices]

    # ------------------------------------------------------------------

    def save(self) -> None:
        """Persist PCA, GMM, centroids, assignments, and config to disk.

        Files written to ``artifacts_dir``:
          - ``pca_model.pkl``
          - ``cluster_model.pkl``
          - ``centroids.npy``
          - ``cluster_assignments.pkl``
          - ``cluster_config.json``

        Raises
        ------
        RuntimeError
            If called before the model has been fitted.

        TODO (Step 5):
            Create ``self.artifacts_dir`` if absent.
            Pickle ``self._pca`` and ``self._gmm``.
            Save ``self._gmm.means_`` with ``np.save``.
            Pickle ``cluster_assignments`` dict.
            Write ``cluster_config.json``.
        """
        if self._pca is None or self._gmm is None:
            raise RuntimeError("Cannot save — model has not been fitted yet.")

        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        # PCA model
        pca_path = self.artifacts_dir / "pca_model.pkl"
        with pca_path.open("wb") as fh:
            pickle.dump(self._pca, fh, protocol=4)
        logger.info("PCA model saved to %s", pca_path)

        # GMM model
        gmm_path = self.artifacts_dir / "cluster_model.pkl"
        with gmm_path.open("wb") as fh:
            pickle.dump(self._gmm, fh, protocol=4)
        logger.info("GMM model saved to %s", gmm_path)

        # Centroids (GMM means in PCA space) — also readable without unpickling
        centroids_path = self.artifacts_dir / "centroids.npy"
        np.save(str(centroids_path), self._centroids)
        logger.info("Centroids saved to %s  shape=%s", centroids_path, self._centroids.shape)  # type: ignore[union-attr]

        # Per-document soft assignments
        assignments_path = self.artifacts_dir / "cluster_assignments.pkl"
        with assignments_path.open("wb") as fh:
            pickle.dump(self._cluster_assignments, fh, protocol=4)
        logger.info("Cluster assignments saved to %s", assignments_path)

        # Posteriors matrix — needed by get_keywords / get_boundary_docs after load
        posteriors_path = self.artifacts_dir / "posteriors.npy"
        np.save(str(posteriors_path), self._posteriors)
        logger.info("Posteriors saved to %s  shape=%s", posteriors_path, self._posteriors.shape)  # type: ignore[union-attr]

        # Human-readable config
        config_path = self.artifacts_dir / "cluster_config.json"
        with config_path.open("w", encoding="utf-8") as fh:
            json.dump({"n_clusters": self.n_clusters, "pca_components": PCA_COMPONENTS}, fh)
        logger.info("Cluster config saved to %s", config_path)

    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load PCA and GMM models from ``artifacts_dir``.

        Also restores ``n_clusters``, posteriors, and the cluster assignments.

        Raises
        ------
        FileNotFoundError
            If any required artifact file is missing.  Run
            ``python scripts/build_index.py`` first.

        TODO (Step 5):
            Unpickle ``pca_model.pkl`` → ``self._pca``.
            Unpickle ``cluster_model.pkl`` → ``self._gmm``.
            Load ``centroids.npy`` with ``np.load``.
            Set ``self.n_clusters = self._gmm.n_components``.
            Load ``cluster_assignments.pkl``.
            Log loaded K and PCA components at INFO level.
        """
        required_files = [
            "pca_model.pkl",
            "cluster_model.pkl",
            "centroids.npy",
            "cluster_assignments.pkl",
            "cluster_config.json",
        ]
        for fname in required_files:
            path = self.artifacts_dir / fname
            if not path.exists():
                raise FileNotFoundError(
                    f"Cluster artifact '{path}' not found. "
                    "Run 'python scripts/build_index.py' first."
                )

        with (self.artifacts_dir / "pca_model.pkl").open("rb") as fh:
            self._pca = pickle.load(fh)  # noqa: S301

        with (self.artifacts_dir / "cluster_model.pkl").open("rb") as fh:
            self._gmm = pickle.load(fh)  # noqa: S301

        self._centroids = np.load(str(self.artifacts_dir / "centroids.npy"))
        self.n_clusters = int(self._gmm.n_components)

        with (self.artifacts_dir / "cluster_assignments.pkl").open("rb") as fh:
            self._cluster_assignments = pickle.load(fh)  # noqa: S301

        # Restore posteriors and docs if available (written by save())
        posteriors_path = self.artifacts_dir / "posteriors.npy"
        if posteriors_path.exists():
            self._posteriors = np.load(str(posteriors_path))

        # Reuse document list persisted by VectorDB in the same artifacts dir
        docs_path = self.artifacts_dir / "docs.pkl"
        if docs_path.exists():
            with docs_path.open("rb") as fh:
                self._docs = pickle.load(fh)  # noqa: S301

        logger.info(
            "FuzzyClusterer loaded — K=%d, PCA=%d dims, %d assignments",
            self.n_clusters, PCA_COMPONENTS, len(self._cluster_assignments),
        )
