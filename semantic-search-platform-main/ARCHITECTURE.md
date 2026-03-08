# Semantic Search Platform — System Architecture

## Table of Contents
1. [System Overview](#1-system-overview)
2. [Full System Pipeline](#2-full-system-pipeline)
3. [Data Flow](#3-data-flow)
4. [Component Design Decisions](#4-component-design-decisions)
   - 4.1 [Dataset Ingestion & Cleaning](#41-dataset-ingestion--cleaning)
   - 4.2 [Embedding Generation](#42-embedding-generation)
   - 4.3 [Vector Database](#43-vector-database)
   - 4.4 [Fuzzy Clustering](#44-fuzzy-clustering)
   - 4.5 [Semantic Cache](#45-semantic-cache)
   - 4.6 [Query Service](#46-query-service)
   - 4.7 [FastAPI Integration](#47-fastapi-integration)
   - 4.8 [State Management](#48-state-management)
5. [Project Structure](#5-project-structure)
6. [Technology Choices & Rationale](#6-technology-choices--rationale)

---

## 1. System Overview

This platform implements **semantic document search** over the 20 Newsgroups corpus.
It couples dense vector retrieval with **fuzzy (soft) clustering** to partition the
search space, and a **from-scratch semantic cache** that short-circuits repeated or
near-duplicate queries without touching the vector index.

The system has two operational modes:

| Mode | Description |
|------|-------------|
| **Offline / Build** | Ingest data → clean → embed → build FAISS index → fit GMM clusters → persist artifacts to disk |
| **Online / Serve** | Accept query → embed → cluster → cache lookup → FAISS search (on miss) → return ranked results |

---

## 2. Full System Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         OFFLINE BUILD PIPELINE                              │
│                                                                             │
│  20 Newsgroups  ──►  dataset_loader.py  ──►  cleaned docs (id,text,label)  │
│                                                       │                     │
│                                              embedder.py (batch)            │
│                                                       │                     │
│                                        L2-normalised embeddings (N×384)    │
│                                              ┌────────┴────────┐            │
│                                        vectordb.py          fuzzy_cluster.py│
│                                        (FAISS IVF)          (PCA → GMM)     │
│                                              │                    │         │
│                                        faiss.index        cluster_model.pkl │
│                                        docs.pkl           centroids.npy     │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                          ONLINE SERVE PIPELINE                              │
│                                                                             │
│  POST /query                                                                │
│       │                                                                     │
│       ▼                                                                     │
│  query_service.py                                                           │
│       │                                                                     │
│  [1] embedder.embed(query)  →  q_vec (384-d, L2-normalised)                │
│       │                                                                     │
│  [2] fuzzy_cluster.assign(q_vec)  →  cluster_probs  →  dominant_cluster    │
│       │                                                                     │
│  [3] semantic_cache.lookup(q_vec, dominant_cluster)                        │
│       │                                                                     │
│    ┌──┴──────────────────────────────────────┐                             │
│    │ HIT (cosine ≥ threshold)                │ MISS                        │
│    │  return cached result (fast path)       │                             │
│    └─────────────────────────────────────────┘  │                          │
│                                                  ▼                          │
│                                   vectordb.search(q_vec, k=10)             │
│                                                  │                          │
│                                        ranked top-k documents               │
│                                                  │                          │
│                                   semantic_cache.add(q_vec, result, …)     │
│                                                  │                          │
│                                        return response (JSON)               │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Data Flow

### 3.1 Offline Build (run once or on dataset refresh)

```
Step 1 — Ingest
  sklearn.datasets.fetch_20newsgroups()
      ↓
  strip headers / footers / quotes
  normalize whitespace, lowercase
  drop very short documents (< 30 tokens)
      ↓
  List[{"id": int, "text": str, "original_label": str}]

Step 2 — Embed
  batch encode with SentenceTransformer(all-MiniLM-L6-v2)
  batch_size = 256  (GPU if available, else CPU)
  L2-normalize each vector
      ↓
  numpy array  shape: (N, 384)

Step 3 — Index
  FAISS IndexIVFFlat (nlist=100 Voronoi cells)
  train index on embeddings
  add vectors + integer IDs
  persist: artifacts/faiss.index

Step 4 — Cluster
  PCA(n_components=50) → reduce 384-d to 50-d
  GaussianMixturModel(n_components=K*)  (*chosen via BIC)
  fit on reduced embeddings
  compute posterior probability matrix  shape: (N, K)
  persist: artifacts/cluster_model.pkl, artifacts/pca_model.pkl
           artifacts/centroids.npy, artifacts/cluster_assignments.pkl
```

### 3.2 Online Query (per request)

```
query string (str)
    ↓ embedder.embed()
query vector q (1×384, L2-normalised)
    ↓ fuzzy_cluster.assign()
cluster_probs dict {cluster_id: probability}
dominant_cluster = argmax(cluster_probs)
    ↓ semantic_cache.lookup(q, dominant_cluster)
      — scan CacheEntries in dominant_cluster bucket
      — cosine_sim = dot(q, entry.embedding)   [both L2-normalised → equals cosine]
      — if max_sim >= threshold  →  CACHE HIT  →  return entry.result
      — else                     →  CACHE MISS
    ↓ (miss) vectordb.search(q, k=10)
top_k_docs: List[{"id", "text", "label", "score"}]
    ↓ semantic_cache.add(query_text, q, top_k_docs, dominant_cluster)
    ↓ return SearchResponse
```

---

## 4. Component Design Decisions

### 4.1 Dataset Ingestion & Cleaning

**Source:** `sklearn.datasets.fetch_20newsgroups` — reliable, versioned, no manual
download friction.

**Cleaning rationale:**

| Step | Why |
|------|-----|
| Remove headers | Newsgroup headers (`From:`, `Subject:`, `Lines:`) are metadata noise; they pollute semantic content |
| Remove quoted replies (`>`) | Quoted text duplicates earlier messages and inflates document similarity with misleading context |
| Remove email signatures (`--`) | Signatures repeat names and contact info across tens of thousands of posts — meaningless for topic semantics |
| Normalise whitespace | Consecutive blank lines and stray tabs add tokens without semantic value |
| Minimum length filter | Very short docs (< 30 tokens after cleaning) carry insufficient signal for reliable embedding |

**Output schema:**
```python
{
    "id":             int,   # 0-based index
    "text":           str,   # cleaned document body
    "original_label": str    # e.g. "rec.sport.hockey"
}
```

Documents are stored as a Python list serialised to `artifacts/docs.pkl` so the
vector DB and clustering modules can map integer IDs back to document metadata.

---

### 4.2 Embedding Generation

**Model:** `sentence-transformers/all-MiniLM-L6-v2`

**Rationale:**

| Criterion | Why this model wins |
|-----------|---------------------|
| Semantic quality | Trained with contrastive loss on 1B+ sentence pairs; captures paraphrase equivalence |
| Dimensionality | 384-d — compact enough for fast FAISS IVF without significant quality loss |
| Speed | ~14 000 sentences/sec on CPU; handles 18K newsgroup docs in < 90 s |
| Licence | Apache 2.0, freely deployable |
| Normalisation | Built-in `normalize_embeddings=True` → dot product == cosine similarity |

**Interface:**
```python
embed(text: str) -> np.ndarray          # shape (384,)
embed_batch(texts: List[str]) -> np.ndarray  # shape (N, 384)
```

Batch size is set to 256 by default and is configurable via environment variable.

---

### 4.3 Vector Database

**Engine:** FAISS (`IndexIVFFlat`, metric=`METRIC_INNER_PRODUCT`)

**Rationale:**

| Option | Decision |
|--------|----------|
| FAISS | Chosen — pure in-process, no server, mature, production-proven, and because embeddings are L2-normalised, inner product == cosine |
| ChromaDB | Heavier dependency, client-server model adds latency for a self-contained project |
| Annoy | Read-only after build; does not support dynamic insertions if needed later |

**Index type:** `IndexIVFFlat`
- Partitions space into `nlist=100` Voronoi cells
- At search time only `nprobe=10` cells are visited — sub-linear scan
- `IndexFlatIP` (exact) used as quantiser during training

**Persistence:** `faiss.write_index` / `faiss.read_index` to `artifacts/faiss.index`.
A companion file `artifacts/docs.pkl` maps integer IDs back to full document dicts.

**Interface:**
```python
index_documents(embeddings: np.ndarray, docs: List[dict]) -> None
search(query_embedding: np.ndarray, k: int = 10) -> List[dict]
```

---

### 4.4 Fuzzy Clustering

**Algorithm:** Gaussian Mixture Model (GMM) via `sklearn.mixture.GaussianMixture`

**Why GMM over hard clustering:**

Hard clustering (K-Means) assigns each document to exactly one cluster. Newsgroup
posts routinely span multiple topics (e.g., a post about "space shuttle engines"
belongs to both `sci.space` and `sci.med`). GMM models the data as a mixture of
Gaussians and produces a **posterior probability** for every cluster per document —
this is proper soft/fuzzy semantics.

**Dimensionality reduction:**

384-d embeddings are first projected with `PCA(n_components=50)`.
- GMM parameter estimation degrades in very high dimensions (curse of dimensionality)
- PCA retains ~90 % of variance while reducing covariance matrix size from 384×384 to 50×50
- UMAP is an alternative for non-linear structure; offered as a configurable option

**Optimal K selection:**

| Method | Role |
|--------|-------|
| BIC curve | Primary — penalises model complexity; minimum BIC → best K |
| AIC curve | Secondary cross-check |
| Silhouette score | Validates cohesion/separation on reduced embeddings |
| Visual elbow | Plotted in notebook for human review |

Typical good range for 20 Newsgroups: K = 15–25.

**Cluster interpretation:**
- Top-k TF-IDF keywords extracted per cluster (weighted by posterior probabilities)
- Example documents: the 3 docs with highest posterior for each cluster
- Boundary documents: docs with highest entropy in their cluster distribution

**Output stored in:**
- `artifacts/cluster_model.pkl` — fitted GMM
- `artifacts/pca_model.pkl` — fitted PCA
- `artifacts/centroids.npy` — cluster means in PCA space
- `artifacts/cluster_assignments.pkl` — `{doc_id: {cluster_id: prob}}` dict

---

### 4.5 Semantic Cache

**Design principle:** implement entirely from first principles — no Redis, no
external caching libraries. The cache exploits the same dense vector space used
for retrieval, so "semantically similar" is defined by cosine similarity, not
string matching.

**Data structure:**
```
SemanticCache
├── entries: List[CacheEntry]           # flat list of all entries
└── cluster_index: Dict[int, List[int]] # maps cluster_id → [entry indices]
                                        # enables pruned search
CacheEntry
├── query_text:       str
├── embedding:        np.ndarray (384,) L2-normalised
├── result:           List[dict]        (top-k search results)
├── dominant_cluster: int
└── timestamp:        float (Unix)
```

**Lookup algorithm (O(bucket_size) per query):**
```
1. embed(query)  →  q_vec
2. dominant_cluster = argmax(gmm.predict_proba([pca(q_vec)]))
3. candidate_indices = cluster_index[dominant_cluster]
4. for each candidate:
       sim = dot(q_vec, entry.embedding)   # cosine (both normalised)
       if sim >= threshold → CACHE HIT
5. CACHE MISS
```

Restricting search to the dominant cluster's bucket reduces average comparisons
from O(N_cache) to O(N_cache / K) — critical at scale.

**Configurable threshold** (env var `CACHE_THRESHOLD`, default `0.85`):
| Threshold | Behaviour |
|-----------|-----------|
| 0.75 | Aggressive — high hit rate, some false positives (wrong cached answer) |
| 0.80 | Balanced — good hit rate with low false positive risk |
| 0.85 | **Default** — conservative but reliable |
| 0.90 | Strict — near-identical queries only |

**Metrics tracked (in-memory):**
```python
{"total_entries": int, "hit_count": int, "miss_count": int, "hit_rate": float}
```

**TTL / eviction:** simple time-to-live (configurable `CACHE_TTL_SECONDS`) with
least-recently-added eviction when `CACHE_MAX_ENTRIES` is reached.

---

### 4.6 Query Service

`query_service.py` is the **orchestration layer** — it holds references to the
embedder, vector DB, cluster model, and cache and implements the full query
processing pipeline. It is stateless with respect to individual requests; all
mutable state lives in the cache singleton.

```python
class QueryService:
    def __init__(self, embedder, vectordb, cluster_model, cache): ...
    def query(self, text: str, k: int = 10) -> QueryResult: ...
```

`QueryResult` contains:
- `top_documents` — ranked list of matching docs
- `dominant_cluster` — cluster category of the query
- `cache_hit` — bool
- `matched_query` — original cached query (if hit)
- `similarity_score` — cosine similarity to cached query (if hit)

---

### 4.7 FastAPI Integration

FastAPI is chosen for:
- Native async support (non-blocking I/O)
- Automatic OpenAPI docs (Swagger UI at `/docs`)
- Pydantic-based request/response validation with zero boilerplate

**Endpoints:**

| Method | Path | Description |
|--------|------|-------------|
| POST | `/query` | Semantic search with cache |
| GET | `/cache/stats` | Cache performance metrics |
| DELETE | `/cache` | Flush cache |
| GET | `/health` | Liveness check |

**Lifespan management (`app/main.py`):**
- All heavy artifacts (FAISS index, GMM, embedder) are loaded **once** at startup
  in FastAPI's `lifespan` context manager
- Shared state is injected into the router via `app.state`

---

### 4.8 State Management

**Singleton pattern** for shared objects:

```
app.state.embedder        → Embedder instance (model loaded once)
app.state.vectordb        → VectorDB instance (FAISS index in memory)
app.state.cluster_model   → FuzzyClusterer instance
app.state.cache           → SemanticCache instance  ← mutable, lives for server lifetime
app.state.query_service   → QueryService (wires the above)
```

All objects are initialised in the `lifespan` startup hook and torn down in the
shutdown hook. This guarantees:
1. No re-loading of large models per request
2. Cache state is preserved across requests (in-process memory)
3. Thread safety — FastAPI runs workers in a single async event loop; synchronous
   CPU-bound work (FAISS, GMM inference) is offloaded to a thread pool via
   `asyncio.run_in_executor` to avoid blocking the event loop

---

## 5. Project Structure

```
semantic-search-platform/
│
├── app/
│   ├── __init__.py
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py               # FastAPI router — all endpoint definitions
│   │
│   ├── cache/
│   │   ├── __init__.py
│   │   └── semantic_cache.py       # SemanticCache, CacheEntry
│   │
│   ├── clustering/
│   │   ├── __init__.py
│   │   └── fuzzy_cluster.py        # FuzzyClusterer (PCA + GMM)
│   │
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── embedder.py             # Embedder wrapping SentenceTransformer
│   │
│   ├── vector_store/
│   │   ├── __init__.py
│   │   └── vectordb.py             # VectorDB wrapping FAISS IVFFlat
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset_loader.py       # 20 Newsgroups download, clean, serialize
│   │
│   ├── services/
│   │   ├── __init__.py
│   │   └── query_service.py        # QueryService orchestration layer
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py              # Pydantic request/response models
│   │
│   └── main.py                     # FastAPI app, lifespan, startup/shutdown
│
├── artifacts/                      # Generated at build time — NOT tracked in git
│   ├── faiss.index
│   ├── docs.pkl
│   ├── cluster_model.pkl
│   ├── pca_model.pkl
│   ├── centroids.npy
│   └── cluster_assignments.pkl
│
├── scripts/
│   └── build_index.py              # CLI: ingest → embed → index → cluster
│
├── experiments/
│   └── cluster_analysis.ipynb      # Visualisation & threshold experiments
│
├── tests/
│   ├── __init__.py
│   ├── test_embedder.py
│   ├── test_cache.py
│   ├── test_vectordb.py
│   └── test_api.py
│
├── requirements.txt
├── .env                            # Runtime config (threshold, batch size, …)
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── README.md
└── ARCHITECTURE.md                 # ← this file
```

---

## 6. Technology Choices & Rationale

| Technology | Role | Why chosen |
|------------|------|------------|
| `sentence-transformers` | Embeddings | Best-in-class semantic quality; simple API; supports batching |
| `FAISS` | Vector search | In-process, no server; IVF enables sub-linear search; battle-tested at Meta/Google scale |
| `scikit-learn GaussianMixture` | Fuzzy clustering | Probabilistic posteriors = genuine soft membership; fits well in 50-d PCA space |
| `scikit-learn PCA` | Dimensionality reduction | Fast, deterministic, preserves global structure needed for GMM |
| `FastAPI` | REST API | Async, Pydantic validation, auto-docs, production-ready |
| `numpy` | Numerical core | All embedding arithmetic and cosine similarity run on numpy arrays |
| `pickle` | Artifact serialisation | Lightweight, built-in; acceptable for a research/demo platform |
| Custom Python dict | Semantic cache store | No external dependency; transparent implementation; demonstrates "from first principles" |

---

*Architecture version 1.0 — March 2026*
