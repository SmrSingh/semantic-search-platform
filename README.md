# Semantic Search Platform

A production-grade semantic search system built on the **20 Newsgroups** dataset.
Combines dense vector retrieval, soft fuzzy clustering, and a from-scratch semantic
cache behind a clean FastAPI interface.

---

## Architecture Overview

```
┌────────────────── OFFLINE BUILD ──────────────────────┐
│                                                        │
│  20 Newsgroups → clean → embed (MiniLM) → FAISS IVF   │
│                                      ↘                 │
│                                   PCA → GMM clusters   │
└────────────────────────────────────────────────────────┘

┌────────────────── ONLINE SERVE ───────────────────────┐
│                                                        │
│  POST /query                                           │
│    → embed → cluster assign → cache lookup             │
│         ↗ HIT: return cached result                    │
│         ↘ MISS: FAISS search → cache store → return   │
└────────────────────────────────────────────────────────┘
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design document including all
design decisions, data flow diagrams, and component rationale.

---

## Key Features

| Feature | Detail |
|---------|--------|
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` — 384-d, L2-normalised |
| **Vector search** | FAISS `IndexIVFFlat` with inner-product metric (≡ cosine on normalised vecs) |
| **Fuzzy clustering** | PCA(50) → GMM — each document gets a probability distribution over clusters |
| **Semantic cache** | Pure-Python in-memory cache; cluster-bucketed cosine lookup; no Redis |
| **API** | FastAPI with auto Swagger docs, Pydantic validation, async endpoints |
| **Docker** | Multi-stage Dockerfile + docker-compose for build and serve |

---

## Project Structure

```
semantic-search-platform/
├── app/
│   ├── api/routes.py          # FastAPI endpoints
│   ├── cache/semantic_cache.py
│   ├── clustering/fuzzy_cluster.py
│   ├── embeddings/embedder.py
│   ├── vector_store/vectordb.py
│   ├── data/dataset_loader.py
│   ├── services/query_service.py
│   ├── models/schemas.py
│   └── main.py
├── scripts/build_index.py     # Offline build pipeline
├── experiments/cluster_analysis.ipynb
├── tests/
├── artifacts/                 # Generated — not in git
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

---

## Setup

### 1. Clone & create virtual environment

```bash
git clone <repo-url>
cd semantic-search-platform
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env   # edit threshold, batch size, etc. if needed
```

### 3. Build the index (one-time)

Downloads the dataset, generates embeddings, builds FAISS index, fits GMM clusters.
Takes ~5 minutes on CPU for the full 18 846-document corpus.

```bash
python scripts/build_index.py
```

### 4. Start the API server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Swagger UI: http://localhost:8000/docs

---

## Docker

```bash
# Build artifacts
docker compose run --rm build

# Start API server
docker compose up api
```

---

## API Reference

### POST /query

```json
// Request
{ "query": "space shuttle launch problems", "k": 10 }

// Response (cache miss)
{
  "query": "space shuttle launch problems",
  "cache_hit": false,
  "matched_query": null,
  "similarity_score": null,
  "top_documents": [
    { "id": 4821, "text": "...", "label": "sci.space", "score": 0.912 }
  ],
  "dominant_cluster": 7,
  "cluster_probs": { "7": 0.71, "2": 0.18, "14": 0.11 }
}

// Response (cache hit — paraphrased query)
{
  "query": "issues with space rocket launch",
  "cache_hit": true,
  "matched_query": "space shuttle launch problems",
  "similarity_score": 0.93,
  ...
}
```

### GET /cache/stats

```json
{ "total_entries": 42, "hit_count": 17, "miss_count": 25, "hit_rate": 0.405 }
```

### DELETE /cache

Flushes all cache entries and resets counters. Returns `204 No Content`.

### GET /health

```json
{ "status": "ok", "version": "1.0.0" }
```

---

## Clustering Design

The 20 Newsgroups documents are **soft-clustered** using a Gaussian Mixture Model
after PCA dimensionality reduction.  
Each document holds a probability distribution over all K clusters, not a hard
single-cluster label.

**Why GMM?** Newsgroup posts frequently span multiple topics.  A post about
"hockey equipment injuries" legitimately belongs to both `rec.sport.hockey` and
`sci.med`. GMM posteriors model this ambiguity directly.

**Optimal K** is chosen by minimising BIC over K ∈ [5, 30], validated with
Silhouette score. Cluster interpretation (top TF-IDF keywords + example docs) is
available in the experiments notebook.

---

## Semantic Cache Design

The cache is implemented **from first principles** in `app/cache/semantic_cache.py`
— no Redis, no external caching libraries.

**Algorithm:**
1. Embed the incoming query.
2. Find its dominant cluster.
3. Scan only that cluster's bucket (O(N/K) instead of O(N)).
4. Compute cosine similarity via dot product (vectors are L2-normalised).
5. If `sim ≥ CACHE_THRESHOLD` → return the cached result.

**Threshold guidance:**

| Threshold | Effect |
|-----------|--------|
| 0.75 | Aggressive — high hit rate, occasional wrong answers |
| 0.80 | Balanced |
| **0.85** | Default — reliable without being too strict |
| 0.90 | Only near-identical queries hit |

Configure via `CACHE_THRESHOLD` in `.env`.

---

## Development

```bash
# Run tests
pytest tests/

# Check API docs interactively
uvicorn app.main:app --reload
# → http://localhost:8000/docs

# Open experiments notebook
jupyter notebook experiments/cluster_analysis.ipynb
```

---

## Implementation Roadmap

| Step | Module | Status |
|------|--------|--------|
| 1 | Architecture design | ✅ |
| 2 | Dataset ingestion | 🔲 |
| 3 | Embedding pipeline | 🔲 |
| 4 | Vector database | 🔲 |
| 5 | Fuzzy clustering | 🔲 |
| 6 | Semantic cache | 🔲 |
| 7 | Query service | 🔲 |
| 8 | FastAPI endpoints | 🔲 |
| 9 | State management | 🔲 |
| 10 | Requirements file | ✅ |
| 11 | Service start | ✅ |
| 12 | Experiments notebook | 🔲 |
| 13 | Full documentation | 🔲 |
| 14 | Dockerization | ✅ |

---

*Built with Python 3.11 · FastAPI · FAISS · sentence-transformers · scikit-learn*
