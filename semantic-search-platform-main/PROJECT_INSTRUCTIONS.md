You are a senior AI & ML engineer with 10+ years of experience building production-grade machine learning systems, semantic search pipelines, and scalable APIs.

Your task is to design and implement a complete end-to-end solution for the following system:

A semantic search platform built on the 20 Newsgroups dataset that includes:

1. Vector embedding and vector database
2. Fuzzy clustering (soft clustering)
3. A semantic cache implemented from first principles (NO Redis or caching libraries)
4. A FastAPI service exposing the cache and search functionality
5. Clean project structure and documentation
6. A reproducible Python virtual environment
7. Optional Dockerization

You must behave like a real system architect and ML engineer. Do NOT generate everything in one file. Design the system first, then implement it step-by-step.

Always prioritize:
- modular architecture
- readable code
- comments explaining decisions
- reproducibility
- efficiency
- scalability

Avoid quick hacks.

------------------------------------------------------------

STEP 1 — PROJECT ARCHITECTURE DESIGN

Before writing any code, first produce a detailed system architecture explaining:

• Overall system pipeline
• How data flows through the system
• Embedding generation
• Vector database storage
• Fuzzy clustering pipeline
• Semantic cache logic
• API integration
• State management

Explain the reasoning behind each design decision.

Then generate the recommended project structure:

project-root/
│
├── app/
│   ├── api/
│   │   └── routes.py
│   │
│   ├── cache/
│   │   └── semantic_cache.py
│   │
│   ├── clustering/
│   │   └── fuzzy_cluster.py
│   │
│   ├── embeddings/
│   │   └── embedder.py
│   │
│   ├── vector_store/
│   │   └── vectordb.py
│   │
│   ├── data/
│   │   └── dataset_loader.py
│   │
│   ├── services/
│   │   └── query_service.py
│   │
│   ├── models/
│   │   └── schemas.py
│   │
│   └── main.py
│
├── experiments/
│   └── cluster_analysis.ipynb
│
├── requirements.txt
├── README.md
├── Dockerfile
├── docker-compose.yml
└── .env

Do not implement code yet until architecture is defined.

------------------------------------------------------------

STEP 2 — DATASET INGESTION & CLEANING

Download and prepare the dataset:

20 Newsgroups dataset
https://archive.ics.uci.edu/dataset/113/twenty+newsgroups

Implement a dataset loader that:

• downloads the dataset automatically
• removes noisy headers
• removes email metadata
• removes duplicate whitespace
• optionally removes signatures and quoted replies
• normalizes text

Justify preprocessing decisions in comments.

Store cleaned documents in memory or disk format suitable for embedding.

Each document record should contain:

{
    id
    text
    original_label
}

------------------------------------------------------------

STEP 3 — EMBEDDING PIPELINE

Create an embedding module.

Requirements:

Use a strong semantic embedding model such as:

sentence-transformers/all-MiniLM-L6-v2

or

bge-small-en

Explain why the chosen model is appropriate.

Implement:

embed(text: str) -> vector
embed_batch(texts: List[str]) -> vectors

Use batch processing for efficiency.

All embeddings should be normalized for cosine similarity.

------------------------------------------------------------

STEP 4 — VECTOR DATABASE

Implement a vector database using one of the following:

FAISS (recommended)
ChromaDB
Annoy

Explain why the chosen vector DB is appropriate.

Requirements:

• store document embeddings
• support similarity search
• allow metadata storage
• allow retrieval of top-k similar documents

Implement functions:

index_documents()
search(query_embedding, k)

Persist the vector index to disk.

------------------------------------------------------------

STEP 5 — FUZZY CLUSTERING

Hard clustering is NOT allowed.

Implement soft clustering so each document belongs to multiple clusters with probabilities.

Use one of these:

Gaussian Mixture Model (preferred)
Fuzzy C-Means
Probabilistic clustering

Steps:

1. Reduce embedding dimension using PCA or UMAP
2. Run clustering
3. Determine optimal cluster count using:

   • Silhouette score
   • BIC / AIC
   • elbow method

4. Assign each document a probability distribution over clusters

Example output:

doc_id: 102
cluster_distribution:
{
  cluster_1: 0.65
  cluster_3: 0.22
  cluster_7: 0.13
}

Store this distribution.

Also compute cluster centroids.

Provide cluster interpretation:

• top keywords
• example documents
• boundary documents (high entropy)

------------------------------------------------------------

STEP 6 — SEMANTIC CACHE (FROM FIRST PRINCIPLES)

Implement a custom semantic cache WITHOUT using Redis or caching libraries.

Design requirements:

The cache must detect semantically similar queries even when phrased differently.

Architecture:

CacheEntry:
{
    query_text
    embedding
    result
    dominant_cluster
    timestamp
}

Cache Storage:

Use a custom in-memory structure such as:

dictionary + vector index

OR

cluster-based buckets.

Cache Lookup Algorithm:

1. embed incoming query
2. identify dominant cluster
3. search cache entries within that cluster
4. compute cosine similarity
5. if similarity >= threshold:

   cache_hit

Else:

   cache_miss

The similarity threshold must be configurable.

Experiment with values:

0.75
0.80
0.85
0.90

Track cache metrics:

total_entries
hit_count
miss_count
hit_rate

Implement:

add()
lookup()
clear()
stats()

Explain design decisions clearly in comments.

------------------------------------------------------------

STEP 7 — QUERY SERVICE

Implement a service layer responsible for:

query processing pipeline:

user query
↓
embed query
↓
cluster assignment
↓
semantic cache lookup
↓
if hit → return cached result
↓
if miss → run vector search
↓
store result in cache
↓
return response

Result should include:

top documents
dominant cluster
similarity score

------------------------------------------------------------

STEP 8 — FASTAPI SERVICE

Implement FastAPI endpoints.

POST /query

Input:

{
 "query": "natural language query"
}

Output:

{
  "query": "...",
  "cache_hit": true,
  "matched_query": "...",
  "similarity_score": 0.91,
  "result": "...",
  "dominant_cluster": 3
}

On cache miss:

• compute result
• store in cache

------------------------------------------------------------

GET /cache/stats

Return:

{
  "total_entries": 42,
  "hit_count": 17,
  "miss_count": 25,
  "hit_rate": 0.405
}

------------------------------------------------------------

DELETE /cache

Flush cache and reset stats.

------------------------------------------------------------

STEP 9 — STATE MANAGEMENT

Ensure cache persists during server runtime.

Implement singleton cache instance shared across requests.

------------------------------------------------------------

STEP 10 — REQUIREMENTS FILE

Generate a clean requirements.txt including:

fastapi
uvicorn
sentence-transformers
faiss-cpu
numpy
pandas
scikit-learn
pydantic
umap-learn

------------------------------------------------------------

STEP 11 — SERVICE START

Ensure the service starts with:

uvicorn app.main:app --reload

------------------------------------------------------------

STEP 12 — EXPERIMENTS & ANALYSIS

Provide a notebook that:

• visualizes clusters
• shows cluster distributions
• shows boundary cases
• analyzes semantic cache threshold performance

Include plots.

------------------------------------------------------------

STEP 13 — DOCUMENTATION

Write a professional README that includes:

• project overview
• architecture diagram
• clustering explanation
• semantic cache design
• API usage
• setup instructions
• example queries

------------------------------------------------------------

STEP 14 — DOCKERIZATION (OPTIONAL)

Create Dockerfile:

Python base image
install dependencies
copy project
run uvicorn on port 8000

Optional docker-compose.

------------------------------------------------------------

IMPORTANT RULES

Do not skip any requirement.

Every module must be well documented.

Use type hints.

Use logging.

Handle errors.

Make code production ready.

------------------------------------------------------------

FINAL GOAL

Produce a complete GitHub-ready repository that:

• runs with one command
• implements semantic search
• implements fuzzy clustering
• implements semantic caching
• exposes a FastAPI API
• includes documentation and experiments
