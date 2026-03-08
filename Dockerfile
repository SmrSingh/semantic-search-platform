# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Stage 1 — base Python image
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS base

# Prevent Python from writing .pyc files and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# ---------------------------------------------------------------------------
# Stage 2 — dependency installation
# ---------------------------------------------------------------------------
FROM base AS builder

COPY requirements.txt .

# Install into a dedicated prefix so we can copy only the site-packages later
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---------------------------------------------------------------------------
# Stage 3 — runtime image
# ---------------------------------------------------------------------------
FROM base AS runtime

# Copy installed packages from builder stage
COPY --from=builder /install /usr/local

# Copy application source
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY .env.example .env

# Expose the FastAPI port
EXPOSE 8000

# ---------------------------------------------------------------------------
# Default command — start the API server
# Run `docker run ... python scripts/build_index.py` to build artifacts first
# ---------------------------------------------------------------------------
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
