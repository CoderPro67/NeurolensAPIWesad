# ===========================================================================
# Dockerfile — WESAD Stress Detection API
# Target: Render (Docker image deploy, port 10000)
# ===========================================================================
#
# Build strategy:
#  1. Use python:3.10-slim (Debian-based, ~130 MB base)
#  2. Install PyTorch CPU-only wheel (avoids ~1.5 GB CUDA overhead)
#  3. Install remaining Python deps
#  4. Copy application code
#  5. Launch with Uvicorn on 0.0.0.0:10000
#
# Build & run locally:
#   docker build -t wesad-api .
#   docker run -p 10000:10000 wesad-api
# ===========================================================================

# ---------------------------------------------------------------------------
# Stage: runtime (single-stage — model is small enough, no build artifacts)
# ---------------------------------------------------------------------------
FROM python:3.10-slim

# Keeps Python output unbuffered — makes logs show up in Render's dashboard
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # Render injects PORT at runtime; we default to 10000
    PORT=10000

# ---------------------------------------------------------------------------
# System dependencies
# libgomp1  → OpenMP, required by some PyTorch CPU kernels
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Working directory inside the container
# ---------------------------------------------------------------------------
WORKDIR /srv

# ---------------------------------------------------------------------------
# Install Python dependencies
# PyTorch CPU wheel is fetched from PyTorch's own CDN (no CUDA bloat).
# We install torch first so pip doesn't pull the CUDA variant from PyPI.
# ---------------------------------------------------------------------------
COPY requirements.txt ./

RUN pip install --upgrade pip --no-cache-dir \
 && pip install --no-cache-dir \
        torch==2.3.1 \
        --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Copy application source
# Intentionally AFTER pip install — changes to app code don't re-trigger
# the slow torch install step (Docker layer caching).
# ---------------------------------------------------------------------------
COPY app/ ./app/

# ---------------------------------------------------------------------------
# Expose the port Render expects (also the PORT env default)
# ---------------------------------------------------------------------------
EXPOSE 10000

# ---------------------------------------------------------------------------
# Health-check — Render also pings /health before routing traffic
# ---------------------------------------------------------------------------
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT}/health')" \
    || exit 1

# ---------------------------------------------------------------------------
# Launch command
# --workers 1   → single process (model loaded once; safer on low-RAM Render)
# --host        → must bind to 0.0.0.0 for Render's reverse proxy to reach it
# --port        → reads $PORT; falls back to 10000
# ---------------------------------------------------------------------------
CMD uvicorn app.main:app \
        --host 0.0.0.0 \
        --port ${PORT} \
        --workers 1 \
        --log-level info \
        --access-log
