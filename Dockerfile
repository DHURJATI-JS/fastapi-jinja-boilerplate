# syntax=docker/dockerfile:1
# Production-style image:  docker compose --profile app up -d --build
# Build without the local embedding model stack (smaller image, use EMBEDDINGS_BACKEND=openai):
#   docker build --build-arg INSTALL_ML=false -t fastapi-boilerplate .
# Keep the "# syntax=" line above as the very first line: BuildKit only reads such parser
# directives at the top of the file.
# Debian "slim" Python base image. Dependabot proposes newer tags (.github/dependabot.yml).
FROM python:3.13-slim

# PYTHONDONTWRITEBYTECODE: no .pyc files (the code folder is read-only for the app anyway).
# PYTHONUNBUFFERED: log lines show up in `docker logs` immediately.
# PIP_*: no download cache (smaller image) and no version-check / running-as-root warnings.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    # Safe default for an image: production rules (SECRET_KEY + ALLOWED_HOSTS required,
    # secure cookies, HSTS, no /docs). docker-compose's .env overrides it for local runs.
    APP_ENV=production

WORKDIR /app

# CA certificates are needed for HTTPS gateways (OpenAI, OpenRouter, Hugging Face).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first (cached layer while only the code changes).
COPY requirements.txt requirements-ml.txt ./
# INSTALL_ML=false (--build-arg, or INSTALL_ML in .env for compose) skips torch and
# sentence-transformers. torch comes from PyTorch's CPU-only index: the default Linux wheel
# bundles CUDA libraries (gigabytes) that a CPU-only server never uses. It is installed
# before requirements-ml.txt, so pip keeps this build instead of fetching the CUDA one.
ARG INSTALL_ML=true
RUN pip install -r requirements.txt \
    && if [ "$INSTALL_ML" = "true" ]; then \
         pip install torch --index-url https://download.pytorch.org/whl/cpu \
         && pip install -r requirements-ml.txt; \
       fi

# The code stays owned by root (read-only for the app user): a file-write bug can never
# turn into code or template changes. Only data folders are writable.
# .dockerignore keeps .env, local data, tests and dev-only files out of this copy.
COPY . .
# The app runs as an unprivileged user (fixed uid 10001), never as root. Its writable
# folders are created and handed to it here: media (public files), storage/uploads (private
# uploads), .cache (minified JS/CSS) and the Hugging Face model cache. A new named volume
# mounted on one of these paths (docker-compose.yml) starts with this ownership, so the app
# can write to it.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p media storage/uploads .cache /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser media storage .cache /home/appuser/.cache

USER appuser

# Documentation only: the port is published by docker-compose.yml (ports:) or `docker run -p`.
EXPOSE 8000
# The slim image has no curl, so Python's urllib calls /healthz (no I/O, just "process is
# up"); an error or a non-200 answer counts as a failed check.
# Loopback is always an allowed host, so this works with any ALLOWED_HOSTS.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).status != 200)"

# Listens on all interfaces inside the container; never auto-reloads; WORKERS (env, default 1)
# sets the number of processes. This command does NOT apply migrations: docker-compose.yml
# replaces it with "init-db, then run". If you start the image another way, run
# `python manage.py init-db` first.
CMD ["python", "manage.py", "run", "--host", "0.0.0.0", "--port", "8000", "--no-reload"]
