#!/usr/bin/env bash
# One-click installer for Linux / macOS:   bash install.sh
#
#   --no-docker   do not start PostgreSQL/Redis/ClamAV containers
#   --no-ml       skip torch/sentence-transformers (EMBEDDINGS_BACKEND=hash; use openai for Ollama)
#   --gpu         keep the CUDA build of torch (default on Linux: CPU-only wheel, much smaller)
#   --dev         also install pytest, ruff, ...
#   --start       start the server when done
#   --yes         never prompt: installs uv if needed, skips the HF token question, starts only with --start
#   --python X.Y  Python version for the venv (default 3.12)
#
# What it does (safe to re-run: an existing .venv, .env and database are kept):
#   1. creates .venv with uv, or with a Python 3.11-3.15 found on PATH (offers to install uv if none)
#   2. installs requirements.txt, requirements-ml.txt (unless --no-ml), requirements-dev.txt (--dev)
#   3. creates .env with fresh secrets and free ports (manage.py init-env)
#   4. starts PostgreSQL+pgvector, Redis and ClamAV with docker compose, waits for the database and Redis
#   5. applies the database migrations (manage.py init-db) and pre-builds the minified JS/CSS
#   6. asks for a Hugging Face token (optional), then offers to start the server
# Without a terminal (CI, piped input) it behaves as if --yes was given.
# Note: --help prints lines 2-10 of this file (the sed command below): keep the option list there.

# Stop at the first failing command (-e), on unset variables (-u) and on failures inside pipes (pipefail).
set -euo pipefail

# Work from the project folder (where this script lives), wherever it was started from.
cd "$(dirname "$0")"
ROOT="$(pwd)"

# Defaults, then the command-line options (listed at the top of this file).
NO_DOCKER=0; NO_ML=0; GPU=0; DEV=0; START=0; YES=0; PYVER="3.12"; PY_REQUESTED=0
while [ $# -gt 0 ]; do
  case "$1" in
    --no-docker) NO_DOCKER=1 ;;
    --no-ml) NO_ML=1 ;;
    --gpu) GPU=1 ;;
    --dev) DEV=1 ;;
    --start) START=1 ;;
    --yes|-y) YES=1 ;;
    --python) shift; PYVER="${1:?--python needs a version}"; PY_REQUESTED=1 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
[[ "$PYVER" =~ ^3\.[0-9]+$ ]] || { echo "--python must look like 3.12 (got '$PYVER')" >&2; exit 2; }
[ -t 0 ] || YES=1  # no terminal -> no prompts

# Output helpers: a cyan "==> step" heading, green progress lines, yellow warnings (ANSI colours).
step() { printf '\n\033[36m==> %s\033[0m\n' "$1"; }
ok()   { printf '    \033[32m%s\033[0m\n' "$1"; }
warn() { printf '    \033[33m%s\033[0m\n' "$1"; }

echo "FastAPI + Jinja2 boilerplate installer"
echo "Project: $ROOT"

# ------------------------------------------------------------------ 1. venv
step "Python virtual environment (.venv)"
PY="$ROOT/.venv/bin/python"
if [ -d .venv ] && [ ! -x "$PY" ]; then
  # e.g. a Windows venv (Scripts\python.exe) in a shared folder: keep it, out of the way.
  BACKUP=".venv.old-$(date +%Y%m%d-%H%M%S)"
  warn ".venv is not a virtual environment for this OS: renaming it to $BACKUP"
  mv .venv "$BACKUP"
fi
# Keep an existing venv. Otherwise prefer uv (it downloads the requested Python if needed);
# --seed also puts pip into the venv, so `.venv/bin/python -m pip` works later.
if [ -x "$PY" ]; then
  ok "already exists"
elif command -v uv >/dev/null 2>&1; then
  uv venv .venv --python "$PYVER" --seed
else
  # No uv: use the first installed Python 3.11-3.15, trying the requested version first.
  FOUND=""; FOUND_VER=""
  for candidate in "python$PYVER" python3.12 python3.13 python3.14 python3.11 python3.15 python3; do
    if command -v "$candidate" >/dev/null 2>&1 &&
       "$candidate" -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 15) else 1)' 2>/dev/null; then
      FOUND="$candidate"
      FOUND_VER="$("$candidate" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
      break
    fi
  done
  if [ -z "$FOUND" ]; then
    warn "No Python 3.11-3.15 found and uv is not installed."
    # Offer to install uv (it brings its own Python) with Astral's official install script.
    # --yes, or no terminal, answers yes.
    ANSWER="n"
    if [ "$YES" = 0 ]; then read -r -p "    Install uv (https://docs.astral.sh/uv) now? [Y/n] " ANSWER || true; fi
    if [ "$YES" = 1 ] || [ -z "$ANSWER" ] || [[ "$ANSWER" =~ ^[Yy] ]]; then
      if command -v curl >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
      elif command -v wget >/dev/null 2>&1; then
        wget -qO- https://astral.sh/uv/install.sh | sh
      else
        echo "Neither curl nor wget is installed. Install one (e.g. sudo apt install curl) or install" >&2
        echo "Python 3.12 (e.g. sudo apt install python3.12 python3.12-venv), then re-run." >&2
        exit 1
      fi
      # The uv installer puts uv in ~/.local/bin, which may not be on this shell's PATH yet.
      export PATH="$HOME/.local/bin:$PATH"
      uv venv .venv --python "$PYVER" --seed
    else
      echo "Install Python 3.12 (e.g. sudo apt install python3.12 python3.12-venv) and re-run." >&2
      exit 1
    fi
  else
    if [ "$PY_REQUESTED" = 1 ] && [ "$FOUND_VER" != "$PYVER" ]; then
      warn "Python $PYVER was not found; using Python $FOUND_VER instead."
    fi
    "$FOUND" -m venv .venv || { echo "venv failed - on Debian/Ubuntu: sudo apt install python3-venv" >&2; exit 1; }
  fi
fi
ok "$("$PY" --version)"

# Install packages into the venv: with uv when it is available (much faster), else with the venv's pip.
pip_install() {
  if command -v uv >/dev/null 2>&1; then uv pip install --python "$PY" "$@"; else "$PY" -m pip install "$@"; fi
}

# ---------------------------------------------------------- 2. requirements
step "Installing Python packages"
# Without uv, upgrade the venv's own pip first (an old pip may not find wheels for recent packages).
command -v uv >/dev/null 2>&1 || "$PY" -m pip install --upgrade pip
pip_install -r requirements.txt
if [ "$NO_ML" = 1 ]; then
  warn "skipping the ML extras (--no-ml): EMBEDDINGS_BACKEND=hash (or openai with Ollama embeddinggemma)"
else
  # On Linux the default torch wheel bundles CUDA (~2.5 GB). Installing the CPU-only build first
  # means requirements-ml.txt finds torch already there and does not download the CUDA one.
  if [ "$(uname -s)" = "Linux" ] && [ "$GPU" = 0 ]; then
    ok "installing CPU-only torch (pass --gpu for the CUDA build)"
    pip_install torch --index-url https://download.pytorch.org/whl/cpu
  fi
  pip_install -r requirements-ml.txt
fi
if [ "$DEV" = 1 ]; then pip_install -r requirements-dev.txt; fi

# ----------------------------------------------------------------- 3. .env
step "Configuration (.env)"
# init-env only creates a missing .env (an existing one is never overwritten). With --no-ml the new
# file uses the "hash" embeddings backend, which needs no ML packages.
ENV_EXISTED=0; [ -f .env ] && ENV_EXISTED=1
if [ "$NO_ML" = 1 ]; then "$PY" manage.py init-env --embeddings-backend hash; else "$PY" manage.py init-env; fi
if [ "$ENV_EXISTED" = 1 ]; then
  # Keep the embeddings backend consistent with what was just installed.
  # Value of the last EMBEDDINGS_BACKEND= line in .env, without quotes or spaces. "|| true":
  # a .env without that line is fine (grep's "no match" must not stop the script).
  BACKEND="$({ grep -E '^EMBEDDINGS_BACKEND=' .env || true; } | tail -1 | cut -d= -f2- | tr -d "'\" ")"
  if [ "$NO_ML" = 1 ] && { [ "$BACKEND" = "local" ] || [ -z "$BACKEND" ]; }; then
    warn "EMBEDDINGS_BACKEND was 'local' but the ML extras are not installed: switching to 'hash'"
    "$PY" manage.py env-set EMBEDDINGS_BACKEND hash
  elif [ "$NO_ML" = 0 ] && [ "$BACKEND" = "hash" ]; then
    warn "EMBEDDINGS_BACKEND is 'hash' (not semantic). For EmbeddingGemma run:"
    warn "  .venv/bin/python manage.py env-set EMBEDDINGS_BACKEND local"
  fi
fi

# ------------------------------------------------------------- 4. services
# Start the backing services with Docker when possible. When Docker is missing or not running, the
# install still continues: it prints what to run later and skips the migrations (step 5).
SERVICES_UP=0
if [ "$NO_DOCKER" = 1 ]; then
  step "Docker services skipped (--no-docker)"
  warn "Point DATABASE_URL / REDIS_URL / CLAMAV_HOST in .env at your own services."
elif ! command -v docker >/dev/null 2>&1; then
  step "Docker not found"
  warn "Install Docker (https://docs.docker.com/engine/install/) and re-run, or point .env at existing services."
elif ! docker info >/dev/null 2>&1; then
  step "Docker is installed but not running (or needs sudo / the docker group)"
  warn "Start it, then run: docker compose up -d && .venv/bin/python manage.py init-db"
elif ! docker compose version >/dev/null 2>&1; then
  step "Docker Compose v2 plugin not found"
  warn "Install it (e.g. sudo apt install docker-compose-v2 or docker-compose-plugin), then run:"
  warn "  docker compose up -d && .venv/bin/python manage.py init-db"
else
  step "Starting PostgreSQL (pgvector), Redis and ClamAV with Docker"
  # Only the backing services: the app itself runs from .venv (its container is an optional profile).
  # Then wait up to 3 minutes for PostgreSQL and Redis. ClamAV keeps loading its signatures in the
  # background; uploads are refused until it is ready.
  docker compose up -d db redis clamav
  "$PY" manage.py wait-services --timeout 180
  SERVICES_UP=1
fi

# ------------------------------------------------------- 5. database + assets
# Migrations need the database, so they only run when step 4 started it. minify needs no services.
if [ "$SERVICES_UP" = 1 ]; then
  step "Database migrations"
  "$PY" manage.py init-db
fi
step "Pre-building minified JS/CSS"
"$PY" manage.py minify

# ------------------------------------------------------- 6. HF token prompt
# Only with the ML extras, when someone can answer, and while HF_TOKEN in .env is still empty.
if [ "$NO_ML" = 0 ] && [ "$YES" = 0 ] && grep -qE '^HF_TOKEN=\s*$' .env; then
  step "EmbeddingGemma access (optional)"
  echo "    google/embeddinggemma-300m is gated: accept its licence on huggingface.co, then"
  echo "    create a read token at https://huggingface.co/settings/tokens"
  # -s: the token is not shown while it is typed or pasted.
  read -r -s -p "    Paste your Hugging Face token (Enter to skip): " TOKEN || true
  echo
  if [ -n "${TOKEN:-}" ]; then
    # Through stdin, so the token never appears in the process list.
    printf '%s\n' "$TOKEN" | "$PY" manage.py env-set HF_TOKEN --stdin
  else
    warn "skipped - add HF_TOKEN to .env later"
  fi
fi

# ------------------------------------------------------------------- done
step "Done"
ok "Start the app:   bash run.sh     (or .venv/bin/python manage.py run)"
ok "Then open:       http://127.0.0.1:8000"
ok "Check services:  .venv/bin/python manage.py check"

# Start the server now with --start, or if the user says yes. `exec` replaces this script with the
# server, so Ctrl+C goes straight to it.
if [ "$START" = 1 ]; then
  exec "$PY" manage.py run
elif [ "$YES" = 0 ]; then
  read -r -p "Start the server now? [Y/n] " ANSWER || true
  if [ -z "${ANSWER:-}" ] || [[ "$ANSWER" =~ ^[Yy] ]]; then exec "$PY" manage.py run; fi
fi
