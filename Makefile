# Convenience targets (Linux/macOS; on Windows use install.bat / run.bat or the manage.py commands).
# The Python of the virtualenv that install.sh creates. Use another one with
# make test PY=python3 (or PY set in the environment: "?=" only sets PY if it is not set yet).
PY ?= .venv/bin/python

# These targets are command names, not files: without .PHONY, a file or folder called e.g.
# "test" would make `make test` think there is nothing to do.
.PHONY: install install-dev run test lint fmt services services-down migrate revision minify check

# Runs install.sh without prompts (--yes): creates .venv, installs the requirements, writes
# .env, starts the Docker services, applies the migrations and pre-builds the minified assets.
install:            ## one-click install
	bash install.sh --yes

# The same, plus the test and lint tools from requirements-dev.txt.
install-dev:
	bash install.sh --yes --dev

run:                ## dev server with reload
	$(PY) manage.py run

# Unit tests use SQLite and fakes. Tests that need real PostgreSQL / Redis / ClamAV are
# skipped unless TEST_DATABASE_URL / TEST_REDIS_URL / TEST_CLAMAV are set (see README).
test:
	$(PY) -m pytest

# Same ruff rules as CI (configured in pyproject.toml).
lint:
	$(PY) -m ruff check .

# Rewrites files: applies ruff's automatic fixes, then formats the code.
fmt:
	$(PY) -m ruff check --fix . && $(PY) -m ruff format .

services:           ## start postgres+pgvector, redis, clamav
	docker compose up -d db redis clamav

# Stops and removes the containers; the data volumes are kept (`docker compose down -v`
# would delete them).
services-down:
	docker compose down

# Enables the pgvector extension and applies all Alembic migrations (upgrade to head).
migrate:
	$(PY) manage.py init-db

# Autogenerates a migration in migrations/versions/ from your changes in app/models/.
# Read the generated file before committing it: autogenerate does not catch everything.
revision:           ## make revision m="add table"
	$(PY) manage.py db revision -m "$(m)"

# Pre-builds the minified JS/CSS cache. Optional: files are also minified on their first
# request, and at startup when MINIFY_PREBUILD=true.
minify:
	$(PY) manage.py minify

# Prints the configuration and checks that every service (database, Redis, ClamAV...) answers.
check:
	$(PY) manage.py check
