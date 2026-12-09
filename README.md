# FastAPI + Jinja2 Boilerplate

A batteries-included, secure-by-default starter for server-rendered FastAPI apps:

| Area | What you get |
|---|---|
| Web | FastAPI + Jinja2 with a `render("page.html", {...})` helper, auto-escaping everywhere |
| Security | Secweb headers (`nosniff`, `X-Frame-Options`, COOP/CORP/COEP, Referrer/Permissions-Policy, HSTS in prod) + **strict per-request nonce CSP**, CSRF on every form/fetch, bcrypt, **server-side sessions**, rate limiting (per IP and per account), body-size limit, open-redirect protection |
| Data | Async SQLAlchemy 2.1 on **PostgreSQL + pgvector** (HNSW cosine index), Alembic migrations |
| AI | **EmbeddingGemma** (`google/embeddinggemma-300m`) embeddings + per-user semantic search, any **OpenAI-compatible LLM gateway** (OpenAI, OpenRouter, LiteLLM, vLLM, Ollama, llama.cpp) with streaming chat |
| Infra | **Redis** (cache decorator + shared rate-limit storage), **ClamAV**-scanned private uploads |
| DX | **Auto-imported** routers / services / decorators / models / schemas / utils, **auto-minified JS + CSS** in every static folder, extra static folders on demand, `.env` → `os.environ` config, **one-click install** |

---

## Quick start

**Windows**: double-click **`install.bat`**, then **`run.bat`**, and open http://127.0.0.1:8000.

**Linux / macOS**:

```bash
bash install.sh        # or: make install
bash run.sh            # or: make run
```

Prerequisites: [Docker Desktop](https://www.docker.com/products/docker-desktop/) (for PostgreSQL, Redis and ClamAV) and Python 3.11 or newer. If no suitable Python is found, the installer offers to install [uv](https://docs.astral.sh/uv/), which brings its own Python.

The installer:

1. creates `.venv` (with `uv` when available, otherwise the `py` launcher / `python3.1x`);
2. installs `requirements.txt` + `requirements-ml.txt` (torch + sentence-transformers; CPU-only wheels on Linux);
3. creates `.env` from `.env.example` with a fresh `SECRET_KEY`, database password and free ports (`manage.py init-env`);
4. starts `db` (pgvector/pgvector:pg17), `redis` and `clamav` with `docker compose`, waits until they accept connections;
5. applies migrations (`manage.py init-db`) and pre-builds the minified assets;
6. optionally asks for a Hugging Face token (EmbeddingGemma is a gated model) and starts the server.

Options: `install.bat -NoML -Dev -NoDocker -Yes -Start` / `install.sh --no-ml --dev --no-docker --yes --start --gpu`. Running the installer again is safe: it keeps your `.env`, passwords and data.

> **EmbeddingGemma access**: accept the Gemma licence on https://huggingface.co/google/embeddinggemma-300m, create a read token at https://huggingface.co/settings/tokens and set `HF_TOKEN=` in `.env` (the installer can do this for you). Without a token, use `EMBEDDINGS_BACKEND=openai` with Ollama 0.12.7 or newer (`ollama pull embeddinggemma`) or `hash` (demo only).

---

## Where is what

```
app/
  main.py               app factory: middleware order, global dependencies, lifespan
  core/                 framework plumbing (you rarely need to change it)
    config.py           .env -> os.environ -> typed Settings (every setting lives here)
    templating.py       Jinja2 environment, render(), default template context
    url_params.py       URL parameter filter (the `params` template variable)
    static.py           static folders registry + mounting + safety checks
    minify.py           automatic JS/CSS minification with an on-disk cache
    security_headers.py Secweb headers + strict nonce CSP (also on 500s)
    csrf.py             CSRF tokens + the global check
    rate_limit.py       slowapi limiter (Redis, memory fallback), per-account limits
    security.py         bcrypt password hashing
    autoload.py         auto-import + router discovery
    errors.py           HTML/JSON error pages
  middleware/           pure-ASGI middleware (request id + current request, body limit)
  db/                   engine/session (DbSession dependency), Base + timestamps, init helpers
  models/      *auto*   SQLAlchemy models: User, UserSession, Document (pgvector), Upload
  schemas/     *auto*   Pydantic schemas (chat request/reply)
  services/    *auto*   business logic: users, auth_sessions, clamav, storage, embeddings,
                        llm, documents, redis_client, health, flash_messages
  decorators/  *auto*   login_required, csrf_exempt, cached, rate_limit, template
  routers/     *auto*   every `router = APIRouter()` is included (api/v1 -> /api/v1/...)
  utils/       *auto*   small helpers (text, URL redaction)
  templates/            Jinja2 templates (base, auth, errors, macros, one per page)
  static/               css/js/img (served minified)
media/                  extra public static folder (served at /media)
storage/uploads/        private uploads (git-ignored; only reachable through /uploads/<id>/download)
migrations/             Alembic (async, pgvector-aware)
tests/                  pytest suite (unit + opt-in live integration tests)
manage.py               CLI (see "Commands" below)
install.bat / scripts/install.ps1 / install.sh / run.bat / run.sh
docker-compose.yml / Dockerfile
```

`*auto*` = every module in the folder is imported at startup and its public names can be imported from the package itself, e.g. `from app.services import create_user, get_llm` or `from app.decorators import login_required`. Files starting with `_` are skipped; `AUTOLOAD_EXCLUDE` (fnmatch patterns such as `app.routers.ai`) skips more; `AUTOLOAD_ENABLED=false` turns the eager import off. Templates hide links to excluded routers automatically (`has_route()`).

Scaffold new pieces (nothing to register by hand):

```bash
python manage.py new router blog        # app/routers/blog.py + app/templates/blog/index.html -> /blog
python manage.py new service billing    # app/services/billing.py
python manage.py new decorator audit    # app/decorators/audit_decorator.py, exports `audit`
python manage.py new model invoice      # then: python manage.py db revision -m "add invoice"
python manage.py new schema invoice
```

Router modules may set `ROUTER_ORDER = 10` (inclusion order) or `AUTOLOAD = False`. A sub-package `__init__.py` with `ROUTER_PREFIX = "/api"` prefixes every router below it (see `app/routers/api/`).

> A module should not be named like the function it exports (`audit.py` defining `audit()`): Python binds the package attribute to the submodule, so `from app.decorators import audit` would return the module. That is why the scaffold writes `audit_decorator.py`.

## How a request flows

```
SecurityHeadersMiddleware     security headers + a fresh CSP nonce on every response, even 500s
└ RequestContextMiddleware    X-Request-ID; makes the request available to render()
  └ TrustedHostMiddleware     rejects Host headers not in ALLOWED_HOSTS
    └ CORSMiddleware          only when CORS_ORIGINS is set
      └ BodySizeLimit         413 above MAX_REQUEST_SIZE_MB
        └ GZip, SessionMiddleware (signed cookie: session token, CSRF secret, flash messages)
          └ global dependencies, in order:
              1. default rate limit (RATE_LIMIT_DEFAULT per client)
              2. CSRF check on POST/PUT/PATCH/DELETE
              3. bind the Request object (get_current_request())
              4. load the logged-in user from the server-side session (None if anonymous)
            → your endpoint (auto-included from app/routers/**) → render("page.html", {...})
static folders (/static, /media, ...) are matched after every route
```

Errors anywhere in that chain become an HTML page for browsers and JSON for API clients (`/api/...` or `Accept: application/json`), see `app/core/errors.py`.

---

## Configuration: `.env` → `os.environ` → `Settings`

At startup `.env` is loaded into `os.environ` (real environment variables always win), then validated into `app.core.config.Settings`. `ENV_FILE=/path/to/other.env` selects another file. Use whichever is convenient:

```python
from app.core.config import get_settings, env
settings = get_settings()
settings.DATABASE_URL                 # typed + validated
os.environ["DATABASE_URL"]            # raw value
env("WORKERS", 1, int)                # raw value with a cast
```

Lists are comma separated (`ALLOWED_HOSTS=a.com,b.com`); `KEY=` means "use the default". Every setting is documented in [`.env.example`](.env.example). Change one from the CLI with `python manage.py env-set KEY value` (`--stdin` keeps secrets out of the shell history).

---

## Rendering templates

```python
from app.core.templating import render

@router.get("/about")
async def about():
    return render("about.html", {"title": "About us"})
```

Only the template path and your context dict are needed: the current request is picked up automatically (pass `request=` if you prefer). **By default every template receives the request and its arguments as-is**, plus security values and helpers:

| Variable | Content |
|---|---|
| `request` | the Starlette request |
| `args` / `query_params` | raw query parameters, exactly as received |
| `path_params` | raw path parameters |
| `params` | path + query parameters **filtered first** (see below) |
| `csp_nonce` | per-request nonce: `<script nonce="{{ csp_nonce }}">` |
| `csrf_token`, `csrf_input()`, `csrf_meta()` | CSRF token / hidden input / meta tags |
| `static_urls` | URL of every static folder: `{{ static_urls.media }}` |
| `static(path, folder="static")` | cache-busted asset URL: `{{ static('css/app.css') }}` |
| `url_path(name, **params)` / `url_for(...)` | relative / absolute route URLs |
| `has_route(name)` | whether a route exists (links to optional/excluded routers) |
| `current_user`, `get_flashed_messages()` | logged-in user (`id`, `email`) or `None`, one-time messages |

Your own context wins over the defaults. Alternatives: `@template("page.html")` on an endpoint that returns a dict, `render_string(...)` for e-mails/fragments, `@context_processor` to add per-request values everywhere.

Auto-escaping is on for every template (any extension) and for string templates; the `safe_url` filter only lets http(s)/relative links through.

### The `params` filter

`params` contains the URL parameters after this pipeline (rules configurable from the environment):

1. keys must look like identifiers and pass `URL_PARAM_ALLOWLIST` / `URL_PARAM_BLOCKLIST` (secrets such as `token`, `password` never reach templates);
2. values are NFKC-normalised; control, zero-width and bidi characters and NUL bytes are removed; HTML characters `< > " ' \`` are stripped (`URL_PARAM_STRIP_HTML`); length capped (`URL_PARAM_MAX_LENGTH`);
3. values that look like file paths are normalised with the OS path rules (`os.path`): drive letters, absolute roots and `..` segments are removed, so `../../etc/passwd` becomes `etc/passwd`;
4. `javascript:`, `vbscript:` and `data:` values are dropped.

Open http://127.0.0.1:8000/?name=%3Cscript%3E&file=..%2F..%2Fetc%2Fpasswd to compare `args` and `params` side by side.

---

## Static folders & automatic minification

* `app/static` is served at `/static`; every folder in `EXTRA_STATIC_DIRS` (default `media`) is created if missing and mounted too. Format: `name[=url][|path]`, e.g. `EXTRA_STATIC_DIRS=media,downloads=/files,assets=/assets|D:\shared\assets`.
* Add one from the CLI (creates the folder and updates `.env`): `python manage.py add-static assets --url /assets`, or in code before the app starts: `add_static_folder(app, "assets")`.
* **Every `.js`/`.mjs`/`.css` in every static folder is served minified** (rjsmin/rcssmin) from a content-addressed cache: edit a file and the next request gets a freshly minified copy; `*.min.*` files are untouched; `python manage.py minify` (and startup) pre-builds the cache. Known minifier pitfalls are guarded (JS with nested template literals is served unminified; spaces in quoted CSS `url()` are encoded).
* Safety checks at startup: overlapping URL prefixes, a static prefix that collides with a route, and `UPLOAD_DIR` / `MINIFY_CACHE_DIR` inside a public folder are refused with a clear error.
* Correct MIME types are pinned at startup (important with `nosniff`; the Windows registry can map `.js` to `text/plain`).

---

## Security model

**Headers** (`app/core/security_headers.py`): Secweb's header builders produce `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Cross-Origin-*-Policy`, `X-Permitted-Cross-Domain-Policies`, `X-DNS-Prefetch-Control`, `Origin-Agent-Cluster`, `X-XSS-Protection: 0` and HSTS (production). A pure-ASGI middleware adds them to **every** response (including 404/413/429/500) together with a strict CSP:

```
default-src 'self'; script-src 'nonce-<random>' 'strict-dynamic'; style-src 'self' 'nonce-<random>';
img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'
```

Every `<script>` (inline or `src=`) needs `nonce="{{ csp_nonce }}"`; inline event handlers (`onclick=`), `javascript:` URLs and `style=""` attributes are blocked by design. Extra sources: `CSP_EXTRA_*_SRC`. Only `/docs`, `/docs/oauth2-redirect` and `/redoc` skip the CSP, and only while the API docs are enabled (off in production).

> Why not `SecWeb(app, script_nonce=True)`? Secweb 2.0 keeps the nonce in module globals (concurrent requests get each other's nonce, responses repeat it) and its middleware appends duplicate headers and misses 500s. This project uses Secweb's validated header values but applies them with its own middleware.

**CSRF** (`app/core/csrf.py`): a session-bound secret, masked differently in every page (BREACH-safe), plus an Origin/Referer check. Forms: `{{ csrf_input() }}`. `fetch()`: `static/js/app.js` adds the `X-CSRF-Token` header automatically from `<meta name="csrf-token">`. The check runs as a global dependency on every POST/PUT/PATCH/DELETE; opt out with `@csrf_exempt` (below the route decorator) or `CSRF_EXEMPT_PATHS`.

**Sessions & auth**: the signed cookie only carries a random session token; the `user_sessions` table stores its SHA-256 with an absolute expiry (`SESSION_MAX_AGE`). Every request re-checks it, so logout, expiry and deactivating a user take effect immediately, and `revoke_all_sessions(db, user_id)` logs a user out everywhere (e.g. after a password change). Passwords: bcrypt (12 rounds, in a worker thread, 72-byte limit enforced, rehash on login when the cost changes, constant-time behaviour for unknown users). The session is rotated on login (no session fixation). Use the `CurrentUser` / `OptionalUser` dependencies or `@login_required`.

**Rate limiting** (slowapi): `RATE_LIMIT_DEFAULT` for every route per client IP, `@limiter.limit("5/minute")` per route (the AI, search and upload routes count per logged-in user via `key_func=user_or_ip_key`), `@limiter.exempt`. Login has two limits: `RATE_LIMIT_LOGIN` per IP and `RATE_LIMIT_LOGIN_ACCOUNT` per e-mail address (stops guessing spread over many IPs). Counters live in Redis (shared by all workers) and fall back to memory if Redis is down. Behind a reverse proxy, set `FORWARDED_ALLOW_IPS` to the proxy address so the real client IP is used.

**Uploads**: extension allowlist + magic-byte check + size limit + per-user quota (`UPLOAD_QUOTA_MB`) + **ClamAV scan before anything is written** + random file names. Files live in the private `UPLOAD_DIR` (default `storage/uploads`), never in a static folder; only their owner can download (`/uploads/<id>/download`, always as an attachment) or delete them. Uploads are refused (503) when the scanner is unreachable unless `CLAMAV_FAIL_OPEN=true`.

---

## Database & migrations

```bash
python manage.py init-db                         # CREATE EXTENSION vector + alembic upgrade head
python manage.py db revision -m "add invoice"    # autogenerate (pgvector types handled)
python manage.py db upgrade | downgrade | current | history
```

`DbSession` (`app.db.session`) gives one `AsyncSession` per request; endpoints commit explicitly. Server-generated columns (`created_at`, `updated_at`) are fetched with `RETURNING`, so they can be read right after an insert or update. `DB_AUTO_CREATE=true` creates missing tables at startup (handy in development); `init-db` adopts such a database into Alembic.

## Embeddings & semantic search

`app/services/embeddings.py` — backends selected by `EMBEDDINGS_BACKEND`:

* `local` — EmbeddingGemma through sentence-transformers (CPU/GPU), 768 dims or Matryoshka 512/256/128 via `EMBEDDING_DIM`; uses the model's query/document prompts;
* `openai` — any OpenAI-compatible `/v1/embeddings`: Ollama 0.12.7+ (`ollama pull embeddinggemma`), llama.cpp (`llama-server --embeddings -ub 2048`), vLLM, TEI; prompts are prepended automatically;
* `hash` — dependency-free lexical hashing for tests/demos.

**Where the model is stored**: EmbeddingGemma (about 1.2 GB) is not part of the repository and the installer does not bundle it. It is downloaded on first use (or at startup with `EMBEDDINGS_PRELOAD=true`) into the Hugging Face cache: `~/.cache/huggingface` on your machine (set `HF_HOME` to move it), the `hfcache` volume in Docker. `.gitignore` and `.dockerignore` also exclude model files kept inside the project (`/models/`, `/saved_model/`, `*.safetensors`, `*.gguf`, `*.bin`, ...), so they are never committed or copied into the image.

`app/services/documents.py` stores vectors in `documents.embedding vector(768)` with an HNSW cosine index and searches with `ORDER BY embedding <=> :query`. Search requires login and only ever returns the user's own documents: try `/search`, or `GET /api/v1/search?q=...`.

## LLM gateway

```python
from app.services.llm import get_llm
reply = await get_llm().chat([{"role": "user", "content": "Hello"}])
async for delta in get_llm().stream_chat(messages): ...
vectors = await get_llm().embed(["text"])
```

Configure `LLM_BASE_URL` (must include `/v1`), `LLM_API_KEY` (empty for local servers), `LLM_MODEL`. `/ai/chat` streams answers over Server-Sent Events. The SDK's implicit `OPENAI_*` environment variables (organisation, project, custom headers) are never sent to third-party gateways.

## Redis

`get_redis()` / `RedisDep` give the shared async client. `@cached(ttl=60)` caches async function results (JSON) and skips Redis transparently when it is down (a circuit breaker avoids waiting on a dead server). Keys are namespaced by `CACHE_KEY_PREFIX` (default: the app name), so several apps can share one Redis. Arguments that are not plain values (a DB session, a request, a user object) must be named in `ignore=` or covered by a `key=` function: guessing could serve one user's data to another.

```python
@cached(ttl=300, ignore=("db",))
async def top_documents(db: AsyncSession, limit: int) -> list[dict]: ...

@cached(ttl=60, key=lambda user: str(user.id))
async def user_stats(user: User) -> dict: ...
```

---

## Commands

```bash
python manage.py run [--reload | --no-reload] [--host H] [--port P] [--workers N]
python manage.py check                # settings + which services are reachable
python manage.py routes               # every route and static mount
python manage.py init-env [--force]   # create .env (new SECRET_KEY, DB password, free ports)
python manage.py env-set KEY value    # change one .env value (--stdin for secrets)
python manage.py wait-services        # wait until the database and Redis accept connections
python manage.py init-db | db ...     # migrations
python manage.py create-user EMAIL    # asks for the password (or --password-stdin)
python manage.py minify | add-static | new ...
python manage.py scan FILE            # scan a file with ClamAV
python manage.py embed "some text"    # try the embedding backend
python manage.py gen-secret
```

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest
ruff check .
```

Unit tests run on SQLite with fakes (no services needed). Live integration tests are opt-in:

```bash
docker compose up -d
TEST_DATABASE_URL=postgresql+asyncpg://app:<password>@127.0.0.1:5432/app \
TEST_REDIS_URL=redis://127.0.0.1:6379/0 TEST_CLAMAV=127.0.0.1:3310 python -m pytest
```

CI (`.github/workflows/ci.yml`) runs lint, the unit tests on Python 3.11–3.14, the integration tests against real PostgreSQL/Redis/ClamAV containers, and a Docker build smoke test.

## Docker

* `docker compose up -d` — PostgreSQL + pgvector, Redis, ClamAV (ports bound to 127.0.0.1).
* `docker compose --profile app up -d --build` — also the app itself (runs migrations, then uvicorn). `INSTALL_ML=false` builds a slimmer image without torch.
* Probes: `/healthz` (process up, no I/O) and `/readyz` (database reachable; 503 otherwise). Both are exempt from rate limiting. The full service report is on `/dashboard` and `/api/v1/status` (login required).

## Production checklist

* `APP_ENV=production`, a 32+ char `SECRET_KEY` (`python manage.py gen-secret`), `DEBUG=false`.
* `ALLOWED_HOSTS=your.domain` (`*` is refused in production); serve over HTTPS (HSTS, secure `__Host-` session cookie and `upgrade-insecure-requests` switch on automatically).
* `FORWARDED_ALLOW_IPS=<reverse proxy IP/CIDR>`; `WORKERS=<n>`; Redis enabled (shared rate limits); `CACHE_KEY_PREFIX` if the Redis is shared.
* `DB_AUTO_CREATE=false`; run `python manage.py init-db` on deploy. Managed PostgreSQL: an admin must run `CREATE EXTENSION vector` once.
* Back up the database **and** `UPLOAD_DIR`; keep `.env` readable by the app user only (`manage.py check` warns otherwise).
* Give ClamAV ~3 GB RAM; keep `CLAMAV_MAX_STREAM_MB` equal to clamd's `StreamMaxLength`.

## Troubleshooting

* **Slow requests on Windows** — use `127.0.0.1`, not `localhost`, in URLs (`.env` already does).
* **`--reload` does not restart on Windows** — start from a real terminal (`run.bat`); IDE consoles sometimes disable Ctrl+C events that uvicorn uses.
* **"Could not load the embedding model"** — set `HF_TOKEN` (gated model) or switch `EMBEDDINGS_BACKEND`. After a failure the model is retried after 60 seconds (restart to retry at once).
* **Uploads return 503** — ClamAV is still starting (`docker compose ps`) or not running; `CLAMAV_ENABLED=false` for local experiments.
* **Port already in use** — change `PORT`, `POSTGRES_PORT`, `REDIS_PORT` or `CLAMAV_PORT` in `.env` (and `DATABASE_URL`/`REDIS_URL` accordingly). A first `install` picks free ports by itself.
* `python manage.py check` shows which services are reachable.

---

## License

Copyright © 2026 Dhurjati Sharma. Released under the [MIT License](LICENSE), with no warranty and no liability: read the disclaimer below before you use it.

---

## Disclaimer

This software is provided **"as is", without warranty of any kind**, express or implied, including but not limited to the warranties of merchantability, fitness for a particular purpose and non-infringement. **In no event shall the authors or contributors be liable** for any claim, damages or other liability, whether in an action of contract, tort or otherwise, arising from, out of or in connection with the software or its use. This includes, for example, data loss, security breaches, service outages, costs of third-party services and any consequential damages.

**You are solely responsible** for how you use, configure, deploy, secure and operate this software and anything built with it, including compliance with the laws and regulations that apply to you (for example data protection and privacy rules for the personal data and files your users submit).

The security features described above (CSP, CSRF protection, server-side sessions, rate limiting, upload checks and virus scanning) reduce risk but **cannot guarantee security**: no malware scanner detects everything, and default settings are not a substitute for your own review. Review the code, keep dependencies up to date and have your deployment tested before it handles real users or sensitive data.

Third-party software, models and services used by this project (FastAPI, PostgreSQL, Redis, ClamAV, EmbeddingGemma, LLM providers and others) are subject to their own licences and terms, which you must review and accept yourself. In particular, EmbeddingGemma is governed by Google's Gemma terms of use. AI-generated output (chat answers, search rankings) may be wrong and must not be relied on without checking.
