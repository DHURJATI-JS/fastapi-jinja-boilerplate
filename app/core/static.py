"""Static folders: the main ``/static`` folder plus any number of extra folders.

Extra folders are declared in ``.env`` (``EXTRA_STATIC_DIRS``, comma separated). Each
entry is ``name[=url][|path]``::

    EXTRA_STATIC_DIRS=media,downloads=/files,assets=/assets|D:\\shared\\assets

* ``media``                 -> folder ``<project>/media`` served at ``/media``
* ``downloads=/files``      -> folder ``<project>/downloads`` served at ``/files``
* ``assets=/assets|D:\\...`` -> the given (absolute or project-relative) folder at ``/assets``

Missing folders are created automatically. Add one from the command line with
``python manage.py add-static <name> [--url /x] [--path dir]`` or at runtime (before the
app starts serving) with :func:`add_static_folder`.

Templates receive every folder's URL (already normalised) as ``static_urls`` -
``{{ static_urls.media }}`` -> ``/media`` - and can build cache-busted asset URLs with
``{{ static('css/app.css') }}`` or ``{{ static('logo.png', folder='media') }}``.

Wiring: ``create_app()`` (``app/main.py``) calls :func:`setup_static` after the routers are
included; every folder is served by ``MinifiedStaticFiles`` (``app/core/minify.py``).
Everything in a static folder is public: never put private files (uploads) there.
"""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import os
import posixpath
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI

from app.core.config import BASE_DIR, Settings
from app.core.minify import AssetMinifier, MinifiedStaticFiles
from app.core.url_params import safe_relative_path

logger = logging.getLogger(__name__)

# Folder name: starts with a letter, then letters, digits, _ or - (64 chars max).
_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
# URL prefix: one or more "/segment" parts made of URL-safe characters only.
_URL_RE = re.compile(r"^(/[A-Za-z0-9._~-]+)+$")

# MIME types the OS database may lack or get wrong (the Windows registry can map .js to
# text/plain, which browsers refuse to execute under X-Content-Type-Options: nosniff).
MIME_TYPES = {
    ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
    ".json": "application/json", ".map": "application/json", ".svg": "image/svg+xml",
    ".webp": "image/webp", ".avif": "image/avif", ".ico": "image/x-icon", ".png": "image/png",
    ".woff": "font/woff", ".woff2": "font/woff2", ".ttf": "font/ttf", ".otf": "font/otf",
    ".wasm": "application/wasm", ".webmanifest": "application/manifest+json", ".txt": "text/plain",
}


def register_mimetypes() -> None:
    """Pin the MIME types of common web assets (``create_app()`` calls it once at startup)."""
    for ext, mime in MIME_TYPES.items():
        mimetypes.add_type(mime, ext)


@dataclass(frozen=True)
class StaticFolder:
    """One static folder: ``name`` (as in ``static(..., folder=name)``), URL prefix and directory."""

    name: str
    url: str
    directory: Path


def normalize_url_prefix(url: str) -> str:
    """``"media/"`` -> ``"/media"``; rejects anything that is not a plain URL path."""
    cleaned = "/" + posixpath.normpath("/" + url.strip().replace("\\", "/")).strip("/")
    if cleaned == "/" or not _URL_RE.match(cleaned) or ".." in cleaned.split("/"):
        raise ValueError(f"invalid static URL prefix: {url!r}")
    return cleaned


def parse_static_spec(spec: str) -> tuple[str, str | None, str | None]:
    """Parse ``name[=url][|path]`` (see module docstring)."""
    spec = spec.strip()
    path: str | None = None
    if "|" in spec:
        spec, path = (part.strip() for part in spec.split("|", 1))
    url: str | None = None
    if "=" in spec:
        spec, url = (part.strip() for part in spec.split("=", 1))
    return spec, url or None, path or None


class StaticRegistry:
    """All static folders of the app, by name (``setup_static`` stores it as ``app.state.static``)."""

    def __init__(self) -> None:
        self._folders: dict[str, StaticFolder] = {}

    def __iter__(self) -> Iterator[StaticFolder]:
        return iter(self._folders.values())

    def __contains__(self, name: object) -> bool:
        return name in self._folders

    def get(self, name: str) -> StaticFolder:
        try:
            return self._folders[name]
        except KeyError:
            raise KeyError(f"unknown static folder {name!r}; known: {sorted(self._folders)}") from None

    def register(self, name: str, directory: str | os.PathLike[str] | None = None,
                 url: str | None = None, *, create: bool = True) -> StaticFolder:
        """Validate and add a folder (this does not mount it; see :func:`setup_static`).

        ``directory`` defaults to ``<project>/<name>`` (relative paths are relative to the
        project root) and ``url`` to ``/<name>``. Raises ``ValueError`` for a bad name, or a
        name / URL prefix that is taken or overlaps another folder.
        """
        if not _NAME_RE.match(name):
            raise ValueError(f"invalid static folder name {name!r} (letters, digits, _ and -)")
        prefix = normalize_url_prefix(url or f"/{name}")
        folder_path = Path(os.path.expandvars(os.path.expanduser(str(directory)))) if directory else BASE_DIR / name
        if not folder_path.is_absolute():
            folder_path = BASE_DIR / folder_path
        folder_path = folder_path.resolve()
        for existing in self._folders.values():
            if existing.name == name:
                raise ValueError(f"static folder {name!r} is already registered")
            if existing.url == prefix:
                raise ValueError(f"URL prefix {prefix!r} is already used by static folder {existing.name!r}")
            if prefix.startswith(existing.url + "/") or existing.url.startswith(prefix + "/"):
                # The outer mount would swallow every request for the inner one.
                raise ValueError(f"URL prefix {prefix!r} overlaps static folder {existing.name!r} "
                                 f"({existing.url}); use a separate prefix")
        if create:
            folder_path.mkdir(parents=True, exist_ok=True)
        folder = StaticFolder(name=name, url=prefix, directory=folder_path)
        self._folders[name] = folder
        return folder

    # --------------------------------------------------------------- urls
    def containing(self, path: Path) -> StaticFolder | None:
        """The static folder that ``path`` lives in (it would be publicly served), if any."""
        path = Path(path).resolve()
        for folder in self._folders.values():
            if path == folder.directory or folder.directory in path.parents:
                return folder
        return None

    def urls(self) -> dict[str, str]:
        """``{"static": "/static", "media": "/media", ...}`` - exposed to templates."""
        return {f.name: f.url for f in self._folders.values()}

    def asset_url(self, path: str, folder: str = "static", *, version: bool = True) -> str:
        """URL of ``path`` inside ``folder`` - normalised with OS path rules, cache-busted."""
        target = self.get(folder)
        clean = safe_relative_path(str(path))
        url = f"{target.url}/{quote(clean)}" if clean else target.url + "/"
        # "?v=<hash of mtime+size>" changes whenever the file changes, so browsers may cache the
        # file (STATIC_CACHE_MAX_AGE) and still fetch the new version right after a deploy.
        if version and clean:
            try:
                st = (target.directory / clean).stat()
            except OSError:
                return url  # missing file: plain URL, the browser gets a 404 (no template error)
            stamp = hashlib.blake2s(f"{st.st_mtime_ns}:{st.st_size}".encode(), digest_size=5).hexdigest()
            url += f"?v={stamp}"
        return url


def _mount(app: FastAPI, folder: StaticFolder, minifier: AssetMinifier | None, cache_control: str | None) -> None:
    """Serve ``folder`` at its URL prefix (the mount is named after the folder, so
    ``request.url_for(name, path=...)`` works too)."""
    app.mount(
        folder.url,
        MinifiedStaticFiles(directory=folder.directory, minifier=minifier, cache_control=cache_control),
        name=folder.name,
    )


def _check_route_collisions(app: FastAPI, registry: StaticRegistry) -> None:
    """A static prefix equal to a router prefix (e.g. "auth") would shadow those pages."""
    from fastapi.routing import iter_route_contexts
    from starlette.routing import Mount

    # iter_route_contexts also lists the routes inside included routers (app.routes only holds
    # lazy wrappers for those).
    for ctx in iter_route_contexts(app.routes):
        if isinstance(getattr(ctx, "original_route", None), Mount):
            continue  # static folders themselves
        path = getattr(ctx, "path", "") or ""
        for folder in registry:
            if path == folder.url or path.startswith(folder.url + "/"):
                raise ValueError(f"static folder {folder.name!r} ({folder.url}) collides with the route {path!r}; "
                                 "choose another URL prefix")


def setup_static(app: FastAPI, settings: Settings, minifier: AssetMinifier | None) -> StaticRegistry:
    """Create + mount ``STATIC_DIR`` and every ``EXTRA_STATIC_DIRS`` entry.

    Call it *after* the routers are included: mounts are matched after routes, and
    prefixes that collide with a route are rejected with a clear error.
    Called by ``create_app()`` in ``app/main.py``.
    """
    registry = StaticRegistry()
    registry.register("static", settings.STATIC_DIR, settings.STATIC_URL)
    for spec in settings.EXTRA_STATIC_DIRS:
        name, url, path = parse_static_spec(spec)
        try:
            registry.register(name, path, url)
        except ValueError as exc:
            raise ValueError(f"EXTRA_STATIC_DIRS entry {spec!r}: {exc}") from exc
    # Things that must never be publicly served from a static folder.
    if minifier is not None and (inside := registry.containing(minifier.cache_dir)):
        raise ValueError(f"MINIFY_CACHE_DIR ({minifier.cache_dir}) must not be inside the static folder "
                         f"{inside.name!r} ({inside.directory})")
    if inside := registry.containing(settings.UPLOAD_DIR):
        raise ValueError(f"UPLOAD_DIR ({settings.UPLOAD_DIR}) is inside the public static folder {inside.name!r}: "
                         "uploads would be downloadable without login. Use a private folder "
                         "(default: storage/uploads); files are served by /uploads/<id>/download.")
    _check_route_collisions(app, registry)
    cache_control = f"public, max-age={settings.STATIC_CACHE_MAX_AGE}" if settings.STATIC_CACHE_MAX_AGE > 0 else None
    for folder in registry:
        _mount(app, folder, minifier, cache_control)
        logger.info("static folder %r: %s -> %s", folder.name, folder.url, folder.directory)
    # Read later by templates (static(), static_urls), add_static_folder() and the startup
    # pre-minify in app/main.py (lifespan).
    app.state.static = registry
    app.state.static_cache_control = cache_control
    app.state.minifier = minifier
    return registry


def add_static_folder(app: FastAPI, name: str, directory: str | os.PathLike[str] | None = None,
                      url: str | None = None) -> StaticFolder:
    """Register + mount one more static folder on an existing app (call before serving)."""
    registry: StaticRegistry = app.state.static
    folder = registry.register(name, directory, url)
    _check_route_collisions(app, registry)
    _mount(app, folder, getattr(app.state, "minifier", None), getattr(app.state, "static_cache_control", None))
    return folder
