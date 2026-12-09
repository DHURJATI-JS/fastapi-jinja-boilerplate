"""Automatic discovery and import of routers, services, decorators, models...

Drop a module into one of the autoloaded packages and it is picked up on the next start:

* ``app/routers/**/*.py`` - every module that defines ``router = APIRouter(...)`` (or a
  ``routers = [...]`` list) is included in the app. A package ``__init__.py`` may set
  ``ROUTER_PREFIX = "/api"`` (and ``ROUTER_TAGS``) to prefix every router below it.
  Optional per-module knobs: ``ROUTER_ORDER = 10`` (lower first, default 100) and
  ``AUTOLOAD = False`` to skip a module.
* ``AUTOLOAD_PACKAGES`` (default: the models, services, decorators, schemas and utils
  packages of ``app``) - every module is imported at startup so registrations/side
  effects happen (e.g. SQLAlchemy models join ``Base.metadata``).
* :func:`lazy_exports` gives a package ``__getattr__``/``__dir__`` so any public name of
  any submodule can be imported from the package itself::

      from app.services import ClamAVClient      # defined in app/services/clamav.py
      from app.decorators import login_required  # defined in app/decorators/auth.py

Modules whose file name starts with ``_`` are never auto-imported; ``AUTOLOAD_EXCLUDE``
(env, comma separated, fnmatch patterns on the dotted name) excludes more. A module that
fails to import stops the app from starting (errors are not swallowed).

Wiring: ``create_app()`` (``app/main.py``) calls :func:`autoload` and then
:func:`include_routers`; ``app/db/init_db.py`` and ``migrations/env.py`` call
``autoload(["app.models"])`` so every table is known. The ``__init__.py`` of the models,
services, decorators, schemas, utils and middleware packages uses :func:`lazy_exports`.
"""

from __future__ import annotations

import fnmatch
import importlib
import inspect
import logging
import pkgutil
from collections.abc import Callable, Iterable, Sequence
from types import ModuleType
from typing import Any

from fastapi import APIRouter, FastAPI

logger = logging.getLogger(__name__)


def _is_excluded(name: str, exclude: Sequence[str]) -> bool:
    """Does the dotted module name match an ``AUTOLOAD_EXCLUDE`` pattern (fnmatch, case-sensitive)?"""
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in exclude)


def iter_module_names(package: str | ModuleType, *, recursive: bool = True,
                      exclude: Sequence[str] = ()) -> list[str]:
    """Return the dotted names of the modules inside ``package`` (sorted, deterministic)."""
    pkg = importlib.import_module(package) if isinstance(package, str) else package
    search_path = getattr(pkg, "__path__", None)
    if search_path is None:  # a plain module, not a package
        return []
    names: list[str] = []
    for info in sorted(pkgutil.iter_modules(search_path, prefix=pkg.__name__ + "."), key=lambda i: i.name):
        short = info.name.rsplit(".", 1)[-1]
        # Skipping a package also skips everything inside it (we never recurse into it).
        if short.startswith("_") or _is_excluded(info.name, exclude):
            continue
        names.append(info.name)
        if recursive and info.ispkg:
            names.extend(iter_module_names(info.name, recursive=True, exclude=exclude))
    return names


def import_modules(package: str, *, recursive: bool = True, exclude: Sequence[str] = ()) -> list[ModuleType]:
    """Import every module of ``package`` and return them."""
    return [importlib.import_module(name) for name in iter_module_names(package, recursive=recursive,
                                                                        exclude=exclude)]


def autoload(packages: Iterable[str], *, exclude: Sequence[str] = ()) -> dict[str, list[str]]:
    """Import all modules of every package in ``packages``; returns ``{package: [modules]}``."""
    loaded: dict[str, list[str]] = {}
    for package in packages:
        package = package.strip()
        if not package:
            continue
        modules = import_modules(package, exclude=exclude)
        loaded[package] = [m.__name__ for m in modules]
        for module in modules:
            _warn_name_collision(module)
        logger.debug("autoloaded %s: %s", package, loaded[package])
    return loaded


def _warn_name_collision(module: ModuleType) -> None:
    """``pkg/audit.py`` defining ``def audit`` makes ``from pkg import audit`` return the
    *module* (Python binds submodules as package attributes). Tell the developer."""
    short = module.__name__.rsplit(".", 1)[-1]
    if short in public_names(module):
        logger.warning("%s defines a public name %r equal to its own module name: `from %s import %s` "
                       "returns the module, not the object. Rename the file (e.g. %s_utils.py).",
                       module.__name__, short, module.__name__.rsplit(".", 1)[0], short, short)


# ------------------------------------------------------------------ routers
def _routers_of(module: ModuleType) -> list[APIRouter]:
    """The APIRouter objects a module exposes as ``router`` and/or in a ``routers`` list."""
    found: list[APIRouter] = []
    single = getattr(module, "router", None)
    if isinstance(single, APIRouter):
        found.append(single)
    many = getattr(module, "routers", None)
    if isinstance(many, (list, tuple)):
        found.extend(r for r in many if isinstance(r, APIRouter) and r is not single)
    return found


def _package_options(module: ModuleType, root: str) -> tuple[str, list[str]]:
    """Collect ROUTER_PREFIX / ROUTER_TAGS from the packages between ``root`` and ``module``."""
    prefix, tags = "", []
    parts = module.__name__.split(".")
    root_depth = len(root.split("."))
    # The root package and every package between it and the module (not the module itself):
    # for app.routers.api.v1.status that is app.routers, app.routers.api and app.routers.api.v1.
    for depth in range(root_depth, len(parts)):
        pkg = importlib.import_module(".".join(parts[:depth]))
        pkg_prefix = getattr(pkg, "ROUTER_PREFIX", "") or ""
        if pkg_prefix:
            prefix += "/" + pkg_prefix.strip("/")
        tags.extend(getattr(pkg, "ROUTER_TAGS", []) or [])
    return prefix, tags


def discover_routers(package: str = "app.routers", *,
                     exclude: Sequence[str] = ()) -> list[tuple[ModuleType, APIRouter]]:
    """Find ``(module, router)`` pairs in ``package``, ordered by ``ROUTER_ORDER`` then name.

    Each router object is included once. If a package ``__init__`` re-exports a router
    from a submodule (``from .panel import router``), it belongs to the deepest module that
    exposes it, so it gets that module's prefix and exclude rules.
    """
    owner: dict[int, tuple[ModuleType, APIRouter]] = {}  # id(router) -> (owning module, router)
    for module in import_modules(package, exclude=exclude):
        if getattr(module, "AUTOLOAD", True) is False:
            continue
        for router in _routers_of(module):
            seen = owner.get(id(router))
            if seen is None or len(module.__name__) > len(seen[0].__name__):  # deeper module wins
                owner[id(router)] = (module, router)
    pairs = list(owner.values())
    pairs.sort(key=lambda pair: (getattr(pair[0], "ROUTER_ORDER", 100), pair[0].__name__))
    return pairs


def include_routers(app: FastAPI, package: str = "app.routers", *,
                    exclude: Sequence[str] = ()) -> list[str]:
    """Include every discovered router into ``app``; returns the included module names.

    Called by ``create_app()`` with ``ROUTERS_PACKAGE``. Package ``ROUTER_PREFIX`` values are
    put in front of the router's own ``prefix``.
    """
    included: list[str] = []
    for module, router in discover_routers(package, exclude=exclude):
        prefix, tags = _package_options(module, package)
        app.include_router(router, prefix=prefix, tags=tags or None)
        included.append(module.__name__)
        logger.debug("router %s mounted at %r", module.__name__, prefix + router.prefix or "/")
    logger.info("auto-included %d router module(s) from %s", len(included), package)
    return included


# ------------------------------------------------------------- lazy exports
def public_names(module: ModuleType) -> list[str]:
    """``__all__`` if defined, else public functions/classes *defined* in the module."""
    explicit = getattr(module, "__all__", None)
    if explicit is not None:
        return list(explicit)
    names = []
    for name, obj in vars(module).items():
        if name.startswith("_"):
            continue
        if (inspect.isfunction(obj) or inspect.isclass(obj)) and getattr(obj, "__module__", None) == module.__name__:
            names.append(name)
    return names


def lazy_exports(package_name: str) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """Return ``(__getattr__, __dir__)`` implementing auto re-exports for a package.

    Usage in ``app/services/__init__.py``::

        from app.core.autoload import lazy_exports
        __getattr__, __dir__ = lazy_exports(__name__)

    Submodules are only imported when a name is first requested, which keeps import
    time low and tolerates submodules importing from each other.
    """
    found: dict[str, Any] = {}  # name -> object, filled on first lookup

    def _submodules() -> list[str]:
        """Direct (non-recursive) submodules of the package."""
        return iter_module_names(package_name, recursive=False)

    def __getattr__(name: str) -> Any:
        """Python calls this only for names the package does not have yet (PEP 562)."""
        # Dunder lookups (__path__, __wrapped__...) come from Python itself and from tools:
        # fail fast instead of importing every submodule.
        if name.startswith("__"):
            raise AttributeError(name)
        if name in found:
            return found[name]
        candidate = f"{package_name}.{name}"
        for module_name in _submodules():
            if module_name == candidate:  # `from pkg import submodule`
                return importlib.import_module(module_name)
        for module_name in _submodules():
            module = importlib.import_module(module_name)
            if name in public_names(module) and hasattr(module, name):
                found[name] = getattr(module, name)
                return found[name]
        raise AttributeError(f"module {package_name!r} has no attribute {name!r} "
                             f"(no public name {name!r} in any {package_name}.* module)")

    def __dir__() -> list[str]:
        """``dir(package)`` (and REPL tab-completion): every public name plus the submodule names."""
        names: set[str] = set()
        for module_name in _submodules():
            names.update(public_names(importlib.import_module(module_name)))
            names.add(module_name.rsplit(".", 1)[-1])
        return sorted(names)

    return __getattr__, __dir__
