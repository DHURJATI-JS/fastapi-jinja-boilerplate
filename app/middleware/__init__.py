"""Pure ASGI middleware (request context, body size limit). Wired up in ``app.main``.

Any public name can be imported from the package: ``from app.middleware import X``.
"""

from app.core.autoload import lazy_exports

# A module-level __getattr__ (PEP 562) runs for names not defined here: it finds the submodule
# that defines the requested name and imports it on first use (see app/core/autoload.py).
__getattr__, __dir__ = lazy_exports(__name__)
