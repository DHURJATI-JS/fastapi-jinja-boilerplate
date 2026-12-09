"""Pydantic request/response schemas. Every public class in ``app/schemas/*.py`` can be
imported from the package directly: ``from app.schemas import ChatRequest``.
"""

from app.core.autoload import lazy_exports

# Module-level __getattr__/__dir__ (PEP 562) that find names in the submodules: see app/core/autoload.py.
__getattr__, __dir__ = lazy_exports(__name__)
