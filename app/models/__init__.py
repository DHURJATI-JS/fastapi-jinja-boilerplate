"""SQLAlchemy models. Every module here is imported automatically at startup.

Add ``app/models/<name>.py`` with a class deriving from ``app.db.Base`` and it is picked
up by ``create_all``/Alembic autogenerate, and importable as ``from app.models import X``.
"""

from app.core.autoload import lazy_exports

# A module-level __getattr__ (PEP 562) runs for names not defined here: it finds the submodule
# that defines the requested name and imports it on first use (see app/core/autoload.py).
__getattr__, __dir__ = lazy_exports(__name__)
