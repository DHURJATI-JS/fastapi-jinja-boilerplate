"""Business logic. Every module here is auto-imported at startup.

Any public name defined in ``app/services/<module>.py`` can be imported directly from the
package - no import lines to maintain::

    from app.services import ClamAVClient, get_llm, create_user

Create a new one with ``python manage.py new service <name>``.
"""

from app.core.autoload import lazy_exports

# Module-level __getattr__/__dir__ (PEP 562) that find names in the submodules: see app/core/autoload.py.
__getattr__, __dir__ = lazy_exports(__name__)
