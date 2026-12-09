"""HTTP routes. Every module in this package (recursively) that defines
``router = APIRouter(...)`` is included in the app automatically - no registration code.

* ``ROUTER_ORDER = 10`` in a module controls inclusion order (lower first, default 100).
* ``AUTOLOAD = False`` in a module skips it.
* A sub-package's ``__init__.py`` can set ``ROUTER_PREFIX``/``ROUTER_TAGS`` for everything
  below it (see ``api/``).

Create a new one with ``python manage.py new router <name>``.
"""
