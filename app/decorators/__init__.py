"""Reusable decorators/dependencies. Every module here is auto-imported at startup and any
public name can be imported from the package directly::

    from app.decorators import login_required, csrf_exempt, cached, rate_limit, template

Create a new one with ``python manage.py new decorator <name>``.
"""

from app.core.autoload import lazy_exports

# A module-level __getattr__ (PEP 562) runs for names not defined here: it finds the submodule
# that defines the requested name and imports it on first use (see app/core/autoload.py).
__getattr__, __dir__ = lazy_exports(__name__)
