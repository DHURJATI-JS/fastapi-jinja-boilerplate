"""JSON API. Every router below this package is mounted under ``/api`` automatically.

Errors under ``/api/`` are always JSON, even for browsers (``wants_json`` in app/core/errors.py).
"""

# Read by include_routers() in app/core/autoload.py and applied to every router below here.
ROUTER_PREFIX = "/api"
ROUTER_TAGS = ["api"]
