"""Framework plumbing: settings, security, templating, static files, autoloading.

What lives where (``create_app()`` in ``app/main.py`` wires these together):

* ``config`` - ``Settings`` / ``get_settings()``: every setting, read from ``.env`` + the environment.
* ``logging_config`` - log format with the request id on every line.
* ``autoload`` - imports models/services/... at startup and auto-includes every router in ``app/routers``.
* ``templating`` - ``render()`` and the Jinja2 environment (filters, globals, default template context).
* ``url_params`` - the filtered ``params`` given to templates, plus safe-path and safe-redirect checks.
* ``static`` + ``minify`` - static folders (``/static``, ``/media``...) with on-the-fly JS/CSS minification.
* ``security_headers`` - CSP nonce + security headers on every response (``SecureFastAPI``).
* ``csrf`` - CSRF tokens for forms and ``fetch``, checked by a global dependency.
* ``rate_limit`` - the shared slowapi limiter, the default per-IP limit and the 429 page.
* ``security`` - bcrypt password hashing and the password policy.
* ``errors`` - exception handlers: HTML error pages for browsers, JSON for API clients.
"""
