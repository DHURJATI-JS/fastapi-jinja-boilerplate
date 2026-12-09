"""Logging configuration (console, request id in every line).

:func:`configure_logging` is called by ``create_app()`` (``app/main.py``). The ``[request id]``
in each line comes from ``RequestIdLogFilter`` (``app/middleware/request_context.py``) and is
``-`` outside a request.
"""

from __future__ import annotations

import logging
import logging.config

from app.core.config import Settings

# dictConfig runs once per process, although create_app() may run several times (tests):
# running it again would replace every handler on the root logger, including ones that
# others attached (e.g. pytest's log capture).
_configured = False


def configure_logging(settings: Settings) -> None:
    """Log to the console with the request id on every line; later calls only change the level."""
    global _configured
    if _configured:
        logging.getLogger().setLevel(settings.LOG_LEVEL)
        return
    logging.config.dictConfig({
        "version": 1,
        "disable_existing_loggers": False,  # keep loggers created before this call (module loggers, uvicorn)
        # "()" names a class to instantiate; the filter sets record.request_id for the format below.
        "filters": {"request_id": {"()": "app.middleware.request_context.RequestIdLogFilter"}},
        "formatters": {
            "default": {"format": "%(asctime)s %(levelname)-7s [%(request_id)s] %(name)s: %(message)s"},
        },
        "handlers": {
            "console": {"class": "logging.StreamHandler", "formatter": "default", "filters": ["request_id"]},
        },
        "root": {"level": settings.LOG_LEVEL, "handlers": ["console"]},
        # Chatty libraries: only warnings and errors.
        "loggers": {
            "httpx": {"level": "WARNING"},
            "httpcore": {"level": "WARNING"},
            "multipart": {"level": "WARNING"},
            "python_multipart": {"level": "WARNING"},
            "sentence_transformers": {"level": "WARNING"},
            "urllib3": {"level": "WARNING"},
        },
    })
    _configured = True
