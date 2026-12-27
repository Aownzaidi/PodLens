"""Centralized logging configuration for PodLens."""
from __future__ import annotations

import logging
import sys

_ACCESS_LOGGER_NAME = "uvicorn.access"
_GOOGLE_CALLBACK_PATH = "/auth/google/callback"


class GoogleCallbackQueryFilter(logging.Filter):
    """Drop the query string from the Google OAuth callback access-log line.

    uvicorn's access logger emits ``'%s - "%s %s HTTP/%s" %d'`` with
    ``args = (client_addr, method, full_path, http_version, status_code)``, and
    ``full_path`` still carries ``?code=...&state=...``. ``code`` is the one-time
    authorization code and ``state`` is that sign-in's CSRF token, so neither
    belongs in a log file. Only this one path is touched: every other access line
    keeps its query string.
    """

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        args = record.args
        if isinstance(args, tuple) and len(args) == 5:
            full_path = args[2]
            if isinstance(full_path, str) and "?" in full_path:
                path, _, _query = full_path.partition("?")
                if path == _GOOGLE_CALLBACK_PATH:
                    record.args = (args[0], args[1], path, args[3], args[4])
        return True


def install_access_log_redaction() -> None:
    """Attach the callback redaction filter to uvicorn's access logger, once.

    Safe to call whether or not uvicorn has already configured logging: started
    as ``uvicorn app.main:app``, uvicorn applies its own dictConfig before it
    imports the app, and that config adds handlers without clearing filters.
    """
    access_logger = logging.getLogger(_ACCESS_LOGGER_NAME)
    for existing in access_logger.filters:
        if isinstance(existing, GoogleCallbackQueryFilter):
            return
    access_logger.addFilter(GoogleCallbackQueryFilter())


def configure_logging(level: str = "INFO") -> None:
    # Installed before the early return below: under the normal uvicorn command
    # the root logger already has handlers by the time this runs.
    install_access_log_redaction()

    root = logging.getLogger()
    if root.handlers:
        # Already configured (e.g. reloader re-import) - just update level.
        root.setLevel(level)
        return

    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    root.addHandler(handler)
    root.setLevel(level)

    # Quiet down noisy third-party loggers unless explicitly debugging.
    for noisy in ("urllib3", "httpx", "googleapiclient.discovery_cache"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
