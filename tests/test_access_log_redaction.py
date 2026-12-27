"""The Google sign-in callback must not be written to the access log with its query.

uvicorn's access logger prints the full path of every request, so a successful
Google sign-in used to leave

    127.0.0.1:1234 - "GET /auth/google/callback?code=4/0A...&state=xyz HTTP/1.1" 302

in the log. ``code`` is a one-time authorization code and ``state`` is the CSRF
token for that sign-in; neither belongs in a log file that gets copied around.

Only that one path loses its query string -- every other access line, including
other query strings, stays exactly as uvicorn wrote it.
"""
from __future__ import annotations

import logging

import pytest
from uvicorn.logging import AccessFormatter

from app.core.logging_config import configure_logging, install_access_log_redaction

ACCESS_LOGGER = "uvicorn.access"
ACCESS_FORMAT = '%s - "%s %s HTTP/%s" %d'


def _access_record(full_path: str, status: int = 302) -> logging.LogRecord:
    """A record shaped exactly as uvicorn.protocols.http emits one."""
    return logging.LogRecord(
        name=ACCESS_LOGGER,
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=ACCESS_FORMAT,
        args=("127.0.0.1:54321", "GET", full_path, "1.1", status),
        exc_info=None,
    )


@pytest.fixture()
def access_logger():
    """The real uvicorn.access logger, with its filters restored afterwards."""
    logger = logging.getLogger(ACCESS_LOGGER)
    saved = list(logger.filters)
    logger.filters.clear()
    try:
        yield logger
    finally:
        logger.filters.clear()
        logger.filters.extend(saved)


def _render(logger: logging.Logger, record: logging.LogRecord) -> str | None:
    """Run the record through the logger's filters, then uvicorn's own formatter."""
    for log_filter in logger.filters:
        if not log_filter.filter(record):
            return None
    return AccessFormatter(fmt="%(message)s", use_colors=False).format(record)


def test_the_google_callback_line_loses_code_and_state(access_logger):
    install_access_log_redaction()

    line = _render(
        access_logger,
        _access_record("/auth/google/callback?state=TOKEN_xyz&code=4%2F0ASECRETCODE"),
    )

    assert line is not None
    assert "/auth/google/callback" in line
    assert "code=" not in line
    assert "state=" not in line
    assert "4%2F0ASECRETCODE" not in line
    assert "TOKEN_xyz" not in line
    assert '"GET /auth/google/callback HTTP/1.1" 302' in line


def test_other_access_lines_keep_their_query_string(access_logger):
    install_access_log_redaction()

    unchanged = [
        "/api/analysis/12/comments?spam=false&page=2",
        "/auth/google/login?next=%2Findex.html",
        "/api/videos/dQw4w9WgXcQ/transcript-intelligence/status?transcript_id=4",
    ]
    for path in unchanged:
        line = _render(access_logger, _access_record(path, status=200))
        assert line is not None
        assert path in line


def test_a_callback_without_a_query_string_is_left_alone(access_logger):
    install_access_log_redaction()

    line = _render(access_logger, _access_record("/auth/google/callback"))

    assert line is not None
    assert '"GET /auth/google/callback HTTP/1.1" 302' in line


def test_the_filter_is_installed_even_when_uvicorn_configured_logging_first(
    access_logger,
):
    """Started as ``uvicorn app.main:app``, uvicorn sets up logging before importing
    the app, so the root logger already has handlers when configure_logging runs."""
    root = logging.getLogger()
    assert root.handlers, "this test is only meaningful once logging is configured"

    configure_logging("INFO")

    assert any(
        type(f).__name__ == "GoogleCallbackQueryFilter" for f in access_logger.filters
    )

    # Installing twice must not stack duplicate filters.
    before = len(access_logger.filters)
    install_access_log_redaction()
    assert len(access_logger.filters) == before
