"""The default bind host must stay on loopback.

PodLens has no authentication or multi-tenant ownership layer, so a default of 0.0.0.0
would expose every endpoint -- transcript upload, comment collection, alignment
processing -- to anything that can reach the machine. The default is therefore
127.0.0.1, and a deployment that genuinely needs a different bind sets APP_HOST
explicitly. This test exists so that default cannot be loosened by accident.
"""
from __future__ import annotations

import pytest

from app.config import Settings

_WILDCARD_BINDS = {"0.0.0.0", "::", "[::]", "*"}


def test_code_default_bind_host_is_loopback():
    # _env_file=None reads the code default, ignoring any local .env.
    settings = Settings(_env_file=None)
    assert settings.app_host == "127.0.0.1"
    assert settings.app_host not in _WILDCARD_BINDS


def test_env_override_can_still_bind_elsewhere():
    """The loopback default is a default, not a restriction."""
    assert Settings(_env_file=None, app_host="0.0.0.0").app_host == "0.0.0.0"


@pytest.mark.parametrize("env_value", ["127.0.0.1", "0.0.0.0", "localhost"])
def test_app_host_is_read_from_the_environment(monkeypatch, env_value):
    monkeypatch.setenv("APP_HOST", env_value)
    assert Settings(_env_file=None).app_host == env_value


def test_env_example_documents_a_loopback_default():
    """The shipped example must not hand a new user a wildcard bind."""
    from pathlib import Path

    text = Path(__file__).resolve().parents[1].joinpath(".env.example").read_text(
        encoding="utf-8"
    )
    lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("APP_HOST=")]
    assert lines == ["APP_HOST=127.0.0.1"], lines
