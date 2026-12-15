"""Guard: the test session must never bind the app engine to a real database.

R6. Three API test files were creating Phase 4 tables in the repository's live
podlens.db because tests/conftest.py used os.environ.setdefault, which yields to any
DATABASE_URL already present in the environment. These tests fail loudly if that ever
regresses, instead of silently mutating a real database.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def test_database_url_env_var_is_the_in_memory_test_value():
    from tests.conftest import TEST_DATABASE_URL

    assert os.environ.get("DATABASE_URL") == TEST_DATABASE_URL, (
        "DATABASE_URL was overwritten during the session; the suite may be pointing at "
        "a real database."
    )

    from app.config import get_settings

    assert get_settings().database_url == TEST_DATABASE_URL, (
        "Settings resolved a different database_url than the test value. An app module "
        "was probably imported before tests/conftest.py set the environment variable."
    )


def test_app_engine_is_never_bound_to_a_real_database():
    from app.database.connection import engine

    url = engine.url
    assert url.get_backend_name() == "sqlite", f"Unexpected backend: {url}"

    database = url.database or ":memory:"
    if database == ":memory:":
        return  # in-memory is always safe

    resolved = Path(database).resolve()
    repo_root = Path(__file__).resolve().parents[1]

    assert not _is_within(resolved, repo_root), (
        f"App engine is bound to a database inside the repository: {resolved}. "
        "Tests must never write to podlens.db."
    )
    assert _is_within(resolved, Path(tempfile.gettempdir()).resolve()), (
        f"App engine is bound to an unexpected on-disk database: {resolved}."
    )
