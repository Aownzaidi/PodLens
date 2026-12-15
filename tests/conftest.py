import os

# Unconditional, not setdefault: a DATABASE_URL already present in the environment
# (or inherited from a shell) must never win, or the whole suite runs against a real
# database. pydantic-settings resolves env vars above the .env file, and
# app/database/connection.py builds its engine at import time from get_settings(),
# so this must be set before the first app import below.
TEST_DATABASE_URL = "sqlite:///:memory:"
os.environ["DATABASE_URL"] = TEST_DATABASE_URL

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.models.database_models import Base  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "real_init_db: allow the FastAPI lifespan to run the real app.main.init_db "
        "(opts out of the autouse isolation fixture; only for tests that assert on "
        "schema initialization itself).",
    )


@pytest.fixture(autouse=True)
def _never_init_real_database(request, monkeypatch):
    """Stop any TestClient(app) lifespan from creating tables in a real database.

    R6. Three API test files previously created the Phase 4 tables inside the
    repository's live podlens.db, because the FastAPI lifespan calls init_db() ->
    Base.metadata.create_all(bind=engine) on the app's import-time engine. Every test
    fixture builds its own engine and calls create_all itself, so nothing in the suite
    depends on the lifespan doing it. Function-scoped because monkeypatch is.
    """
    if "real_init_db" in request.keywords:
        return
    monkeypatch.setattr("app.main.init_db", lambda: None)


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
