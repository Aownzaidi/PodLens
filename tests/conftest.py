import os

# Unconditional, not setdefault: a DATABASE_URL already present in the environment
# (or inherited from a shell) must never win, or the whole suite runs against a real
# database. pydantic-settings resolves env vars above the .env file, and
# app/database/connection.py builds its engine at import time from get_settings(),
# so this must be set before the first app import below.
TEST_DATABASE_URL = "sqlite:///:memory:"
os.environ["DATABASE_URL"] = TEST_DATABASE_URL

# Automatic transcript preparation is off for the whole suite, so no existing
# Analyze test can start a real fetch. Set as an environment variable rather
# than as a fixture because tests build their own Settings(_env_file=None, ...)
# and pydantic-settings reads the environment for those too. The tests that are
# about this feature pass auto_transcript_on_analyze=True themselves, with fake
# providers.
os.environ["AUTO_TRANSCRIPT_ON_ANALYZE"] = "false"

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
    config.addinivalue_line(
        "markers",
        "real_auth: do not auto-authenticate /api/* requests (opts out of the autouse "
        "_api_requests_are_authenticated fixture). Used by tests that exercise the "
        "gate itself -- signed out, unapproved, approved.",
    )


@pytest.fixture(autouse=True)
def _api_requests_are_authenticated(request):
    """Let the pre-auth API tests keep calling /api/* without signing in.

    Every /api/* route now depends on app.api.auth.require_approved_user, so
    without this the ~200 existing API tests would all get 401. They are about
    analysis, alignment and timeline behaviour, not about who is asking, so the
    dependency is overridden with a stand-in approved account.

    This is a *test* override via app.dependency_overrides -- there is deliberately
    no setting, env var or production flag that disables the gate, so this cannot
    leak into a running server.

    Tests that assert on the gate itself mark themselves `real_auth` to opt out.
    """
    if "real_auth" in request.keywords:
        yield
        return

    from app.api.auth import require_approved_user
    from app.main import app
    from app.models.database_models import User

    def _approved_test_user() -> User:
        # Not added to any session: the gate only reads is_approved/is_admin, and a
        # detached instance keeps this fixture independent of each test's own engine.
        return User(
            id=-1,
            email="tests@podlens.local",
            name="Test User",
            is_approved=True,
            is_admin=False,
            failed_attempts=0,
        )

    app.dependency_overrides[require_approved_user] = _approved_test_user
    try:
        yield
    finally:
        app.dependency_overrides.pop(require_approved_user, None)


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


@pytest.fixture(autouse=True)
def _forget_youtube_network_block():
    """Start every test with no remembered "YouTube blocked this network" note.

    caption_service remembers such a refusal process-wide for ten minutes so the
    next episode does not pay the same wasted round trip. That memory would
    otherwise leak from whichever test provokes a block into every test after
    it, and make the suite order-dependent.
    """
    from app.services.caption_service import reset_network_block_for_testing

    reset_network_block_for_testing()
    yield
    reset_network_block_for_testing()


@pytest.fixture(autouse=True)
def _forget_background_transcript_threads():
    """Start every test with no record of a previous test's preparation thread."""
    from app.services.transcript_preparation_service import (
        reset_transcript_preparation_for_testing,
    )

    reset_transcript_preparation_for_testing()
    yield
    reset_transcript_preparation_for_testing()
