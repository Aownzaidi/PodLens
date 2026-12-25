"""Authentication: sign-up, sign-in, lockout, the /api/* gate, and Google OpenID.

Every test here marks itself ``real_auth`` so that the autouse fixture in
conftest.py -- which signs the rest of the suite in automatically -- gets out of
the way and the gate is exercised for real.

All of it runs against a fresh in-memory SQLite database per test. Nothing
touches podlens.db.
"""
from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import re
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings, get_settings
from app.database.connection import get_db
from app.main import app
from app.models.database_models import Base, User
from app.services import auth_service

pytestmark = pytest.mark.real_auth


GOOD_PASSWORD = "Correct-Horse-Battery!"
OTHER_PASSWORD = "incorrect horse battery"


@pytest.fixture()
def session_factory(monkeypatch):
    monkeypatch.setattr("app.main.init_db", lambda: None)
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


@pytest.fixture()
def auth_settings():
    """Settings that ignore the developer's real .env, so results are deterministic."""
    return Settings(_env_file=None)


@pytest.fixture()
def make_client(session_factory, auth_settings):
    """Build a TestClient, optionally with overridden settings (e.g. ADMIN_EMAILS)."""

    def _build(settings: Settings | None = None) -> TestClient:
        def override_get_db():
            db = session_factory()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_settings] = lambda: (settings or auth_settings)
        return TestClient(app)

    yield _build
    app.dependency_overrides.clear()


@pytest.fixture()
def client(make_client):
    with make_client() as test_client:
        yield test_client


@pytest.fixture()
def db(session_factory):
    session = session_factory()
    try:
        yield session
    finally:
        session.close()


def signup(client: TestClient, email="user@example.com", name="Test Person", password=GOOD_PASSWORD):
    return client.post(
        "/auth/signup", json={"name": name, "email": email, "password": password}
    )


def approve(db, email: str) -> None:
    user = auth_service.get_user_by_email(db, email)
    user.is_approved = True
    db.commit()


def code_of(response) -> str:
    return response.json()["detail"]["code"]


# ---------------------------------------------------------------------------
# Sign-up
# ---------------------------------------------------------------------------


def test_signup_creates_an_approved_account_and_signs_it_in(client, db):
    response = signup(client)

    assert response.status_code == 201
    assert response.json() == {
        "email": "user@example.com",
        "name": "Test Person",
        "is_approved": True,
        "is_admin": False,
        "role": "user",
    }
    # Signed in and approved immediately: /auth/me and /api/* work right away.
    assert client.get("/auth/me").status_code == 200
    assert client.get("/api/history").status_code == 200

    user = auth_service.get_user_by_email(db, "user@example.com")
    assert user is not None
    assert user.is_approved is True
    assert user.is_admin is False
    assert user.google_sub is None
    assert user.last_login_at is not None


def test_signup_stores_a_bcrypt_hash_and_never_the_password(client, db):
    signup(client)

    user = auth_service.get_user_by_email(db, "user@example.com")
    assert user.password_hash != GOOD_PASSWORD
    assert user.password_hash.startswith("$2")  # bcrypt digest prefix
    assert auth_service.verify_password(GOOD_PASSWORD, user.password_hash)
    assert not auth_service.verify_password(OTHER_PASSWORD, user.password_hash)


def test_signup_lowercases_the_email(client, db):
    response = signup(client, email="  MiXeD.Case@Example.COM  ")

    assert response.status_code == 201
    assert response.json()["email"] == "mixed.case@example.com"
    assert auth_service.get_user_by_email(db, "MIXED.CASE@EXAMPLE.COM") is not None


def test_signup_rejects_a_duplicate_email_with_email_taken(client):
    assert signup(client).status_code == 201

    response = signup(client, name="Someone Else")

    assert response.status_code == 409
    assert code_of(response) == "email_taken"


def test_signup_rejects_a_duplicate_email_in_a_different_case(client):
    assert signup(client, email="person@example.com").status_code == 201

    response = signup(client, email="PERSON@example.com")

    assert response.status_code == 409
    assert code_of(response) == "email_taken"


@pytest.mark.parametrize("password", ["", "short", "1234567"])
def test_signup_rejects_a_password_under_eight_characters(client, password):
    response = signup(client, password=password)

    assert response.status_code == 400
    assert code_of(response) == "weak_password"


def test_signup_accepts_exactly_eight_characters(client):
    assert signup(client, password="Abcd123!").status_code == 201


def test_signup_rejects_a_malformed_email(client):
    response = signup(client, email="not-an-email")

    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Sign-in
# ---------------------------------------------------------------------------


def test_login_succeeds_and_resets_the_failure_counter(client, db):
    signup(client)
    client.post("/auth/logout")

    # Two failures, then the right password.
    for _ in range(2):
        client.post("/auth/login", json={"email": "user@example.com", "password": OTHER_PASSWORD})

    response = client.post(
        "/auth/login", json={"email": "user@example.com", "password": GOOD_PASSWORD}
    )

    assert response.status_code == 200
    assert response.json()["email"] == "user@example.com"
    user = auth_service.get_user_by_email(db, "user@example.com")
    assert user.failed_attempts == 0
    assert user.locked_until is None


def test_login_with_an_unknown_email_returns_404_no_account(client):
    response = client.post(
        "/auth/login", json={"email": "nobody@example.com", "password": GOOD_PASSWORD}
    )

    assert response.status_code == 404
    assert code_of(response) == "no_account"
    assert "Create one" in response.json()["detail"]["message"]


def test_login_with_a_wrong_password_returns_401_bad_credentials(client, db):
    signup(client)

    response = client.post(
        "/auth/login", json={"email": "user@example.com", "password": OTHER_PASSWORD}
    )

    assert response.status_code == 401
    assert code_of(response) == "bad_credentials"
    assert auth_service.get_user_by_email(db, "user@example.com").failed_attempts == 1


def test_login_is_case_insensitive_on_the_email(client):
    signup(client, email="person@example.com")

    response = client.post(
        "/auth/login", json={"email": "PERSON@Example.com", "password": GOOD_PASSWORD}
    )

    assert response.status_code == 200


def test_fifth_failed_attempt_locks_the_account_for_fifteen_minutes(client, db):
    signup(client)

    codes = []
    for _ in range(5):
        response = client.post(
            "/auth/login", json={"email": "user@example.com", "password": OTHER_PASSWORD}
        )
        codes.append((response.status_code, code_of(response)))

    # Four rejections, then the fifth attempt reports the lock itself.
    assert codes[:4] == [(401, "bad_credentials")] * 4
    assert codes[4] == (429, "locked")

    user = auth_service.get_user_by_email(db, "user@example.com")
    assert user.failed_attempts == 5
    locked_until = user.locked_until.replace(tzinfo=timezone.utc)
    remaining = locked_until - datetime.now(timezone.utc)
    assert timedelta(minutes=14) < remaining <= timedelta(minutes=15)


def test_a_locked_account_is_refused_even_with_the_right_password(client, db):
    signup(client)
    for _ in range(5):
        client.post("/auth/login", json={"email": "user@example.com", "password": OTHER_PASSWORD})

    response = client.post(
        "/auth/login", json={"email": "user@example.com", "password": GOOD_PASSWORD}
    )

    assert response.status_code == 429
    assert code_of(response) == "locked"


def test_login_works_again_once_the_lock_has_expired(client, db):
    signup(client)
    for _ in range(5):
        client.post("/auth/login", json={"email": "user@example.com", "password": OTHER_PASSWORD})

    user = auth_service.get_user_by_email(db, "user@example.com")
    user.locked_until = datetime.now(timezone.utc) - timedelta(seconds=1)
    db.commit()

    response = client.post(
        "/auth/login", json={"email": "user@example.com", "password": GOOD_PASSWORD}
    )

    assert response.status_code == 200


def test_an_expired_lock_plus_one_mistake_does_not_relock(client, db):
    """The counter resets with the lock, so attempt 1 of the next round is a 401."""
    signup(client)
    for _ in range(5):
        client.post("/auth/login", json={"email": "user@example.com", "password": OTHER_PASSWORD})

    user = auth_service.get_user_by_email(db, "user@example.com")
    user.locked_until = datetime.now(timezone.utc) - timedelta(seconds=1)
    db.commit()

    response = client.post(
        "/auth/login", json={"email": "user@example.com", "password": OTHER_PASSWORD}
    )

    assert response.status_code == 401
    assert code_of(response) == "bad_credentials"
    db.expire_all()
    assert auth_service.get_user_by_email(db, "user@example.com").failed_attempts == 1


def test_a_google_only_account_cannot_be_signed_into_with_a_password(client, db):
    db.add(User(email="google@example.com", name="G", google_sub="sub-1", is_approved=True))
    db.commit()

    response = client.post(
        "/auth/login", json={"email": "google@example.com", "password": GOOD_PASSWORD}
    )

    assert response.status_code == 401
    assert code_of(response) == "bad_credentials"


# ---------------------------------------------------------------------------
# Session, /auth/me and sign-out
# ---------------------------------------------------------------------------


def test_me_returns_401_not_signed_in_when_signed_out(client):
    response = client.get("/auth/me")

    assert response.status_code == 401
    assert code_of(response) == "not_signed_in"


def test_me_reports_an_unapproved_account_rather_than_403(client, db):
    """The /auth/me endpoint reports status without 403 even if approval is false."""
    signup(client)
    user = auth_service.get_user_by_email(db, "user@example.com")
    user.is_approved = False
    db.commit()

    response = client.get("/auth/me")

    assert response.status_code == 200
    assert response.json()["is_approved"] is False


def test_logout_clears_the_session(client):
    signup(client)
    assert client.get("/auth/me").status_code == 200

    response = client.post("/auth/logout")

    assert response.status_code == 200
    assert response.json() == {"signed_out": True}
    assert client.get("/auth/me").status_code == 401


def test_logout_succeeds_when_already_signed_out(client):
    assert client.post("/auth/logout").status_code == 200


def test_session_cookie_is_httponly_and_lax(client):
    response = signup(client)

    set_cookie = response.headers["set-cookie"]
    assert "podlens_session=" in set_cookie
    assert "httponly" in set_cookie.lower()
    assert "samesite=lax" in set_cookie.lower()
    # cookie_secure defaults to false for local http development.
    assert "secure" not in set_cookie.lower()


def session_middleware_options() -> dict:
    """The options app.main handed to SessionMiddleware."""
    from starlette.middleware.sessions import SessionMiddleware

    for middleware in app.user_middleware:
        if middleware.cls is SessionMiddleware:
            return dict(middleware.kwargs)
    raise AssertionError("app.main installs no SessionMiddleware")


def test_session_middleware_is_configured_as_specified():
    """The cookie's own flags, including the one COOKIE_SECURE drives.

    Asserted on the installed middleware rather than by rebuilding the app:
    https_only is read once at construction, and reloading app.main would swap the
    app object out from under every other test module in the suite.
    """
    options = session_middleware_options()

    assert options["session_cookie"] == "podlens_session"
    assert options["same_site"] == "lax"
    assert options["max_age"] == 15 * 24 * 60 * 60
    assert options["secret_key"], "the session cookie is signed with an empty key"

    # The Secure flag is wired directly to COOKIE_SECURE, asserted against the very
    # settings object app.main built itself.
    from app.main import settings as main_settings

    assert options["https_only"] is main_settings.cookie_secure


def test_cookie_secure_setting_drives_https_only(monkeypatch):
    """COOKIE_SECURE=true in the environment reaches Settings.cookie_secure.

    Paired with the assertion above that https_only *is* settings.cookie_secure,
    this covers the Secure flag without rebuilding the application.
    """
    assert Settings(_env_file=None).cookie_secure is False
    assert Settings(_env_file=None, cookie_secure=True).cookie_secure is True

    monkeypatch.setenv("COOKIE_SECURE", "true")
    assert Settings(_env_file=None).cookie_secure is True
    monkeypatch.setenv("COOKIE_SECURE", "false")
    assert Settings(_env_file=None).cookie_secure is False


def test_a_session_for_a_deleted_account_is_treated_as_signed_out(client, db):
    signup(client)
    user = auth_service.get_user_by_email(db, "user@example.com")
    db.delete(user)
    db.commit()

    response = client.get("/auth/me")

    assert response.status_code == 401
    assert code_of(response) == "not_signed_in"


# ---------------------------------------------------------------------------
# The /api/* gate
# ---------------------------------------------------------------------------

# One endpoint per router included under /api, so the gate is shown to cover all
# four modules, not just app/api/routes.py.
GATED_PATHS = [
    "/api/history",
    "/api/analysis/1/status",
    "/api/videos/abc/transcript/status",
    "/api/videos/abc/comment-alignment",
    "/api/videos/abc/sentiment-timeline",
]


@pytest.mark.parametrize("path", GATED_PATHS)
def test_api_returns_401_not_signed_in_when_signed_out(client, path):
    response = client.get(path)

    assert response.status_code == 401
    assert code_of(response) == "not_signed_in"


@pytest.mark.parametrize("path", GATED_PATHS)
def test_api_returns_403_pending_approval_for_an_unapproved_account(client, db, path):
    signup(client)
    user = auth_service.get_user_by_email(db, "user@example.com")
    user.is_approved = False
    db.commit()

    response = client.get(path)

    assert response.status_code == 403
    assert code_of(response) == "pending_approval"


def test_api_returns_200_for_an_approved_account(client):
    signup(client)

    response = client.get("/api/history")

    assert response.status_code == 200
    assert response.json() == []


def test_approval_takes_effect_without_signing_in_again(client, db):
    """Approval state is read per request, not baked into the cookie."""
    signup(client)
    user = auth_service.get_user_by_email(db, "user@example.com")
    user.is_approved = False
    db.commit()
    assert client.get("/api/history").status_code == 403

    approve(db, "user@example.com")

    assert client.get("/api/history").status_code == 200


def test_revoking_approval_closes_the_api_immediately(client, db):
    signup(client)
    approve(db, "user@example.com")
    assert client.get("/api/history").status_code == 200

    user = auth_service.get_user_by_email(db, "user@example.com")
    user.is_approved = False
    db.commit()

    assert client.get("/api/history").status_code == 403


def test_post_api_routes_are_gated_too(client):
    """The gate is on the router, so it covers writes, not just reads."""
    response = client.post("/api/analyze", json={"url": "https://youtu.be/dQw4w9WgXcQ"})

    assert response.status_code == 401
    assert code_of(response) == "not_signed_in"


def api_operations() -> list[tuple[str, str]]:
    """Every (method, path) the app publishes under /api/, from its OpenAPI schema."""
    operations = []
    for path, methods in app.openapi()["paths"].items():
        if not path.startswith("/api/"):
            continue
        for method in methods:
            if method.lower() in {"get", "post", "put", "patch", "delete"}:
                operations.append((method.upper(), path))
    return sorted(operations)


def test_every_api_operation_is_gated(client):
    """No /api/* operation may escape the gate -- enumerated, not hand-listed.

    Checked against the published schema rather than a fixed list, so an endpoint
    added to any of the four API modules is covered by this test the day it
    appears. "1" substitutes for every path parameter, which is valid for both the
    int and the str ones.
    """
    operations = api_operations()
    assert len(operations) > 10, f"only found {len(operations)} /api/ operations"

    for method, template in operations:
        path = re.sub(r"\{[^}]+\}", "1", template)
        response = client.request(method, path, json={})
        assert response.status_code == 401, (
            f"{method} {template} answered {response.status_code}, not 401, while "
            "signed out"
        )
        assert code_of(response) == "not_signed_in", f"{method} {template}"


def test_auth_routes_and_static_assets_stay_public(client):
    """The sign-in page must load for a signed-out visitor."""
    assert client.post("/auth/logout").status_code == 200
    for path in ("/login.html", "/css/login.css", "/js/login.js"):
        assert client.get(path).status_code == 200, f"{path} is not publicly served"


# ---------------------------------------------------------------------------
# ADMIN_EMAILS auto-approval
# ---------------------------------------------------------------------------


def test_an_admin_email_is_auto_approved_on_signup(make_client, db):
    settings = Settings(_env_file=None, admin_emails="boss@example.com, other@example.com")
    with make_client(settings) as admin_client:
        response = admin_client.post(
            "/auth/signup",
            json={"name": "Boss", "email": "BOSS@example.com", "password": GOOD_PASSWORD},
        )

        assert response.status_code == 201
        assert response.json()["is_approved"] is True
        assert response.json()["is_admin"] is True
        # An admin reaches the API with no approval step.
        assert admin_client.get("/api/history").status_code == 200

    user = auth_service.get_user_by_email(db, "boss@example.com")
    assert user.is_admin is True and user.is_approved is True


def test_a_non_admin_email_is_approved_without_admin_privileges(make_client):
    settings = Settings(_env_file=None, admin_emails="boss@example.com")
    with make_client(settings) as test_client:
        response = test_client.post(
            "/auth/signup",
            json={"name": "Rando", "email": "rando@example.com", "password": GOOD_PASSWORD},
        )

        assert response.status_code == 201
        assert response.json()["is_approved"] is True
        assert response.json()["is_admin"] is False


def test_an_account_added_to_admin_emails_later_is_promoted_on_next_login(make_client, db):
    """Otherwise ADMIN_EMAILS would be useless for an account that already exists."""
    with make_client() as plain_client:
        assert plain_client.post(
            "/auth/signup",
            json={"name": "Boss", "email": "boss@example.com", "password": GOOD_PASSWORD},
        ).json()["is_admin"] is False

    settings = Settings(_env_file=None, admin_emails="boss@example.com")
    with make_client(settings) as admin_client:
        response = admin_client.post(
            "/auth/login", json={"email": "boss@example.com", "password": GOOD_PASSWORD}
        )

    assert response.status_code == 200
    assert response.json()["is_admin"] is True
    assert response.json()["is_approved"] is True


def test_admin_emails_parsing_ignores_blanks_and_case():
    settings = Settings(_env_file=None, admin_emails=" A@x.com , ,B@X.COM,")

    assert settings.admin_email_set() == frozenset({"a@x.com", "b@x.com"})
    assert settings.is_admin_email("a@X.com") is True
    assert settings.is_admin_email("c@x.com") is False
    assert settings.is_admin_email(None) is False


def test_empty_admin_emails_approves_nobody():
    settings = Settings(_env_file=None, admin_emails="")

    assert settings.admin_email_set() == frozenset()
    assert settings.is_admin_email("anyone@example.com") is False


# ---------------------------------------------------------------------------
# Google OpenID Connect
# ---------------------------------------------------------------------------


class FakeGoogleClient:
    """Stands in for authlib's StarletteOAuth2App.

    Only the two coroutines the routes actually call are implemented.
    """

    def __init__(self, token=None, raises: Exception | None = None):
        self._token = token
        self._raises = raises
        self.redirect_uri = None

    async def authorize_redirect(self, request, redirect_uri):
        from fastapi.responses import RedirectResponse

        self.redirect_uri = redirect_uri
        return RedirectResponse(url="https://accounts.google.com/o/oauth2/v2/auth?stub=1", status_code=302)

    async def authorize_access_token(self, request):
        if self._raises is not None:
            raise self._raises
        return self._token


def google_token(sub="google-sub-123", email="g@example.com", name="G Person", verified=True):
    return {"userinfo": {"sub": sub, "email": email, "name": name, "email_verified": verified}}


@pytest.fixture()
def google_client(make_client, monkeypatch):
    """A client whose Google provider is a stub, with Google credentials present."""

    def _build(token=None, raises=None, settings: Settings | None = None):
        fake = FakeGoogleClient(token=token, raises=raises)
        monkeypatch.setattr("app.api.auth.get_google_client", lambda _settings: fake)
        configured = settings or Settings(
            _env_file=None,
            google_client_id="test-client-id",
            google_client_secret="test-client-secret",
            oauth_redirect_url="http://testserver/auth/google/callback",
        )
        return make_client(configured), fake

    return _build


def test_google_login_redirects_to_google(google_client):
    build, fake = google_client()
    with build as test_client:
        response = test_client.get("/auth/google/login", follow_redirects=False)

    assert response.status_code == 302
    assert "accounts.google.com" in response.headers["location"]
    assert fake.redirect_uri == "http://testserver/auth/google/callback"


def test_google_callback_creates_and_signs_in_a_new_account(google_client, db):
    build, _ = google_client(token=google_token())
    with build as test_client:
        response = test_client.get("/auth/google/callback?code=x&state=y", follow_redirects=False)

        assert response.status_code == 303
        # ?signin=google is what lets index.html tell a failed hand-back apart
        # from an ordinary signed-out visit; the path is still the app home.
        assert response.headers["location"] == "/?signin=google"
        # The redirect landed the browser in a signed-in, auto-approved session.
        me = test_client.get("/auth/me")
        assert me.status_code == 200
        assert me.json()["email"] == "g@example.com"
        assert me.json()["is_approved"] is True
        assert me.json()["is_admin"] is False
        assert test_client.get("/api/history").status_code == 200

    user = auth_service.get_user_by_email(db, "g@example.com")
    assert user.google_sub == "google-sub-123"
    assert user.password_hash is None
    assert user.last_login_at is not None


def test_google_callback_refuses_an_unverified_email(google_client, db):
    build, _ = google_client(token=google_token(verified=False))
    with build as test_client:
        response = test_client.get("/auth/google/callback?code=x", follow_redirects=False)

        assert response.status_code == 303
        assert response.headers["location"] == "/login.html?error=email_not_verified"
        assert test_client.get("/auth/me").status_code == 401

    assert auth_service.get_user_by_email(db, "g@example.com") is None


def test_google_callback_accepts_email_verified_as_the_string_true(google_client):
    build, _ = google_client(token=google_token(verified="true"))
    with build as test_client:
        test_client.get("/auth/google/callback?code=x", follow_redirects=False)

        assert test_client.get("/auth/me").status_code == 200


def test_google_callback_matches_an_existing_account_by_google_sub(google_client, db):
    db.add(
        User(
            email="existing@example.com",
            name="Existing",
            google_sub="google-sub-123",
            is_approved=True,
        )
    )
    db.commit()

    build, _ = google_client(token=google_token(email="existing@example.com"))
    with build as test_client:
        test_client.get("/auth/google/callback?code=x", follow_redirects=False)

        assert test_client.get("/api/history").status_code == 200

    assert db.execute(select(User)).scalars().all().__len__() == 1


def test_google_callback_links_a_password_account_by_email(google_client, db):
    """A user who signed up with a password then clicks Continue with Google."""
    with_password = User(
        email="both@example.com",
        name="Both Ways",
        password_hash=auth_service.hash_password(GOOD_PASSWORD),
        is_approved=True,
    )
    db.add(with_password)
    db.commit()

    build, _ = google_client(token=google_token(email="both@example.com", sub="sub-link"))
    with build as test_client:
        test_client.get("/auth/google/callback?code=x", follow_redirects=False)

        assert test_client.get("/api/history").status_code == 200

    db.expire_all()
    users = db.execute(select(User)).scalars().all()
    assert len(users) == 1, "linking must not create a second account"
    assert users[0].google_sub == "sub-link"
    # The password still works: linking adds a method, it does not replace one.
    assert auth_service.verify_password(GOOD_PASSWORD, users[0].password_hash)


def test_google_callback_applies_admin_auto_approval(google_client, db):
    settings = Settings(
        _env_file=None,
        google_client_id="id",
        google_client_secret="secret",
        oauth_redirect_url="http://testserver/auth/google/callback",
        admin_emails="g@example.com",
    )
    build, _ = google_client(token=google_token(), settings=settings)
    with build as test_client:
        test_client.get("/auth/google/callback?code=x", follow_redirects=False)

        me = test_client.get("/auth/me").json()
        assert me["is_approved"] is True
        assert me["is_admin"] is True
        assert test_client.get("/api/history").status_code == 200


def test_google_callback_redirects_to_login_when_the_exchange_fails(google_client, db):
    build, _ = google_client(raises=RuntimeError("bad state"))
    with build as test_client:
        response = test_client.get("/auth/google/callback?code=x", follow_redirects=False)

        assert response.status_code == 303
        assert response.headers["location"] == "/login.html?error=google_failed"
        assert test_client.get("/auth/me").status_code == 401


def test_google_callback_signs_in_despite_a_stale_session_cookie(google_client, db):
    """The first Google sign-in after a server restart.

    The browser still holds the cookie it had before the restart, which may be
    unreadable (a different signing key) or hold a session from the previous
    process. Either way the callback must issue a fresh signed-in session, not
    hand the browser back to the login page.
    """
    build, _ = google_client(token=google_token())
    with build as test_client:
        test_client.cookies.set("podlens_session", "not-a-valid-signed-cookie")
        response = test_client.get(
            "/auth/google/callback?code=x&state=y", follow_redirects=False
        )

        assert response.status_code == 303
        assert response.headers["location"] == "/?signin=google"
        assert test_client.get("/auth/me").status_code == 200


def test_google_callback_rejects_a_state_that_does_not_match(google_client):
    """The state check stays: a mismatch ends at the login page, never signed in."""
    from authlib.integrations.base_client.errors import MismatchingStateError

    build, _ = google_client(raises=MismatchingStateError())
    with build as test_client:
        response = test_client.get(
            "/auth/google/callback?code=x&state=forged", follow_redirects=False
        )

        assert response.status_code == 303
        assert response.headers["location"] == "/login.html?error=google_failed"
        assert test_client.get("/auth/me").status_code == 401


def test_google_callback_redirects_to_login_when_claims_are_missing(google_client):
    build, _ = google_client(token={"userinfo": {}})
    with build as test_client:
        response = test_client.get("/auth/google/callback?code=x", follow_redirects=False)

        assert response.status_code == 303
        assert response.headers["location"] == "/login.html?error=google_failed"


def test_google_routes_report_503_when_not_configured(client):
    """No GOOGLE_CLIENT_ID: the buttons must fail honestly, not 500."""
    for path in ("/auth/google/login", "/auth/google/callback"):
        response = client.get(path, follow_redirects=False)

        assert response.status_code == 503
        assert code_of(response) == "google_not_configured"


def test_google_oauth_configured_needs_both_halves():
    assert Settings(_env_file=None).google_oauth_configured is False
    assert Settings(_env_file=None, google_client_id="id").google_oauth_configured is False
    assert Settings(_env_file=None, google_client_secret="s").google_oauth_configured is False
    assert (
        Settings(_env_file=None, google_client_id="id", google_client_secret="s")
        .google_oauth_configured
        is True
    )


# ---------------------------------------------------------------------------
# Schema shape
# ---------------------------------------------------------------------------


def test_users_is_standalone_and_changes_no_existing_table():
    """The approved scope was one new table and no change to any existing one.

    Checked against the metadata rather than a migration: if a later change hangs a
    foreign key off users -- making analyses user-owned -- that is a schema change
    worth a deliberate decision, and this test is where it surfaces.
    """
    users = Base.metadata.tables["users"]

    assert users.foreign_keys == set(), "users must not reference any existing table"

    # Discovery preferences/bookmarks and per-user video/analysis ownership are linked to users;
    # shared transcript/comment/alignment tables remain un-owned.
    allowed_user_linked = {"user_interests", "user_bookmarks", "user_videos", "analysis_results"}
    for name, table in Base.metadata.tables.items():
        if name == "users" or name in allowed_user_linked:
            continue
        referenced = {fk.column.table.name for fk in table.foreign_keys}
        assert "users" not in referenced, f"{name} gained a foreign key to users"


def test_users_columns_match_the_specified_shape():
    users = Base.metadata.tables["users"]

    assert set(users.columns.keys()) == {
        "id",
        "email",
        "name",
        "password_hash",
        "google_sub",
        "is_approved",
        "is_admin",
        "failed_attempts",
        "locked_until",
        "created_at",
        "last_login_at",
    }
    # Nullable exactly where a Google-only or password-only account needs it.
    assert users.columns["password_hash"].nullable is True
    assert users.columns["google_sub"].nullable is True
    assert users.columns["email"].nullable is False
    assert users.columns["is_approved"].nullable is False


def test_duplicate_emails_are_refused_by_the_database(db):
    """The application lowercases; the constraint is what actually enforces it."""
    from sqlalchemy.exc import IntegrityError

    db.add(User(email="dup@example.com"))
    db.commit()
    db.add(User(email="dup@example.com"))

    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()


def test_duplicate_google_subs_are_refused_by_the_database(db):
    from sqlalchemy.exc import IntegrityError

    db.add(User(email="a@example.com", google_sub="same-sub"))
    db.commit()
    db.add(User(email="b@example.com", google_sub="same-sub"))

    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()


# ---------------------------------------------------------------------------
# auth_service units that the HTTP tests above cannot reach cleanly
# ---------------------------------------------------------------------------


def test_normalize_email_strips_and_lowercases():
    assert auth_service.normalize_email("  Foo.Bar@Example.COM ") == "foo.bar@example.com"
    assert auth_service.normalize_email("") == ""
    assert auth_service.normalize_email(None) == ""


def test_verify_password_is_false_for_missing_or_broken_hashes():
    assert auth_service.verify_password("anything", None) is False
    assert auth_service.verify_password("anything", "") is False
    assert auth_service.verify_password("anything", "not-a-bcrypt-hash") is False


def test_validate_password_rejects_input_bcrypt_cannot_hash():
    settings = Settings(_env_file=None)

    with pytest.raises(auth_service.PasswordTooShortError):
        auth_service.validate_password("short", settings)
    with pytest.raises(auth_service.PasswordTooLongError):
        auth_service.validate_password("a" * 73, settings)


def test_a_long_password_is_rejected_rather_than_truncated(client):
    response = signup(client, password="a" * 100)

    assert response.status_code == 400
    assert code_of(response) == "password_too_long"


def test_admin_rule_never_revokes_an_existing_approval():
    user = User(email="old-admin@example.com", is_admin=True, is_approved=True)
    settings = Settings(_env_file=None, admin_emails="somebody-else@example.com")

    changed = auth_service.apply_admin_rule(user, settings)

    assert changed is False
    assert user.is_admin is True
    assert user.is_approved is True


def test_auth_min_password_length_cannot_be_weakened_below_eight():
    with pytest.raises(ValueError, match="at least 8"):
        Settings(_env_file=None, auth_min_password_length=4)


def test_resolved_secret_key_is_stable_within_a_process():
    settings = Settings(_env_file=None)

    first = settings.resolved_secret_key()

    assert first and first == Settings(_env_file=None).resolved_secret_key()
    assert settings.secret_key_configured is False
    assert Settings(_env_file=None, secret_key="xyz").resolved_secret_key() == "xyz"
    assert Settings(_env_file=None, secret_key="xyz").secret_key_configured is True


# ---------------------------------------------------------------------------
# Role-Based Access Control & Per-User Video Isolation
# ---------------------------------------------------------------------------


def test_guest_can_access_discovery_but_blocked_from_all_core_api_endpoints(make_client):
    with make_client() as anon:
        # Discovery public endpoints work without sign-in
        assert anon.get("/discovery/topics").status_code == 200
        # Personal Discovery endpoints require sign-in
        assert anon.get("/discovery/interests").status_code == 401
        assert anon.get("/discovery/bookmarks").status_code == 401
        # All core analysis, history, transcript, alignment, and admin endpoints require sign-in
        assert anon.get("/api/history").status_code == 401
        assert anon.post("/api/analyze", json={"url": "https://youtu.be/dQw4w9WgXcQ"}).status_code == 401
        assert anon.get("/api/analysis/1/dashboard").status_code == 401
        assert anon.get("/api/videos/dQw4w9WgXcQ/transcript/status").status_code == 401
        assert anon.get("/api/videos/dQw4w9WgXcQ/comment-alignment").status_code == 401
        assert anon.get("/api/videos/dQw4w9WgXcQ/sentiment-timeline").status_code == 401
        assert anon.get("/api/admin/users").status_code == 401


def test_role_based_access_admin_vs_regular_user(make_client, db):
    settings = Settings(_env_file=None, admin_emails="admin@example.com")
    with make_client(settings) as admin_client:
        r_admin = admin_client.post(
            "/auth/signup",
            json={"name": "Admin", "email": "admin@example.com", "password": GOOD_PASSWORD},
        )
        assert r_admin.status_code == 201
        assert r_admin.json()["role"] == "admin"

        with make_client(settings) as user_client:
            r_user = user_client.post(
                "/auth/signup",
                json={"name": "Member", "email": "member@example.com", "password": GOOD_PASSWORD},
            )
            assert r_user.status_code == 201
            assert r_user.json()["role"] == "user"

            # Regular member is blocked from admin endpoints (403)
            r_forbidden = user_client.get("/api/admin/users")
            assert r_forbidden.status_code == 403
            assert code_of(r_forbidden) == "admin_required"
            assert user_client.get("/api/admin/overview").status_code == 403

        # Admin can list users, inspect overview, and update another user's role
        overview = admin_client.get("/api/admin/overview")
        assert overview.status_code == 200
        assert overview.json()["total_users"] == 2
        assert overview.json()["admin_count"] == 1

        users = admin_client.get("/api/admin/users").json()
        member_row = next(u for u in users if u["email"] == "member@example.com")
        admin_row = next(u for u in users if u["email"] == "admin@example.com")

        promoted = admin_client.patch(
            f"/api/admin/users/{member_row['id']}/role",
            json={"role": "admin"},
        )
        assert promoted.status_code == 200
        assert promoted.json()["is_admin"] is True
        assert promoted.json()["role"] == "admin"

        # Admin cannot revoke their own admin role
        self_demote = admin_client.patch(
            f"/api/admin/users/{admin_row['id']}/role",
            json={"role": "user"},
        )
        assert self_demote.status_code == 400


def test_analyzed_videos_are_isolated_per_user_and_shared_delete_preserves_other_owner(
    make_client, db
):
    from app.database import repository
    from app.models.database_models import AnalysisStatus, Video

    with make_client() as client_a:
        assert (
            client_a.post(
                "/auth/signup",
                json={"name": "Alice", "email": "alice@example.com", "password": GOOD_PASSWORD},
            ).status_code
            == 201
        )
        alice = auth_service.get_user_by_email(db, "alice@example.com")

        with make_client() as client_b:
            assert (
                client_b.post(
                    "/auth/signup",
                    json={"name": "Bob", "email": "bob@example.com", "password": GOOD_PASSWORD},
                ).status_code
                == 201
            )
            bob = auth_service.get_user_by_email(db, "bob@example.com")

            # Seed a video analyzed by Alice ONLY
            vid = Video(
                video_id="isoVid00001",
                url="https://www.youtube.com/watch?v=isoVid00001",
                title="Alice Private Podcast",
            )
            db.add(vid)
            db.flush()
            ar_alice = repository.create_analysis_result(db, vid, user_id=alice.id)
            ar_alice.status = AnalysisStatus.COMPLETED
            db.commit()

            # Alice sees it; Bob does NOT see it anywhere
            assert [h["video_id"] for h in client_a.get("/api/history").json()] == ["isoVid00001"]
            assert client_b.get("/api/history").json() == []
            assert client_a.get(f"/api/analysis/{ar_alice.id}/dashboard").status_code == 200
            assert client_b.get(f"/api/analysis/{ar_alice.id}/dashboard").status_code == 404
            assert client_b.get(f"/api/analysis/{ar_alice.id}/comments").status_code == 404
            assert client_b.get(f"/api/analysis/{ar_alice.id}/report").status_code == 404
            assert client_b.get("/api/videos/isoVid00001/transcript/status").status_code == 404
            assert client_b.get("/api/videos/isoVid00001/comment-alignment").status_code == 404
            assert client_b.get("/api/videos/isoVid00001/sentiment-timeline").status_code == 404
            assert client_b.delete("/api/history/isoVid00001").status_code == 404

            # Now Bob also analyzes the same YouTube video
            ar_bob = repository.create_analysis_result(db, vid, user_id=bob.id)
            ar_bob.status = AnalysisStatus.COMPLETED
            db.commit()

            assert [h["video_id"] for h in client_b.get("/api/history").json()] == ["isoVid00001"]

            # Alice deletes it from her history -> Alice's copy is gone, Bob's remains intact!
            assert client_a.delete("/api/history/isoVid00001").status_code == 200
            assert client_a.get("/api/history").json() == []
            assert [h["video_id"] for h in client_b.get("/api/history").json()] == ["isoVid00001"]
            assert client_b.get(f"/api/analysis/{ar_bob.id}/dashboard").status_code == 200


def test_session_defaults_to_15_days_and_validates_cross_domain_cookie_and_cors():
    default_settings = Settings(_env_file=None)
    assert default_settings.session_max_age_seconds == 15 * 24 * 60 * 60
    assert default_settings.session_sliding_renewal_interval_seconds == 24 * 60 * 60
    assert default_settings.cookie_same_site == "lax"

    with pytest.raises(ValueError, match="cookie_secure=True"):
        Settings(_env_file=None, cookie_same_site="none", cookie_secure=False)

    prod_settings = Settings(
        _env_file=None,
        cookie_same_site="None",
        cookie_secure=True,
        cors_origins=" https://podlens.vercel.app/ , https://app.podlens.io ",
    )
    assert prod_settings.cookie_same_site == "none"
    assert prod_settings.cors_origin_list() == [
        "https://podlens.vercel.app",
        "https://app.podlens.io",
    ]


def test_sliding_session_renewal_reissues_cookie_after_interval(make_client, monkeypatch):
    import app.api.auth as auth_mod

    now = {"t": 1_700_000_000}
    monkeypatch.setattr(auth_mod.time, "time", lambda: now["t"])

    settings = Settings(
        _env_file=None,
        session_max_age_seconds=15 * 24 * 60 * 60,
        session_sliding_renewal_interval_seconds=3600,
    )
    with make_client(settings) as client:
        r_signup = signup(client)
        assert r_signup.status_code == 201
        set_cookie_initial = r_signup.headers.get("set-cookie", "")
        assert "podlens_session=" in set_cookie_initial
        assert f"Max-Age={15 * 24 * 60 * 60}" in set_cookie_initial

        # Within renewal interval: no redundant Set-Cookie
        now["t"] += 600
        r_soon = client.get("/auth/me")
        assert r_soon.status_code == 200
        assert "podlens_session=" not in r_soon.headers.get("set-cookie", "")

        # Past renewal interval: cookie is re-issued with fresh 15-day Max-Age
        now["t"] += 3600
        r_renewed = client.get("/auth/me")
        assert r_renewed.status_code == 200
        set_cookie_renewed = r_renewed.headers.get("set-cookie", "")
        assert "podlens_session=" in set_cookie_renewed
        assert f"Max-Age={15 * 24 * 60 * 60}" in set_cookie_renewed


def test_signup_enforces_uppercase_special_char_and_duplicate_email_message(client):
    # Missing uppercase
    r1 = signup(client, email="pw1@example.com", password="lowercase123!")
    assert r1.status_code == 400
    assert code_of(r1) == "weak_password"

    # Missing special character
    r2 = signup(client, email="pw2@example.com", password="Uppercase123")
    assert r2.status_code == 400
    assert code_of(r2) == "weak_password"

    # Too short
    r3 = signup(client, email="pw3@example.com", password="Ab1!")
    assert r3.status_code == 400
    assert code_of(r3) == "weak_password"

    # Valid signup succeeds
    r_ok = signup(client, email="dup@example.com", password=GOOD_PASSWORD)
    assert r_ok.status_code == 201

    # Duplicate email (even with whitespace/uppercase) returns 409 with clear message
    r_dup = signup(client, email="  DUP@Example.COM ", password=GOOD_PASSWORD)
    assert r_dup.status_code == 409
    assert code_of(r_dup) == "email_taken"
    assert (
        r_dup.json()["detail"]["message"]
        == "An account with this email already exists. Please sign in instead."
    )
