"""Authentication routes and the dependency that gates /api/*.

Shape of every error here::

    {"detail": {"code": "<machine code>", "message": "<human sentence>"}}

The frontend switches on ``detail.code`` (frontend/js/login.js) and shows
``detail.message``; a code is never derived from the wording of the message.

Session handling is Starlette's SessionMiddleware: a signed -- not encrypted --
cookie holding only ``{"user_id": <int>}``. Nothing secret goes in it, and
approval/admin state is re-read from the database on every request, so revoking
an account takes effect immediately rather than when its cookie expires.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any, Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.schemas import AuthUserOut, LoginRequest, LogoutResponse, SignupRequest
from app.config import Settings, get_settings
from app.database.connection import get_db
from app.models.database_models import User
from app.services import auth_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["Authentication"])

SESSION_USER_ID_KEY = "user_id"
SESSION_REFRESHED_AT_KEY = "refreshed_at"

# Where the Google callback sends the browser. The callback is the one route here
# that a *browser* lands on directly, so it redirects instead of returning JSON;
# an error arrives at the login page as ?error=<code> and login.js renders it.
# The ?signin=google marker is read by js/auth.js: if /auth/me still answers 401
# on the page the callback just sent the browser to, the sign-in silently failed
# to stick, and the login page has to say so instead of looking like a plain
# signed-out visit. Nothing else keys off it, and it is stripped from the URL as
# soon as the workspace loads.
APP_HOME_PATH = "/?signin=google"
LOGIN_PAGE_PATH = "/login.html"

# Where a Google sign-in started from, when it started on a Discover episode.
#
# Only an 11-character YouTube video id is ever accepted, and it is carried in
# the server-side session -- not appended to the redirect URL -- so the return
# address can never be steered to another host or path by whoever crafted the
# link. The OAuth `state` check is untouched by this: authlib keeps its own
# `_state_google_*` key in the same session and still validates it.
SESSION_POST_LOGIN_VIDEO_KEY = "post_login_video_id"
_VIDEO_ID_RE = re.compile(r"[A-Za-z0-9_-]{11}")
DISCOVERY_PAGE_PATH = "/discovery.html"


def safe_discovery_video_id(raw: str | None) -> str | None:
    """Return `raw` when it is a bare YouTube video id, else None.

    A full URL, a path, a protocol-relative host or anything else that could act
    as an open redirect fails this and is dropped rather than sanitized.
    """
    if not raw:
        return None
    candidate = str(raw).strip()
    return candidate if _VIDEO_ID_RE.fullmatch(candidate) else None


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"code": code, "message": message})


def _login_redirect(code: str) -> RedirectResponse:
    """Send the browser back to the sign-in page with a machine-readable reason."""
    return RedirectResponse(
        url=f"{LOGIN_PAGE_PATH}?{urlencode({'error': code})}", status_code=303
    )


def _user_out(user: User) -> AuthUserOut:
    return AuthUserOut(
        email=user.email,
        name=user.name,
        is_approved=bool(user.is_approved),
        is_admin=bool(user.is_admin),
        role="admin" if user.is_admin else "user",
    )


def _sign_in(request: Request, user: User) -> None:
    """Replace any existing session with one for `user`.

    `clear()` first: reusing the dict would keep a previous account's keys, and
    rotating the contents on every sign-in is what stops a fixated pre-login
    session from carrying over.
    """
    request.session.clear()
    request.session[SESSION_USER_ID_KEY] = user.id
    request.session[SESSION_REFRESHED_AT_KEY] = int(time.time())


def maybe_refresh_session(request: Request, settings: Settings) -> None:
    """Extend the 15-day cookie lifetime on activity once per renewal interval."""
    if SESSION_USER_ID_KEY not in request.session:
        return
    now_ts = int(time.time())
    last_raw = request.session.get(SESSION_REFRESHED_AT_KEY)
    try:
        last_ts = int(last_raw) if last_raw is not None else 0
    except (TypeError, ValueError):
        last_ts = 0
    if (now_ts - last_ts) >= int(settings.session_sliding_renewal_interval_seconds):
        request.session[SESSION_REFRESHED_AT_KEY] = now_ts


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------


def get_current_user(
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> User:
    """The signed-in account, or 401.

    Signed in but deleted since -- an id in the cookie with no row -- is treated
    as signed out, and the stale cookie is dropped.
    """
    user_id = request.session.get(SESSION_USER_ID_KEY)
    if not user_id:
        # Diagnostic, no values: tells apart "the browser sent no usable session
        # cookie at all" from "it sent one we cannot resolve to an account".
        logger.info(
            "401 on %s: no user id in session (session cookie present: %s).",
            request.url.path,
            "podlens_session" in request.cookies,
        )
        raise _error(401, "not_signed_in", "Sign in to continue.")

    user = auth_service.get_user_by_id(db, int(user_id))
    if user is None:
        logger.info(
            "401 on %s: session carried a user id with no matching row; clearing it.",
            request.url.path,
        )
        request.session.clear()
        raise _error(401, "not_signed_in", "Sign in to continue.")
    maybe_refresh_session(request, settings)
    return user


def get_optional_user(
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> User | None:
    """Return the signed-in account if a valid session cookie is present, else None.

    Used by public/hybrid Discovery routes where guests browse with browser
    session preferences while signed-in users persist interests and bookmarks.
    """
    user_id = request.session.get(SESSION_USER_ID_KEY)
    if not user_id:
        return None
    try:
        uid = int(user_id)
    except (TypeError, ValueError):
        request.session.clear()
        return None

    user = auth_service.get_user_by_id(db, uid)
    if user is None:
        request.session.clear()
        return None
    maybe_refresh_session(request, settings)
    return user


def require_approved_user(user: User = Depends(get_current_user)) -> User:
    """The gate applied to every /api/* route (see app/main.py).

    Declared once and attached to the router rather than to each endpoint, so a
    new endpoint is covered by default instead of by remembering to decorate it.
    """
    if not user.is_approved:
        raise _error(
            403,
            "pending_approval",
            "Your account is waiting for approval by the project team.",
        )
    return user


def require_admin_user(user: User = Depends(require_approved_user)) -> User:
    """Role-based access guard for administrator-only endpoints."""
    if not user.is_admin:
        raise _error(
            403,
            "admin_required",
            "Administrator privileges are required.",
        )
    return user


# ---------------------------------------------------------------------------
# Email + password
# ---------------------------------------------------------------------------


@router.post("/signup", response_model=AuthUserOut, status_code=201)
def signup(
    payload: SignupRequest,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AuthUserOut:
    email = auth_service.normalize_email(payload.email)

    try:
        auth_service.validate_password(payload.password, settings)
    except (auth_service.PasswordTooShortError, auth_service.PasswordWeakError) as exc:
        raise _error(400, "weak_password", str(exc)) from exc
    except auth_service.PasswordTooLongError as exc:
        raise _error(400, "password_too_long", str(exc)) from exc

    if auth_service.get_user_by_email(db, email) is not None:
        raise _error(
            409,
            "email_taken",
            "An account with this email already exists. Please sign in instead.",
        )

    try:
        user = auth_service.create_user(
            db,
            email=email,
            name=payload.name,
            settings=settings,
            password=payload.password,
        )
        auth_service.register_successful_login(user, settings)
        db.commit()
    except IntegrityError as exc:
        # Lost the race against a concurrent sign-up with the same address. The
        # UNIQUE constraint, not the SELECT above, is what actually guarantees it.
        db.rollback()
        raise _error(
            409,
            "email_taken",
            "An account with this email already exists. Please sign in instead.",
        ) from exc

    db.refresh(user)
    _sign_in(request, user)
    logger.info("New account created: %s (approved=%s).", user.email, user.is_approved)
    return _user_out(user)


@router.post("/login", response_model=AuthUserOut)
def login(
    payload: LoginRequest,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AuthUserOut:
    email = auth_service.normalize_email(payload.email)
    user = auth_service.get_user_by_email(db, email)

    if user is None:
        # Deliberately distinguishable from a wrong password: the product
        # requirement is an explicit "no account found -- create one first" path,
        # which is worth more here than hiding whether an address is registered.
        raise _error(404, "no_account", "No account found for this email. Create one first.")

    if auth_service.is_locked(user):
        raise _error(
            429,
            "locked",
            "Too many failed attempts. This account is locked for "
            f"{settings.auth_lockout_minutes} minutes.",
        )

    if not auth_service.verify_password(payload.password, user.password_hash):
        now_locked = auth_service.register_failed_attempt(user, settings)
        db.commit()
        if now_locked:
            raise _error(
                429,
                "locked",
                "Too many failed attempts. This account is locked for "
                f"{settings.auth_lockout_minutes} minutes.",
            )
        raise _error(401, "bad_credentials", "Incorrect email or password.")

    auth_service.register_successful_login(user, settings)
    db.commit()
    db.refresh(user)
    _sign_in(request, user)
    return _user_out(user)


@router.post("/logout", response_model=LogoutResponse)
def logout(request: Request) -> LogoutResponse:
    """Always succeeds, signed in or not, so the UI needs no special case."""
    request.session.clear()
    return LogoutResponse(signed_out=True)


@router.get("/me", response_model=AuthUserOut)
def me(user: User = Depends(get_current_user)) -> AuthUserOut:
    """The current account. 401 when signed out; 200 even when unapproved.

    Intentionally *not* behind require_approved_user: the waiting-for-approval
    screen needs to read is_approved=false to know to show itself.
    """
    return _user_out(user)


# ---------------------------------------------------------------------------
# Google OpenID Connect
# ---------------------------------------------------------------------------

_GOOGLE_METADATA_URL = "https://accounts.google.com/.well-known/openid-configuration"
_oauth_registry: Any = None


def get_google_client(settings: Settings):
    """Lazily build (and cache) the authlib client for Google.

    Built on first use, not at import: the app must start, and the test suite must
    import app.main, with no Google credentials configured at all.
    """
    global _oauth_registry
    if not settings.google_oauth_configured:
        return None
    if _oauth_registry is None:
        from authlib.integrations.starlette_client import OAuth

        oauth = OAuth()
        oauth.register(
            name="google",
            client_id=settings.google_client_id,
            client_secret=settings.google_client_secret,
            server_metadata_url=_GOOGLE_METADATA_URL,
            client_kwargs={"scope": "openid email profile"},
        )
        _oauth_registry = oauth
    return _oauth_registry.google


def _google_unconfigured() -> HTTPException:
    return _error(
        503,
        "google_not_configured",
        "Google sign-in is not configured on this server. Use email and password.",
    )


@router.get("/google/login")
async def google_login(
    request: Request,
    video: Optional[str] = None,
    settings: Settings = Depends(get_settings),
):
    """Start the OpenID flow: 302 to Google's consent screen.

    `video` is the Discover episode the visitor was on. It is validated to a
    bare video id and remembered in the session, never echoed into the redirect.
    """
    client = get_google_client(settings)
    if client is None:
        raise _google_unconfigured()

    safe_video = safe_discovery_video_id(video)
    if safe_video:
        request.session[SESSION_POST_LOGIN_VIDEO_KEY] = safe_video
    else:
        request.session.pop(SESSION_POST_LOGIN_VIDEO_KEY, None)

    started = time.monotonic()
    response = await client.authorize_redirect(request, settings.oauth_redirect_url)
    # Diagnostic, no values: the first call in a fresh process also downloads
    # Google's OpenID metadata, so a slow or failing first sign-in shows up here
    # as a long elapsed time rather than as an unexplained return to /login.html.
    logger.info(
        "Google authorize redirect issued in %.2fs (state stored in session: %s).",
        time.monotonic() - started,
        any(key.startswith("_state_google_") for key in request.session),
    )
    return response


@router.get("/google/callback")
async def google_callback(
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    """Finish the OpenID flow and redirect into the app.

    Returns a redirect rather than JSON because a browser lands here directly:
    showing a JSON body to the user at the end of a sign-in flow would be a dead
    end. Failures go to /login.html?error=<code>.
    """
    client = get_google_client(settings)
    if client is None:
        raise _google_unconfigured()

    try:
        token = await client.authorize_access_token(request)
    except Exception as exc:  # authlib raises a family of OAuth/JWT errors
        # Diagnostic, no values: the exception class separates a missing/stale
        # state cookie (MismatchingStateError) from a failed call out to Google
        # (metadata, token endpoint or JWKS), which is what differs between the
        # first sign-in after a restart and the ones after it.
        logger.warning(
            "Google OAuth callback failed: %s: %s "
            "(session cookie present: %s, state in session: %s, state in query: %s).",
            type(exc).__name__,
            exc,
            "podlens_session" in request.cookies,
            any(key.startswith("_state_google_") for key in request.session),
            "state" in request.query_params,
        )
        return _login_redirect("google_failed")

    claims = _extract_google_claims(token)
    if claims is None:
        logger.warning("Google OAuth callback returned no usable identity claims.")
        return _login_redirect("google_failed")

    google_sub, email, name, email_verified = claims

    if not google_sub or not email:
        return _login_redirect("google_failed")
    if not email_verified:
        # Without this check, an unverified address would let step 2 of
        # link_or_create_google_user attach to somebody else's account.
        logger.warning("Refused Google sign-in for unverified address %s.", email)
        return _login_redirect("email_not_verified")

    # Read before _sign_in: it clears the session, which is what rotates a
    # fixated pre-login session, and would otherwise drop this with it.
    return_video = safe_discovery_video_id(
        request.session.get(SESSION_POST_LOGIN_VIDEO_KEY)
    )

    user = auth_service.link_or_create_google_user(
        db,
        google_sub=google_sub,
        email=email,
        name=name,
        settings=settings,
    )
    auth_service.register_successful_login(user, settings)
    db.commit()
    db.refresh(user)
    _sign_in(request, user)
    logger.info("Google sign-in for %s (approved=%s).", user.email, user.is_approved)
    if return_video:
        return RedirectResponse(
            url=f"{DISCOVERY_PAGE_PATH}?{urlencode({'video': return_video, 'signin': 'google'})}",
            status_code=303,
        )
    return RedirectResponse(url=APP_HOME_PATH, status_code=303)


def _extract_google_claims(
    token: Optional[dict],
) -> Optional[tuple[str, str, Optional[str], bool]]:
    """Pull (sub, email, name, email_verified) out of an authlib token.

    authlib puts parsed id_token claims under "userinfo"; older versions and some
    mocked clients only populate the raw claim dict, so both are accepted.
    """
    if not token:
        return None
    info = token.get("userinfo") or token.get("id_token_claims") or {}
    if not isinstance(info, dict) or not info:
        return None

    verified = info.get("email_verified")
    # Google has historically sent this as the string "true" rather than a bool.
    if isinstance(verified, str):
        verified = verified.strip().lower() == "true"

    return (
        str(info.get("sub") or "").strip(),
        auth_service.normalize_email(info.get("email") or ""),
        (info.get("name") or None),
        bool(verified),
    )
