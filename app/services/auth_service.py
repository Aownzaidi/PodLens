"""Account logic for PodLens authentication.

This module owns everything that is a *decision* about an account -- hashing a
password, judging a login attempt, applying the ADMIN_EMAILS approval rule,
linking a Google identity -- so that app/api/auth.py stays a thin HTTP layer and
the rules can be tested without a TestClient.

Nothing here commits: callers (the route handlers) own the transaction, exactly
as the rest of app/services does.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.models.database_models import User

logger = logging.getLogger(__name__)

# bcrypt truncates at 72 *bytes* and, since bcrypt 4.1, raises instead of
# silently truncating. Rejecting longer input is friendlier than a 500.
BCRYPT_MAX_PASSWORD_BYTES = 72


def normalize_email(email: str) -> str:
    """Lowercase and strip an address for storage and lookup.

    NFKC first so that two visually identical addresses typed with different
    Unicode normalisations resolve to the same row, which is what the UNIQUE
    constraint on users.email assumes.
    """
    return unicodedata.normalize("NFKC", (email or "").strip()).lower()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_aware(value: Optional[datetime]) -> Optional[datetime]:
    """Treat a naive datetime read back from SQLite as UTC.

    The column is DateTime (not DateTime(timezone=True)), matching every other
    timestamp in this schema, so values come back naive and comparing them to an
    aware now() would raise.
    """
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


# ---------------------------------------------------------------------------
# Passwords
# ---------------------------------------------------------------------------


class PasswordTooShortError(ValueError):
    """Raised when a chosen password is below the configured minimum length."""


class PasswordTooLongError(ValueError):
    """Raised when a chosen password exceeds what bcrypt can hash."""


class PasswordWeakError(ValueError):
    """Raised when a chosen password lacks an uppercase letter or special character."""


_SPECIAL_CHAR_RE = re.compile(r"[!@#$%^&*(),.?\":{}|<>_\-+=\[\]\\/'`~;]")


def validate_password(password: str, settings: Settings) -> None:
    """Raise if `password` may not be used as a new password."""
    pw = password or ""
    if len(pw) < settings.auth_min_password_length:
        raise PasswordTooShortError(
            f"Password must be at least {settings.auth_min_password_length} characters "
            "with at least one uppercase letter and one special character."
        )
    if len(pw.encode("utf-8")) > BCRYPT_MAX_PASSWORD_BYTES:
        raise PasswordTooLongError(
            f"Password must be at most {BCRYPT_MAX_PASSWORD_BYTES} bytes."
        )
    if not any("A" <= ch <= "Z" for ch in pw) or not _SPECIAL_CHAR_RE.search(pw):
        raise PasswordWeakError(
            f"Password must be at least {settings.auth_min_password_length} characters "
            "with at least one uppercase letter and one special character."
        )


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("ascii")


def verify_password(password: str, password_hash: Optional[str]) -> bool:
    """Constant-time-ish password check that never raises on bad stored data.

    Returns False for an account with no password (Google-only) and for a hash
    this bcrypt build cannot parse, rather than letting either become a 500.
    """
    if not password_hash:
        return False
    try:
        return bcrypt.checkpw(
            (password or "").encode("utf-8"), password_hash.encode("ascii")
        )
    except (ValueError, TypeError):  # malformed stored hash
        logger.warning("Stored password hash could not be parsed; treating as a mismatch.")
        return False


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------


def get_user_by_email(db: Session, email: str) -> Optional[User]:
    return db.execute(
        select(User).where(User.email == normalize_email(email))
    ).scalar_one_or_none()


def get_user_by_google_sub(db: Session, google_sub: str) -> Optional[User]:
    if not google_sub:
        return None
    return db.execute(
        select(User).where(User.google_sub == google_sub)
    ).scalar_one_or_none()


def get_user_by_id(db: Session, user_id: int) -> Optional[User]:
    return db.get(User, user_id)


# ---------------------------------------------------------------------------
# Approval
# ---------------------------------------------------------------------------


def apply_admin_rule(user: User, settings: Settings) -> bool:
    """Grant admin+approval if this address is listed in ADMIN_EMAILS.

    Applied on creation *and* on every successful sign-in, so adding an address to
    ADMIN_EMAILS works for an account that already exists. Never revokes: an
    address removed from the list keeps the approval it was granted, which is the
    conservative direction (removal is done with the database, not the env file).

    Returns True when it changed something.
    """
    if not settings.is_admin_email(user.email):
        return False
    changed = False
    if not user.is_admin:
        user.is_admin = True
        changed = True
    if not user.is_approved:
        user.is_approved = True
        changed = True
    if changed:
        logger.info("Account %s auto-approved as admin via ADMIN_EMAILS.", user.email)
    return changed


# ---------------------------------------------------------------------------
# Account creation
# ---------------------------------------------------------------------------


def create_user(
    db: Session,
    *,
    email: str,
    name: Optional[str],
    settings: Settings,
    password: Optional[str] = None,
    google_sub: Optional[str] = None,
) -> User:
    """Add a new account. Caller must have checked the address is free.

    `password` is validated and hashed here; pass None for a Google-only account.
    """
    password_hash = None
    if password is not None:
        validate_password(password, settings)
        password_hash = hash_password(password)

    user = User(
        email=normalize_email(email),
        name=(name or "").strip() or None,
        password_hash=password_hash,
        google_sub=google_sub or None,
        is_approved=True,
        is_admin=False,
    )
    apply_admin_rule(user, settings)
    db.add(user)
    db.flush()  # assign user.id without ending the caller's transaction
    return user


# ---------------------------------------------------------------------------
# Login attempt bookkeeping
# ---------------------------------------------------------------------------


def is_locked(user: User, now: Optional[datetime] = None) -> bool:
    locked_until = _as_aware(user.locked_until)
    if locked_until is None:
        return False
    return locked_until > (now or _utcnow())


def lock_seconds_remaining(user: User, now: Optional[datetime] = None) -> int:
    locked_until = _as_aware(user.locked_until)
    if locked_until is None:
        return 0
    remaining = (locked_until - (now or _utcnow())).total_seconds()
    return max(0, int(remaining + 0.999))


def register_failed_attempt(user: User, settings: Settings) -> bool:
    """Count a wrong password. Returns True if the account is now locked.

    The attempt that reaches the threshold is itself reported as locked, so the
    fifth wrong password answers 429 rather than 401 and the caller does not have
    to re-check.
    """
    # A lock that has expired resets the counter, so an old lock plus one new
    # mistake cannot instantly re-lock the account.
    if user.locked_until is not None and not is_locked(user):
        user.failed_attempts = 0
        user.locked_until = None

    user.failed_attempts = (user.failed_attempts or 0) + 1
    if user.failed_attempts >= settings.auth_max_failed_attempts:
        user.locked_until = _utcnow() + timedelta(minutes=settings.auth_lockout_minutes)
        logger.warning(
            "Account %s locked for %s minutes after %s failed attempts.",
            user.email,
            settings.auth_lockout_minutes,
            user.failed_attempts,
        )
        return True
    return False


def register_successful_login(user: User, settings: Settings) -> None:
    """Clear the failure counter and stamp last_login_at."""
    user.failed_attempts = 0
    user.locked_until = None
    user.last_login_at = _utcnow()
    apply_admin_rule(user, settings)


# ---------------------------------------------------------------------------
# Google identity linking
# ---------------------------------------------------------------------------


def link_or_create_google_user(
    db: Session,
    *,
    google_sub: str,
    email: str,
    name: Optional[str],
    settings: Settings,
) -> User:
    """Resolve a verified Google identity to an account, creating one if needed.

    Match order:
      1. google_sub -- the stable identifier; survives an email change at Google.
      2. email      -- an account made with a password, now signing in with
                       Google: the two are linked by writing google_sub onto it.
      3. neither    -- a new account, subject to the same approval rule as sign-up.

    The caller must already have checked `email_verified`; an unverified address
    must never reach this function, or step 2 would let anyone who can create a
    Google account with someone else's unverified address take over their row.
    """
    user = get_user_by_google_sub(db, google_sub)
    if user is not None:
        # Keep the address in step with Google, but never onto an address another
        # row already holds (the UNIQUE constraint would abort the transaction).
        normalized = normalize_email(email)
        if normalized and normalized != user.email:
            clash = get_user_by_email(db, normalized)
            if clash is None:
                user.email = normalized
            else:
                logger.warning(
                    "Google account %s now reports an address already used by another "
                    "PodLens account; keeping the existing address.",
                    google_sub,
                )
        if name and not user.name:
            user.name = name.strip() or None
        return user

    user = get_user_by_email(db, email)
    if user is not None:
        user.google_sub = google_sub
        if name and not user.name:
            user.name = name.strip() or None
        logger.info("Linked Google identity to existing PodLens account %s.", user.email)
        return user

    return create_user(
        db,
        email=email,
        name=name,
        settings=settings,
        password=None,
        google_sub=google_sub,
    )
