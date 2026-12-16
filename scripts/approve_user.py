"""Approve a PodLens account so it can reach /api/*.

A new account can sign in and see its own status, but every analysis endpoint
stays closed until someone on the project team runs this.

USAGE
-----
    .\\.venv\\Scripts\\python.exe -m scripts.approve_user <email>

Options:
    --admin      Also mark the account as an admin.
    --revoke     Remove approval instead of granting it.
    --database-url URL
                 Operate on a different database than DATABASE_URL / the .env
                 default (e.g. the manual-testing fixture). Handy for trying this
                 out without touching podlens.db.

Exit status is 0 on success, 1 when the account does not exist, so the command
can be used in a script.
"""
from __future__ import annotations

import argparse
import sys
from typing import Optional

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import get_settings
from app.services.auth_service import normalize_email


def build_session(database_url: Optional[str]):
    """Open a session against `database_url`, or the configured default."""
    url = database_url or get_settings().database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=connect_args, future=True)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)(), url


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Approve a PodLens account.")
    parser.add_argument("email", help="Email address of the account to approve.")
    parser.add_argument("--admin", action="store_true", help="Also grant admin.")
    parser.add_argument(
        "--revoke",
        action="store_true",
        help="Remove approval (and admin) instead of granting it.",
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="Override DATABASE_URL for this invocation.",
    )
    args = parser.parse_args(argv)

    email = normalize_email(args.email)
    if not email:
        print("REFUSED: no email address given.", file=sys.stderr)
        return 2

    # Imported here so that --help works even before the schema exists.
    from app.services.auth_service import get_user_by_email

    session, url = build_session(args.database_url)
    try:
        user = get_user_by_email(session, email)
        if user is None:
            print(f"No account found for {email} in {url}.", file=sys.stderr)
            print("The person must sign up first, then run this again.", file=sys.stderr)
            return 1

        if args.revoke:
            user.is_approved = False
            user.is_admin = False
            action = "revoked"
        else:
            user.is_approved = True
            if args.admin:
                user.is_admin = True
            action = "approved"

        # Approving an account that locked itself out is almost always meant to let
        # the person back in, so clear the lockout at the same time.
        if not args.revoke:
            user.failed_attempts = 0
            user.locked_until = None

        session.commit()
        print(
            f"{email}: {action} "
            f"(is_approved={user.is_approved}, is_admin={user.is_admin})"
        )
        return 0
    finally:
        session.close()


if __name__ == "__main__":  # pragma: no cover - thin CLI wrapper
    raise SystemExit(main())
