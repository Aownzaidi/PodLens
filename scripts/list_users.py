"""List PodLens accounts and their approval status.

USAGE
-----
    .\\.venv\\Scripts\\python.exe -m scripts.list_users

Options:
    --pending-only       Only accounts waiting for approval.
    --database-url URL   Operate on a different database than DATABASE_URL.

Password hashes are never printed; the SIGN-IN column shows which methods an
account can use, not any credential.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from typing import Optional

from sqlalchemy import select

from app.models.database_models import User
from scripts.approve_user import build_session


def _format_time(value: Optional[datetime]) -> str:
    return value.strftime("%Y-%m-%d %H:%M") if value else "-"


def _methods(user: User) -> str:
    parts = []
    if user.password_hash:
        parts.append("password")
    if user.google_sub:
        parts.append("google")
    return "+".join(parts) or "none"


def _status(user: User) -> str:
    if user.is_admin:
        return "admin"
    return "approved" if user.is_approved else "PENDING"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="List PodLens accounts.")
    parser.add_argument(
        "--pending-only", action="store_true", help="Only unapproved accounts."
    )
    parser.add_argument("--database-url", default=None, help="Override DATABASE_URL.")
    args = parser.parse_args(argv)

    session, url = build_session(args.database_url)
    try:
        statement = select(User).order_by(User.created_at.asc(), User.id.asc())
        if args.pending_only:
            statement = statement.where(User.is_approved.is_(False))
        users = list(session.execute(statement).scalars().all())

        print(f"Database: {url}")
        if not users:
            print("No accounts." if not args.pending_only else "No accounts are pending.")
            return 0

        header = f"{'EMAIL':<36} {'NAME':<20} {'STATUS':<9} {'SIGN-IN':<16} {'CREATED':<17} LAST LOGIN"
        print(header)
        print("-" * len(header))
        for user in users:
            locked = " (locked)" if user.locked_until else ""
            print(
                f"{user.email:<36.36} "
                f"{(user.name or '-'):<20.20} "
                f"{_status(user):<9} "
                f"{_methods(user):<16} "
                f"{_format_time(user.created_at):<17} "
                f"{_format_time(user.last_login_at)}{locked}"
            )

        pending = sum(1 for u in users if not u.is_approved)
        print()
        print(f"{len(users)} account(s), {pending} pending approval.")
        if pending:
            print("Approve one with: python -m scripts.approve_user <email>")
        return 0
    finally:
        session.close()


if __name__ == "__main__":  # pragma: no cover - thin CLI wrapper
    raise SystemExit(main())
