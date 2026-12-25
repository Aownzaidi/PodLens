"""Alembic migration environment for PodLens (SQLite & PostgreSQL)."""
from __future__ import annotations

import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import create_engine, event, pool
from sqlalchemy.engine import make_url

# Ensure repository root is importable regardless of current working directory.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import app.models.database_models  # noqa: E402, F401 — register all 21 ORM models
from app.config import Settings, normalize_database_url  # noqa: E402
from app.models.database_models import Base  # noqa: E402

config = context.config


def _configure_postgres_timezone(dbapi_connection, _connection_record) -> None:
    """Ensure PostgreSQL migration sessions run in UTC."""
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("SET TIME ZONE 'UTC'")
    finally:
        cursor.close()

if config.config_file_name is not None:
    # disable_existing_loggers=False: the default (True) switches off every logger
    # that already exists when alembic.ini's logging config is applied. In the
    # application that is harmless (migrations run before the app logs anything),
    # but in-process callers -- the migration tests -- leave the app's own loggers
    # disabled for everything that runs afterwards, which silently swallowed the
    # alignment job manager's shutdown warning in a later test.
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def _resolve_database_url() -> str:
    """Resolve database URL from Alembic override/args or Settings (DATABASE_URL/.env)."""
    x_args = context.get_x_argument(as_dictionary=True)
    override = (x_args.get("url") or config.get_main_option("sqlalchemy.url") or "").strip()
    if override:
        return normalize_database_url(override)
    return Settings().database_url


def _render_item(type_, obj, autogen_context):
    """Render custom _LegacyCompatibleEnum as standard non-native sa.String(length=32)."""
    if type_ == "type" and type(obj).__name__ == "_LegacyCompatibleEnum":
        length = getattr(obj, "length", None) or 32
        return f"sa.String(length={int(length)})"
    return False


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode without opening a DBAPI connection."""
    url = _resolve_database_url()
    backend = make_url(url).get_backend_name()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=(backend == "sqlite"),
        compare_type=True,
        render_item=_render_item,
    )

    with context.begin_transaction():
        context.run_migrations()


def _run_with_connection(connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        render_as_batch=(connection.dialect.name == "sqlite"),
        compare_type=True,
        render_item=_render_item,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode using an existing or NullPool engine."""
    provided_connection = config.attributes.get("connection")
    if provided_connection is not None:
        _run_with_connection(provided_connection)
        return

    db_url = _resolve_database_url()
    backend = make_url(db_url).get_backend_name()
    connect_args = {"check_same_thread": False} if backend == "sqlite" else {}

    connectable = create_engine(
        db_url,
        connect_args=connect_args,
        poolclass=pool.NullPool,
        future=True,
    )
    if connectable.dialect.name == "postgresql":
        event.listen(connectable, "connect", _configure_postgres_timezone)

    try:
        with connectable.connect() as connection:
            _run_with_connection(connection)
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
