"""SQLAlchemy engine/session setup and schema initialization."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Generator

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.models.database_models import Base

settings = get_settings()


def build_engine_kwargs(app_settings: Settings) -> dict[str, Any]:
    """Build dialect-appropriate SQLAlchemy ``create_engine`` keyword arguments.

    - SQLite keeps ``check_same_thread=False`` and omits QueuePool sizing arguments.
    - PostgreSQL configures ``pool_pre_ping``, ``pool_size``, and ``max_overflow``
      without assuming a specific Supabase pooling mode until selected in deployment.
    """
    backend = make_url(app_settings.database_url).get_backend_name()
    if backend == "sqlite":
        return {
            "connect_args": {"check_same_thread": False},
            "future": True,
        }

    kwargs: dict[str, Any] = {
        "pool_pre_ping": bool(app_settings.db_pool_pre_ping),
        "future": True,
    }
    if backend == "postgresql":
        kwargs["pool_size"] = int(app_settings.db_pool_size)
        kwargs["max_overflow"] = int(app_settings.db_max_overflow)
        kwargs["pool_recycle"] = int(app_settings.db_pool_recycle)
    return kwargs


def _configure_postgres_timezone(dbapi_connection: Any, _connection_record: Any) -> None:
    """Ensure PostgreSQL sessions operate in UTC to match application timestamps."""
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("SET TIME ZONE 'UTC'")
    finally:
        cursor.close()


def create_configured_engine(app_settings: Settings) -> Engine:
    """Create the SQLAlchemy engine and attach dialect-specific connect listeners."""
    created_engine = create_engine(
        app_settings.database_url,
        **build_engine_kwargs(app_settings),
    )
    if created_engine.dialect.name == "postgresql":
        event.listen(created_engine, "connect", _configure_postgres_timezone)
    return created_engine


engine = create_configured_engine(settings)
# Keep committed ORM attributes readable without issuing lazy SELECTs after
# intermediate status commits (especially critical over remote PostgreSQL).
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
    future=True,
)


def init_db() -> None:
    """Create all tables if they do not already exist.

    SQLite + a single-developer FYP project does not warrant a full
    migration framework (e.g. Alembic); schema creation on startup is the
    documented initialization strategy.
    """
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency that yields a request-scoped DB session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Context manager for use outside of FastAPI request handlers (e.g. background tasks)."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
