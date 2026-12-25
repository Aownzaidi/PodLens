"""Focused SQLite & PostgreSQL compatibility tests (Phase 1 preparation)."""
from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
from sqlalchemy import Enum, create_engine, event, select, text
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.schema import CreateIndex, CreateTable

from app.config import Settings, normalize_database_url
from app.core.exceptions import AlignmentBusyError
from app.database import alignment_repository, repository
from app.database.connection import (
    _configure_postgres_timezone,
    build_engine_kwargs,
    create_configured_engine,
)
from app.services.alignment_orchestration_service import _begin_consistent_deferred_read_tx
from app.models.database_models import (
    AlignmentSource,
    AnalysisResult,
    AnalysisStatus,
    Base,
    Comment,
    CommentAlignmentDecision,
    CommentAlignmentRun,
    CommentAlignmentRunStatus,
    CommentAnalysis,
    CommentTranscriptMatch,
    SentimentLabel,
    Transcript,
    TranscriptSegment,
    TranscriptSourceType,
    TranscriptStatus,
    Video,
)


def _find_check_constraint_sql(table_name: str, constraint_name: str, dialect) -> str:
    table = Base.metadata.tables[table_name]
    compiled = str(CreateTable(table).compile(dialect=dialect))
    pattern = rf"CONSTRAINT\s+{re.escape(constraint_name)}\s+CHECK\s*\((.+)\)"
    for line in compiled.splitlines():
        m = re.search(pattern, line)
        if m:
            return m.group(1)
    raise AssertionError(f"Constraint {constraint_name} not found in compiled DDL for {table_name}:\n{compiled}")


@pytest.mark.parametrize("dialect", [sqlite.dialect(), postgresql.dialect()], ids=["sqlite", "postgresql"])
def test_all_tables_and_indexes_compile_for_sqlite_and_postgresql(dialect):
    # 22 since the per-user ownership table "user_videos" was added.
    assert len(Base.metadata.tables) == 22
    for table in Base.metadata.tables.values():
        ddl = str(CreateTable(table).compile(dialect=dialect))
        assert f"CREATE TABLE {table.name}" in ddl
        for idx in table.indexes:
            idx_ddl = str(CreateIndex(idx).compile(dialect=dialect))
            assert "CREATE INDEX" in idx_ddl or "CREATE UNIQUE INDEX" in idx_ddl


@pytest.mark.parametrize("dialect", [sqlite.dialect(), postgresql.dialect()], ids=["sqlite", "postgresql"])
def test_boolean_check_constraints_use_true_false_not_integers(dialect):
    match_ck = _find_check_constraint_sql(
        "comment_transcript_matches", "ck_match_state_consistency", dialect
    )
    assert "is_matched = FALSE" in match_ck
    assert "is_matched = TRUE" in match_ck
    assert "is_matched = 0" not in match_ck
    assert "is_matched = 1" not in match_ck

    align_ck = _find_check_constraint_sql(
        "comment_alignment_decisions", "ck_align_decision_state_consistency", dialect
    )
    assert "is_matched = TRUE" in align_ck
    assert "is_matched = FALSE" in align_ck
    assert "is_matched = 1" not in align_ck
    assert "is_matched = 0" not in align_ck


def test_boolean_check_constraints_still_enforced_in_sqlite():
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    with SessionLocal() as db:
        v = Video(video_id="chk12345678", url="https://youtu.be/chk12345678", title="Check")
        db.add(v)
        db.flush()
        c = Comment(
            video_id=v.id,
            youtube_comment_id="c_chk",
            original_text="hello",
            processed_text="hello",
        )
        t = Transcript(
            video_id=v.id,
            version_number=1,
            source_type=TranscriptSourceType.UPLOADED_TXT,
            raw_content="segment zero",
            timestamp_available=False,
            status=TranscriptStatus.AVAILABLE,
        )
        db.add_all([c, t])
        db.flush()
        seg = TranscriptSegment(transcript_id=t.id, segment_index=0, text="segment zero")
        db.add(seg)
        db.commit()

        # Valid unmatched & matched legacy rows succeed
        m_unmatched = CommentTranscriptMatch(
            comment_id=c.id,
            transcript_id=t.id,
            segment_id=None,
            is_matched=False,
            alignment_source=AlignmentSource.UNMATCHED,
        )
        db.add(m_unmatched)
        db.flush()

        # Invalid combination violates ck_match_state_consistency
        db.delete(m_unmatched)
        db.flush()
        bad_match = CommentTranscriptMatch(
            comment_id=c.id,
            transcript_id=t.id,
            segment_id=seg.id,
            is_matched=False,
            alignment_source=AlignmentSource.UNMATCHED,
        )
        db.add(bad_match)
        with pytest.raises(IntegrityError):
            db.flush()
        db.rollback()

        # Phase 4 decision check constraint enforcement
        run = CommentAlignmentRun(
            transcript_id=t.id,
            video_id_snapshot=v.video_id,
            transcript_version_snapshot=1,
            selection_mode="automatic",
            result_metadata_schema_version="align-schema-v1",
            status=CommentAlignmentRunStatus.COMPLETED,
            readiness_status="ready",
            semantic_status="completed",
            semantic_ready=True,
            timestamp_ready=False,
            alignment_algorithm_version="align-v1.0",
            preprocessing_version="prep-v1.0",
            embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
            embedding_model_revision="rev1",
            embedding_dimensions=384,
            transcript_segment_fingerprint="sfp1",
            topic_attribution_status="none",
            source_comment_snapshot_fingerprint="cfp1",
            alignment_compatibility_fingerprint="fp1",
            configuration_snapshot_json="{}",
        )
        db.add(run)
        db.flush()

        good_dec = CommentAlignmentDecision(
            alignment_run_id=run.id,
            transcript_id=t.id,
            comment_id=c.id,
            youtube_comment_id_snapshot="c_chk",
            comment_content_hash="h1",
            alignment_compatibility_fingerprint="fp1",
            spam_status="not_spam",
            outcome_status="unmatched",
            is_matched=False,
            semantic_evaluated=True,
            cache_eligible=True,
            retry_recommended=False,
            expected_match_count=0,
        )
        db.add(good_dec)
        db.flush()
        db.delete(good_dec)
        db.flush()

        bad_dec = CommentAlignmentDecision(
            alignment_run_id=run.id,
            transcript_id=t.id,
            comment_id=c.id,
            youtube_comment_id_snapshot="c_chk",
            comment_content_hash="h1",
            alignment_compatibility_fingerprint="fp1",
            spam_status="not_spam",
            outcome_status="matched_semantic",
            is_matched=False,
            semantic_evaluated=True,
            cache_eligible=True,
            retry_recommended=False,
            expected_match_count=0,
        )
        db.add(bad_dec)
        with pytest.raises(IntegrityError):
            db.flush()
        db.rollback()


def test_legacy_enum_columns_standardized_without_native_postgres_enum():
    pg_ca_ddl = str(CreateTable(CommentAnalysis.__table__).compile(dialect=postgresql.dialect()))
    pg_ar_ddl = str(CreateTable(AnalysisResult.__table__).compile(dialect=postgresql.dialect()))

    assert "sentiment_label VARCHAR(32)" in pg_ca_ddl
    assert "sentimentlabel" not in pg_ca_ddl
    assert "status VARCHAR(32) NOT NULL" in pg_ar_ddl
    assert "analysisstatus" not in pg_ar_ddl

    ca_type = CommentAnalysis.__table__.c.sentiment_label.type
    ar_type = AnalysisResult.__table__.c.status.type
    assert isinstance(ca_type, Enum) and ca_type.native_enum is False and ca_type.length == 32
    assert isinstance(ar_type, Enum) and ar_type.native_enum is False and ar_type.length == 32
    assert ca_type.enums == ["positive", "negative", "neutral"]
    assert ar_type.enums == [member.value for member in AnalysisStatus]


def test_legacy_enum_writes_lowercase_and_reads_queries_legacy_uppercase():
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    with SessionLocal() as db:
        v = Video(video_id="enum1234567", url="https://youtu.be/enum1234567", title="Enum")
        db.add(v)
        db.flush()
        c_new = Comment(
            video_id=v.id, youtube_comment_id="c_new", original_text="a", processed_text="a"
        )
        c_leg = Comment(
            video_id=v.id, youtube_comment_id="c_leg", original_text="b", processed_text="b"
        )
        db.add_all([c_new, c_leg])
        db.flush()
        vid_pk = int(v.id)
        c_new_id = int(c_new.id)
        c_leg_id = int(c_leg.id)

        # New ORM write persists lowercase .value
        db.add(CommentAnalysis(comment_id=c_new_id, is_spam=False, sentiment_label=SentimentLabel.POSITIVE))
        db.add(AnalysisResult(video_id=vid_pk, status=AnalysisStatus.COMPLETED))
        db.flush()

        # Legacy SQLite uppercase rows inserted directly still read & query properly
        db.execute(
            text(
                "INSERT INTO comment_analyses (comment_id, is_spam, sentiment_label, is_important) "
                "VALUES (:cid, 0, 'NEGATIVE', 0)"
            ),
            {"cid": c_leg_id},
        )
        db.execute(
            text(
                "INSERT INTO analysis_results ("
                "video_id, status, total_comments_collected, total_comments_analyzed, "
                "spam_count, spam_percentage, positive_count, negative_count, neutral_count, "
                "created_at, updated_at"
                ") VALUES (:vid, 'COMPLETED', 2, 2, 0, 0.0, 1, 1, 0, '2026-01-01 00:00:00', '2026-01-01 00:00:00')"
            ),
            {"vid": vid_pk},
        )
        db.commit()

    with SessionLocal() as db:
        raw_sentiments = dict(
            db.execute(text("SELECT comment_id, sentiment_label FROM comment_analyses")).all()
        )
        assert raw_sentiments[c_new_id] == "positive"
        assert raw_sentiments[c_leg_id] == "NEGATIVE"

        raw_statuses = db.execute(
            text("SELECT status FROM analysis_results ORDER BY id ASC")
        ).scalars().all()
        assert raw_statuses == ["completed", "COMPLETED"]

        analyses = db.scalars(
            select(CommentAnalysis).order_by(CommentAnalysis.id.asc())
        ).all()
        assert [a.sentiment_label for a in analyses] == [
            SentimentLabel.POSITIVE,
            SentimentLabel.NEGATIVE,
        ]

        completed = db.scalars(
            select(AnalysisResult).where(
                AnalysisResult.status.in_([AnalysisStatus.COMPLETED, AnalysisStatus.PARTIAL])
            )
        ).all()
        assert len(completed) == 2
        assert all(r.status == AnalysisStatus.COMPLETED for r in completed)

        latest = repository.get_latest_completed_analysis(db, vid_pk)
        assert latest is not None and latest.status == AnalysisStatus.COMPLETED


def test_database_settings_defaults_and_validation(monkeypatch):
    # Ensure defaults remain local SQLite (tests/conftest.py sets DATABASE_URL=:memory:)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    cfg = Settings(_env_file=None)
    assert cfg.database_url == "sqlite:///./podlens.db"
    assert cfg.db_pool_pre_ping is True
    # 6 + 9 (was 5 + 10): the Timeline & alignment page starts six reads at once,
    # and the ceiling of 15 connections per process is unchanged.
    assert cfg.db_pool_size == 6
    assert cfg.db_max_overflow == 9
    assert cfg.db_pool_size + cfg.db_max_overflow == 15
    assert cfg.db_pool_recycle == 1800
    assert cfg.db_connection_mode == "auto"

    # Environment variable overrides & postgres:// scheme normalization
    monkeypatch.setenv("DATABASE_URL", "postgres://user:pass@db.example.supabase.co:5432/postgres")
    monkeypatch.setenv("DB_POOL_PRE_PING", "false")
    monkeypatch.setenv("DB_POOL_SIZE", "8")
    monkeypatch.setenv("DB_MAX_OVERFLOW", "12")
    monkeypatch.setenv("DB_CONNECTION_MODE", "SESSION")

    env_cfg = Settings(_env_file=None)
    assert env_cfg.database_url == "postgresql://user:pass@db.example.supabase.co:5432/postgres"
    assert env_cfg.db_pool_pre_ping is False
    assert env_cfg.db_pool_size == 8
    assert env_cfg.db_max_overflow == 12
    assert env_cfg.db_connection_mode == "session"

    with pytest.raises(ValueError):
        Settings(_env_file=None, database_url="   ")
    with pytest.raises(ValueError):
        Settings(_env_file=None, db_pool_size=0)
    with pytest.raises(ValueError):
        Settings(_env_file=None, db_max_overflow=-1)
    with pytest.raises(ValueError):
        Settings(_env_file=None, db_connection_mode="pgbouncer_invalid")


def test_build_engine_kwargs_and_postgres_timezone_listener(monkeypatch):
    sqlite_cfg = Settings(_env_file=None, database_url="sqlite:///:memory:")
    sq_kwargs = build_engine_kwargs(sqlite_cfg)
    assert sq_kwargs == {
        "connect_args": {"check_same_thread": False},
        "future": True,
    }

    sq_engine = create_configured_engine(sqlite_cfg)
    assert sq_engine.dialect.name == "sqlite"
    assert not event.contains(sq_engine, "connect", _configure_postgres_timezone)
    sq_engine.dispose()

    pg_cfg = Settings(
        _env_file=None,
        database_url="postgresql+psycopg://postgres:secret@db.example.supabase.co:5432/postgres?sslmode=require",
        db_pool_pre_ping=True,
        db_pool_size=7,
        db_max_overflow=14,
        db_pool_recycle=600,
    )
    pg_kwargs = build_engine_kwargs(pg_cfg)
    assert pg_kwargs == {
        "pool_pre_ping": True,
        "pool_size": 7,
        "max_overflow": 14,
        "pool_recycle": 600,
        "future": True,
    }
    assert "connect_args" not in pg_kwargs

    # Verify _configure_postgres_timezone sets UTC safely on DBAPI connect
    executed: list[str] = []
    closed = []

    class _FakeCursor:
        def execute(self, sql: str):
            executed.append(sql)

        def close(self):
            closed.append(True)

    _configure_postgres_timezone(SimpleNamespace(cursor=lambda: _FakeCursor()), None)
    assert executed == ["SET TIME ZONE 'UTC'"]
    assert closed == [True]

    # Verify create_configured_engine attaches connect listener for PostgreSQL dialect
    fake_pg_engine = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))
    attached: list[tuple] = []
    monkeypatch.setattr("app.database.connection.create_engine", lambda url, **kw: fake_pg_engine)
    monkeypatch.setattr(
        "app.database.connection.event.listen",
        lambda target, identifier, fn: attached.append((target, identifier, fn)),
    )
    created = create_configured_engine(pg_cfg)
    assert created is fake_pg_engine
    assert attached == [(fake_pg_engine, "connect", _configure_postgres_timezone)]


def test_normalize_database_url_handles_sqlite_and_postgres_passwords():
    assert normalize_database_url("  sqlite:///./podlens.db  ") == "sqlite:///./podlens.db"
    assert (
        normalize_database_url("postgres://user:pass%40word@host:5432/db")
        == "postgresql://user:pass%40word@host:5432/db"
    )
    assert (
        normalize_database_url("postgresql+psycopg://user:p@ss@w@rd@host:5432/db?sslmode=require")
        == "postgresql+psycopg://user:p%40ss%40w%40rd@host:5432/db?sslmode=require"
    )
    # Properly percent-encoded %40 is never double-encoded
    already_encoded = "postgresql+psycopg://user:p%40ss@host:5432/db?sslmode=require"
    assert normalize_database_url(already_encoded) == already_encoded


def test_postgres_concurrency_helpers_locking_and_transient_retry(monkeypatch):
    from sqlalchemy.exc import OperationalError

    # SQLSTATE detection for serialization failure (40001), deadlock (40P01), lock_not_available (55P03)
    class _PgErr(Exception):
        def __init__(self, sqlstate: str, msg: str = "err"):
            super().__init__(msg)
            self.sqlstate = sqlstate

    assert alignment_repository._is_postgres_transient_lock_error(
        OperationalError("stmt", {}, _PgErr("40001", "could not serialize access"))
    )
    assert alignment_repository._is_postgres_transient_lock_error(
        OperationalError("stmt", {}, _PgErr("40P01", "deadlock detected"))
    )
    assert alignment_repository._is_postgres_transient_lock_error(
        OperationalError("stmt", {}, _PgErr("55P03", "lock not available"))
    )
    assert not alignment_repository._is_postgres_transient_lock_error(
        OperationalError("stmt", {}, _PgErr("23505", "unique violation"))
    )

    # _begin_consistent_deferred_read_tx sets REPEATABLE READ READ ONLY on PostgreSQL
    pg_sql_executed: list[str] = []

    class _FakePgConn:
        def exec_driver_sql(self, sql: str):
            pg_sql_executed.append(sql)

    class _FakePgSession:
        def get_bind(self):
            return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

        def in_nested_transaction(self):
            return False

        def connection(self):
            return _FakePgConn()

    _begin_consistent_deferred_read_tx(_FakePgSession())  # type: ignore[arg-type]
    assert pg_sql_executed == ["SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"]

    # Already-open read-only transaction (e.g. FastAPI get_current_user) is rolled back
    # cleanly before issuing SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY.
    events: list[str] = []

    class _FakeOpenReadPgConn:
        def exec_driver_sql(self, sql: str):
            events.append(f"sql:{sql}")

    class _FakeOpenReadPgSession:
        def __init__(self, *, dirty: set | None = None):
            self.new = set()
            self.dirty = dirty if dirty is not None else set()
            self.deleted = set()
            self._in_tx = True

        def get_bind(self):
            return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

        def in_nested_transaction(self):
            return False

        def in_transaction(self):
            return self._in_tx

        def rollback(self):
            events.append("rollback")
            self._in_tx = False

        def connection(self):
            return _FakeOpenReadPgConn()

    _begin_consistent_deferred_read_tx(_FakeOpenReadPgSession())  # type: ignore[arg-type]
    assert events == [
        "rollback",
        "sql:SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY",
    ]

    # Pending ORM writes in an open PostgreSQL transaction must never be silently rolled back.
    events.clear()
    with pytest.raises(RuntimeError, match="pending uncommitted writes"):
        _begin_consistent_deferred_read_tx(_FakeOpenReadPgSession(dirty={object()}))  # type: ignore[arg-type]
    assert events == []

    # acquire_alignment_write_lock emits FOR UPDATE on PostgreSQL and returns False on SQLite
    sq_engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(bind=sq_engine)
    SqSession = sessionmaker(bind=sq_engine, future=True)
    with SqSession() as sq_db:
        assert alignment_repository.acquire_alignment_write_lock(sq_db, transcript_id=1) is False
    sq_engine.dispose()

    executed_stmts: list[str] = []

    class _FakePgWriteSession:
        def get_bind(self):
            return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

        def execute(self, stmt):
            executed_stmts.append(str(stmt.compile(dialect=postgresql.dialect())))
            return SimpleNamespace(first=lambda: (1,))

    assert (
        alignment_repository.acquire_alignment_write_lock(
            _FakePgWriteSession(), transcript_id=42  # type: ignore[arg-type]
        )
        is True
    )
    assert len(executed_stmts) == 1 and "FOR UPDATE" in executed_stmts[0]

    # Bounded retry on PostgreSQL 40001 succeeds on attempt 3
    monkeypatch.setattr(alignment_repository.time, "sleep", lambda _s: None)
    calls = 0

    class _RetryPgSession:
        def __init__(self):
            self.rolled_back = 0
            self.closed = 0

        def get_bind(self):
            return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

        def rollback(self):
            self.rolled_back += 1

        def close(self):
            self.closed += 1

    def _flaky_pg(_db):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise OperationalError("stmt", {}, _PgErr("40001", "could not serialize access"))
        return "ok"

    assert alignment_repository._run_owned_tx_with_pg_retry(_RetryPgSession, _flaky_pg) == "ok"  # type: ignore[arg-type]
    assert calls == 3

    # Exhausting retries raises AlignmentBusyError
    with pytest.raises(AlignmentBusyError, match="PostgreSQL serialization/lock contention"):
        alignment_repository._run_owned_tx_with_pg_retry(
            _RetryPgSession,  # type: ignore[arg-type]
            lambda _db: (_ for _ in ()).throw(
                OperationalError("stmt", {}, _PgErr("40P01", "deadlock detected"))
            ),
            max_pg_retries=2,
        )

    # SQLite errors are NOT silently retried inside _run_owned_tx_with_pg_retry
    sq_calls = 0

    class _SqliteSession:
        def get_bind(self):
            return SimpleNamespace(dialect=SimpleNamespace(name="sqlite"))

        def rollback(self):
            pass

        def close(self):
            pass

    def _sqlite_fail(_db):
        nonlocal sq_calls
        sq_calls += 1
        raise OperationalError("stmt", {}, Exception("database is locked"))

    with pytest.raises(OperationalError, match="database is locked"):
        alignment_repository._run_owned_tx_with_pg_retry(_SqliteSession, _sqlite_fail)  # type: ignore[arg-type]
    assert sq_calls == 1
