"""Focused Alembic setup, SQLite round-trip, and PostgreSQL DDL migration tests."""
from __future__ import annotations

import io
import sqlite3
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker

from app.models.database_models import (
    AnalysisResult,
    AnalysisStatus,
    Base,
    Comment,
    CommentAnalysis,
    SentimentLabel,
    Video,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ALEMBIC_INI = REPO_ROOT / "alembic.ini"

EXPECTED_TABLES = {
    "videos",
    "comments",
    "comment_analyses",
    "analysis_results",
    "transcripts",
    "video_transcript_preferences",
    "podcast_topics",
    "transcript_segments",
    "topic_segment_links",
    "comment_transcript_matches",
    "module_a_runs",
    "transcript_segment_embeddings",
    "transcript_summaries",
    "transcript_processing_runs",
    "comment_alignment_runs",
    "comment_alignment_decisions",
    "comment_alignment_segment_matches",
    "users",
    "user_videos",
    "youtube_search_cache",
    "user_interests",
    "user_bookmarks",
}


def _make_alembic_config(
    *, db_url: str | None = None, stdout: io.StringIO | None = None
) -> Config:
    cfg = Config(str(ALEMBIC_INI), stdout=stdout) if stdout is not None else Config(str(ALEMBIC_INI))
    if db_url is not None:
        cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


def test_alembic_config_and_metadata_discover_all_21_tables():
    cfg = _make_alembic_config()
    assert (cfg.get_main_option("sqlalchemy.url") or "").strip() == ""

    script_dir = ScriptDirectory.from_config(cfg)
    revisions = list(script_dir.walk_revisions())
    assert len(revisions) >= 1
    head_rev = script_dir.get_current_head()
    assert head_rev is not None

    assert set(Base.metadata.tables.keys()) == EXPECTED_TABLES
    assert len(Base.metadata.tables) == 22

    # Confirm migration chain contains expected schema objects and Postgres-safe checks
    migration_text = "\n".join(
        Path(rev.path).read_text(encoding="utf-8") for rev in revisions if rev.path
    )
    for table_name in EXPECTED_TABLES:
        assert (
            f"op.create_table('{table_name}'" in migration_text
            or f'op.create_table(\n        "{table_name}"' in migration_text
            or f'op.create_table("{table_name}"' in migration_text
        )
    assert "is_matched = FALSE" in migration_text
    assert "is_matched = TRUE" in migration_text
    assert "is_matched = 0" not in migration_text
    assert "is_matched = 1" not in migration_text
    assert "sa.LargeBinary()" in migration_text
    assert "ondelete='CASCADE'" in migration_text
    assert "ondelete='SET NULL'" in migration_text


def test_alembic_sqlite_upgrade_drift_check_and_downgrade(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "alembic_test.db"
    db_url = "sqlite:///" + db_path.as_posix()
    monkeypatch.setenv("DATABASE_URL", db_url)
    cfg = _make_alembic_config()

    command.upgrade(cfg, "head")

    engine = create_engine(db_url, connect_args={"check_same_thread": False}, future=True)
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        assert EXPECTED_TABLES.issubset(tables)
        assert "alembic_version" in tables

        # Zero autogenerate schema drift between initial migration and Base.metadata
        command.check(cfg)

        # Exercise ORM write/read on Alembic-migrated SQLite schema
        SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
        with SessionLocal() as db:
            v = Video(video_id="alb12345678", url="https://youtu.be/alb12345678", title="Alembic Test")
            db.add(v)
            db.flush()
            c = Comment(
                video_id=v.id,
                youtube_comment_id="c_alb",
                original_text="Great podcast",
                processed_text="Great podcast",
            )
            db.add(c)
            db.flush()
            db.add(
                CommentAnalysis(
                    comment_id=c.id,
                    is_spam=False,
                    sentiment_label=SentimentLabel.POSITIVE,
                )
            )
            db.add(AnalysisResult(video_id=v.id, status=AnalysisStatus.COMPLETED))
            db.commit()
    finally:
        engine.dispose()

    with sqlite3.connect(db_path) as raw:
        raw.execute("PRAGMA foreign_keys=ON")
        assert raw.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert raw.execute("PRAGMA foreign_key_check").fetchall() == []

    # Downgrade to base drops all 21 application tables cleanly
    command.downgrade(cfg, "base")
    engine_after = create_engine(db_url, connect_args={"check_same_thread": False}, future=True)
    try:
        remaining = set(inspect(engine_after).get_table_names())
        assert EXPECTED_TABLES.isdisjoint(remaining)
        assert remaining == {"alembic_version"}
    finally:
        engine_after.dispose()

    # Re-upgrading from empty base restores all 21 tables
    command.upgrade(cfg, "head")
    engine_reup = create_engine(db_url, connect_args={"check_same_thread": False}, future=True)
    try:
        restored = set(inspect(engine_reup).get_table_names())
        assert EXPECTED_TABLES.issubset(restored)
    finally:
        engine_reup.dispose()


def test_alembic_offline_postgresql_sql_generation(monkeypatch, capsys):
    """Verify PostgreSQL DDL generation in offline mode (does not connect to a live PG server)."""
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg://postgres:placeholder@localhost:5432/postgres",
    )

    cfg_up = _make_alembic_config()
    command.upgrade(cfg_up, "head", sql=True)
    up_sql = capsys.readouterr().out

    for table_name in EXPECTED_TABLES:
        assert f"CREATE TABLE {table_name}" in up_sql
    assert "CREATE TYPE" not in up_sql
    assert "is_matched = FALSE" in up_sql
    assert "is_matched = TRUE" in up_sql
    assert "is_matched = 0" not in up_sql
    assert "is_matched = 1" not in up_sql
    assert "SERIAL" in up_sql
    assert "BYTEA" in up_sql

    head_rev = ScriptDirectory.from_config(_make_alembic_config()).get_current_head()
    assert head_rev is not None
    cfg_down = _make_alembic_config()
    command.downgrade(cfg_down, f"{head_rev}:base", sql=True)
    down_sql = capsys.readouterr().out
    for table_name in EXPECTED_TABLES:
        assert f"DROP TABLE {table_name}" in down_sql
