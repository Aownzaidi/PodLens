"""Build a disposable database for manual frontend testing of Module A.

WHY THIS EXISTS
---------------
Manual UI testing must never touch podlens.db. Clicking "Align comments" in the
browser writes alignment runs, decisions and segment matches, and uploading a
transcript writes transcripts and segments. podlens.db also has 0 transcripts, so
the alignment and timeline views have nothing to show against it anyway.

This script therefore builds a *separate* SQLite database, outside the repository,
containing:

  * the videos, comments and comment analyses copied read-only out of podlens.db
    (including sentiment_label, which Phase 5 needs),
  * the four evaluation transcripts from evaluation/raw_transcripts,
  * a completed Phase 4 alignment run per video at the shipped production
    defaults (alignment_min_similarity=0.38, relevance gate OFF).

Unlike evaluation/run_phase5_timeline_check.py, the database is KEPT: it is the
fixture every manual check runs against.

SAFETY
------
podlens.db is opened read-only (file:...?mode=ro) and hashed, with any -wal/-shm
sidecars, before and after the run; the script fails loudly if it changed. No
network calls, no package installs, no production code or default changes. The
embedding model is loaded from the local cache, exactly as the app loads it.

USAGE
-----
    .\\.venv\\Scripts\\python.exe -m scripts.make_ui_test_db

Options:
    --out PATH       Where to write the database. Default:
                     %LOCALAPPDATA%\\Temp\\podlens_ui_test\\podlens_ui_test.db
                     (POSIX: $TMPDIR/podlens_ui_test/podlens_ui_test.db)
    --force          Replace an existing database at that path.
    --videos ID,ID   Restrict to a subset of the four evaluation videos.

Then start the API against it (PowerShell), and open http://127.0.0.1:8000/:

    $env:DATABASE_URL = "sqlite:///C:/Users/<you>/AppData/Local/Temp/podlens_ui_test/podlens_ui_test.db"
    .\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

The script prints the exact two lines to paste, with the real path filled in.
Note the forward slashes: a SQLAlchemy sqlite:/// URL takes a POSIX-style path
even on Windows. Unset it again with `Remove-Item Env:\\DATABASE_URL` so later
commands in the same shell go back to podlens.db.

The frontend is served by the same process (app/main.py mounts frontend/ at /),
so no second server and no build step is needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.config import get_settings
from app.models.database_models import (
    AnalysisResult,
    AnalysisStatus,
    Base,
    Comment,
    CommentAlignmentRun,
    CommentAnalysis,
    Video,
)
from app.services.alignment_orchestration_service import (
    AlignmentOrchestrationRequest,
    AlignmentOrchestrationService,
)
from evaluation.run_part_7b_calibrated import (
    RAW_TRANSCRIPTS,
    TRANSCRIPT_FILES,
    VIDEO_ORDER,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_DB = REPO_ROOT / "podlens.db"
DEFAULT_OUT = Path(tempfile.gettempdir()) / "podlens_ui_test" / "podlens_ui_test.db"


# ---------------------------------------------------------------------------
# Live database safety
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def live_db_snapshot() -> dict[str, object]:
    out: dict[str, object] = {"path": str(LIVE_DB)}
    for label, path in (
        ("db", LIVE_DB),
        ("wal", LIVE_DB.with_name(LIVE_DB.name + "-wal")),
        ("shm", LIVE_DB.with_name(LIVE_DB.name + "-shm")),
    ):
        out[f"{label}_sha256"] = _sha256(path)
        out[f"{label}_bytes"] = path.stat().st_size if path.exists() else None
    return out


# ---------------------------------------------------------------------------
# Disposable database
# ---------------------------------------------------------------------------


def make_db(db_path: Path):
    """Same engine configuration the evaluation scripts use for disposable DBs."""
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 15.0},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _pragmas(dbapi_conn, _rec):  # pragma: no cover - exercised manually
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA busy_timeout=5000")
        cur.close()

    Base.metadata.create_all(engine)
    return engine, sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


def _remap_comment_ids(raw: str | None, comment_id_map: dict[int, int]) -> str | None:
    """Rewrite a JSON list of comment PKs to the copy's PKs, dropping unknowns."""
    if not raw:
        return raw
    try:
        ids = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(ids, list):
        return None
    return json.dumps(
        [comment_id_map[int(cid)] for cid in ids if int(cid) in comment_id_map]
    )


def _as_datetime(raw):
    """sqlite3 hands back DATETIME columns as strings; SQLAlchemy wants objects."""
    if raw is None or isinstance(raw, datetime):
        return raw
    try:
        return datetime.fromisoformat(str(raw))
    except ValueError:
        return None


def _as_enum(enum_cls, raw):
    """Accept either the stored name or the value of a SQLAlchemy Enum column."""
    if raw is None or isinstance(raw, enum_cls):
        return raw
    text = str(raw)
    try:
        return enum_cls[text]
    except KeyError:
        return enum_cls(text)


def copy_subset_readonly(SessionFactory, *, video_ids: list[str]) -> dict[str, int]:
    """Copy videos, comments, comment_analyses and analysis_results, read-only.

    Carries sentiment_label across, which Phase 5 needs and which the shared
    Part 7B exporter does not copy. Mirrors
    evaluation/run_phase5_timeline_check.copy_subset_readonly; kept as its own
    copy rather than importing, so a change made for the UI fixture can never
    alter what the frozen evaluation scripts do.

    analysis_results is copied too, which the Phase 5 script does not need: the UI
    reaches Module A through a selected video, and a video is only selectable
    once /api/history returns an analysis_id for it. Primary keys are reassigned
    on insert, so analysis_results.important_comment_ids (a JSON list of comment
    PKs) is remapped to the new ids rather than copied verbatim.
    """
    src = sqlite3.connect(f"file:{LIVE_DB.resolve()}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    counts = {
        "videos": 0,
        "comments": 0,
        "comment_analyses": 0,
        "with_sentiment": 0,
        "analysis_results": 0,
    }
    try:
        placeholders = ",".join("?" for _ in video_ids)
        v_rows = src.execute(
            f"SELECT * FROM videos WHERE video_id IN ({placeholders}) ORDER BY id ASC",
            list(video_ids),
        ).fetchall()
        found = {row["video_id"] for row in v_rows}
        missing = [vid for vid in video_ids if vid not in found]
        if missing:
            raise SystemExit(
                f"podlens.db has no rows for {missing}. The UI fixture needs the "
                "Phase 1-2 analyses of the evaluation videos; analyse them first."
            )

        with SessionFactory() as dst:
            for vr in v_rows:
                v = Video(
                    video_id=vr["video_id"],
                    url=vr["url"],
                    title=vr["title"],
                    channel_title=vr["channel_title"],
                    channel_id=vr["channel_id"],
                    description=vr["description"],
                    view_count=vr["view_count"],
                    like_count=vr["like_count"],
                    comment_count=vr["comment_count"],
                    comments_disabled=bool(vr["comments_disabled"]),
                )
                dst.add(v)
                dst.flush()
                counts["videos"] += 1

                comment_id_map: dict[int, int] = {}
                for cr in src.execute(
                    "SELECT * FROM comments WHERE video_id = ? ORDER BY id ASC",
                    (vr["id"],),
                ).fetchall():
                    c = Comment(
                        video_id=v.id,
                        youtube_comment_id=cr["youtube_comment_id"],
                        parent_youtube_comment_id=cr["parent_youtube_comment_id"],
                        is_reply=bool(cr["is_reply"]),
                        author_display_name=cr["author_display_name"],
                        author_channel_id=cr["author_channel_id"],
                        original_text=cr["original_text"],
                        processed_text=cr["processed_text"],
                        like_count=int(cr["like_count"] or 0),
                        reply_count=int(cr["reply_count"] or 0),
                    )
                    dst.add(c)
                    dst.flush()
                    comment_id_map[int(cr["id"])] = int(c.id)
                    counts["comments"] += 1

                    ca = src.execute(
                        "SELECT * FROM comment_analyses WHERE comment_id = ?",
                        (cr["id"],),
                    ).fetchone()
                    if ca is None:
                        continue
                    label = ca["sentiment_label"]
                    dst.add(
                        CommentAnalysis(
                            comment_id=c.id,
                            is_spam=bool(ca["is_spam"]) if ca["is_spam"] is not None else None,
                            spam_confidence=ca["spam_confidence"],
                            spam_model_version=ca["spam_model_version"],
                            sentiment_label=label,
                            sentiment_confidence=ca["sentiment_confidence"],
                            sentiment_model_version=ca["sentiment_model_version"],
                        )
                    )
                    counts["comment_analyses"] += 1
                    if label is not None:
                        counts["with_sentiment"] += 1

                for ar in src.execute(
                    "SELECT * FROM analysis_results WHERE video_id = ? ORDER BY id ASC",
                    (vr["id"],),
                ).fetchall():
                    dst.add(
                        AnalysisResult(
                            video_id=v.id,
                            status=_as_enum(AnalysisStatus, ar["status"]),
                            current_stage=ar["current_stage"],
                            error_message=ar["error_message"],
                            warnings=ar["warnings"],
                            total_comments_collected=int(ar["total_comments_collected"] or 0),
                            total_comments_analyzed=int(ar["total_comments_analyzed"] or 0),
                            spam_count=int(ar["spam_count"] or 0),
                            spam_percentage=float(ar["spam_percentage"] or 0.0),
                            positive_count=int(ar["positive_count"] or 0),
                            negative_count=int(ar["negative_count"] or 0),
                            neutral_count=int(ar["neutral_count"] or 0),
                            important_comment_ids=_remap_comment_ids(
                                ar["important_comment_ids"], comment_id_map
                            ),
                            audience_summary=ar["audience_summary"],
                            discussion_themes=ar["discussion_themes"],
                            future_topics=ar["future_topics"],
                            insights_status=ar["insights_status"],
                            insights_error=ar["insights_error"],
                            completed_at=_as_datetime(ar["completed_at"]),
                        )
                    )
                    counts["analysis_results"] += 1
            dst.commit()
        return counts
    finally:
        src.close()


def load_transcripts(SessionFactory, *, video_ids: list[str]) -> dict[str, int]:
    from app.services.transcript_service import upload_and_save_transcript

    out: dict[str, int] = {}
    with SessionFactory() as db:
        for video_id in video_ids:
            fname = TRANSCRIPT_FILES[video_id]
            raw = (RAW_TRANSCRIPTS / fname).read_bytes()
            tx = upload_and_save_transcript(db, video_id, filename=fname, raw_bytes=raw)
            db.commit()
            out[video_id] = int(tx.id)
    return out


def load_shared_embedding(settings):
    from app.services.embedding_service import get_shared_embedding_service

    emb = get_shared_embedding_service(
        model_name=settings.embedding_model_name,
        model_revision=settings.embedding_model_revision,
        expected_dim=settings.embedding_dimensions,
        max_seq_length=settings.embedding_max_seq_length,
        batch_size=settings.embedding_batch_size,
        force_cpu=settings.force_cpu,
        local_files_only=settings.embedding_local_files_only,
    )
    emb.load()
    return emb


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a disposable DB for manual Module A frontend testing."
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Database path.")
    parser.add_argument(
        "--force", action="store_true", help="Replace an existing database at --out."
    )
    parser.add_argument(
        "--videos",
        default=",".join(VIDEO_ORDER),
        help="Comma-separated video ids (subset of the four evaluation videos).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    video_ids = [vid.strip() for vid in args.videos.split(",") if vid.strip()]
    unknown = [vid for vid in video_ids if vid not in TRANSCRIPT_FILES]
    if unknown:
        print(f"ERROR: no transcript on disk for {unknown}.", file=sys.stderr)
        return 2
    if not video_ids:
        print("ERROR: --videos selected nothing.", file=sys.stderr)
        return 2

    if not LIVE_DB.exists():
        print(f"ERROR: {LIVE_DB} not found.", file=sys.stderr)
        return 2

    out_path: Path = args.out.resolve()
    if out_path.exists():
        if not args.force:
            print(
                f"ERROR: {out_path} already exists. Pass --force to replace it, or "
                "--out to write elsewhere.",
                file=sys.stderr,
            )
            return 2
        for suffix in ("", "-wal", "-shm"):
            victim = out_path.with_name(out_path.name + suffix)
            if victim.exists():
                victim.unlink()
    if REPO_ROOT in out_path.parents or out_path.parent == REPO_ROOT:
        print(
            f"ERROR: {out_path} is inside the repository. The UI fixture must live "
            "outside it so it is never committed.",
            file=sys.stderr,
        )
        return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)

    before = live_db_snapshot()
    print(f"podlens.db SHA-256 before: {before['db_sha256']}")

    settings = get_settings()
    print(
        "Shipped defaults: alignment_min_similarity="
        f"{settings.alignment_min_similarity}, relevance gate "
        f"{'ON' if settings.alignment_relevance_gate_enabled else 'OFF'}"
    )

    engine, SessionFactory = make_db(out_path)
    ok = False
    try:
        print(f"Copying {len(video_ids)} video(s) read-only from podlens.db ...")
        counts = copy_subset_readonly(SessionFactory, video_ids=video_ids)
        print(f"  {counts}")

        print("Loading transcripts from evaluation/raw_transcripts ...")
        transcripts = load_transcripts(SessionFactory, video_ids=video_ids)
        for video_id, transcript_id in transcripts.items():
            print(f"  {video_id} -> transcript_id={transcript_id} ({TRANSCRIPT_FILES[video_id]})")

        print("Loading the embedding model once ...")
        t0 = time.perf_counter()
        emb = load_shared_embedding(settings)
        print(f"  {round(time.perf_counter() - t0, 1)} s")

        orch = AlignmentOrchestrationService.from_settings(
            settings, session_factory=SessionFactory, embedding_service=emb
        )
        for video_id in video_ids:
            print(f"Aligning {video_id} ...")
            t0 = time.perf_counter()
            result = orch.run(
                AlignmentOrchestrationRequest(
                    video_id=video_id,
                    transcript_id=transcripts[video_id],
                    include_topics=True,
                )
            )
            status = getattr(result.lifecycle_status, "value", result.lifecycle_status)
            print(f"  run_id={result.run_id} {status} in {round(time.perf_counter() - t0, 1)} s")

        with SessionFactory() as db:
            runs = db.query(CommentAlignmentRun).all()
            print(f"Persisted {len(runs)} alignment run(s):")
            for run in runs:
                print(
                    f"  run {run.id}: status={run.status.value} "
                    f"total={run.total_comments} matched={run.matched_comments} "
                    f"excluded={run.excluded_comments} degraded={run.is_degraded}"
                )
        ok = True
    finally:
        engine.dispose()

    after = live_db_snapshot()
    print(f"podlens.db SHA-256 after:  {after['db_sha256']}")
    if before != after:
        print("ERROR: podlens.db changed during this run.", file=sys.stderr)
        return 1
    print("podlens.db unchanged (db, -wal and -shm all identical).")

    if not ok:
        return 1

    # A sqlite:/// URL needs a POSIX-style path even on Windows.
    url = "sqlite:///" + out_path.as_posix()
    print()
    print(f"UI test database ready: {out_path}")
    print(f"  size: {out_path.stat().st_size} bytes")
    print()
    print("Start the API against it (PowerShell), then open http://127.0.0.1:8000/ :")
    print(f'  $env:DATABASE_URL = "{url}"')
    print("  .\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000")
    print()
    print("Afterwards: Remove-Item Env:\\DATABASE_URL")
    print("Delete the fixture when finished:")
    print(f"  Remove-Item -Recurse -Force '{out_path.parent}'")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
