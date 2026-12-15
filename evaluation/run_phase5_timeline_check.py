"""Module A Phase 5 Stage 4: sentiment-timeline consistency & performance check.

WHAT THIS IS NOT
----------------
This is NOT an accuracy evaluation. PodLens has no sentiment gold labels: the per-comment
sentiment used here comes from the Phase 1-2 classifier and has never been human-verified
against a reference. Nothing in this script measures whether a timeline's sentiment is
*correct*. What it measures is whether the Phase 5 endpoint is internally consistent
(every comment accounted for exactly once, percentages well-formed, buckets capped,
responses deterministic) and how long it takes on real transcripts and real comments.

No gold labels are read here, no comparison against gold is made, and nothing is tuned.
RmLj4B4xkfY is the Part 7B held-out podcast; it is re-aligned in this script only so the
consistency and performance checks cover all four transcripts. Re-running an alignment
over a held-out podcast without looking at its gold labels is not a second look at
held-out: no threshold, config or decision in PodLens depends on anything measured here.

CONFIGURATION
-------------
Phase 4 runs at the shipped production defaults: alignment_min_similarity=0.38, relevance
gate OFF, align-v1.0. video_duration_seconds is left NULL, as it is for the Part 7B runs:
that column feeds the compatibility fingerprint and explicit-timestamp validation, so
populating it would make these runs incomparable with Part 7B. The consequence is that
the three TXT transcripts have no real time axis, so their timelines are reported on a
0-100% "episode progress" axis (progress_start_pct / progress_end_pct), never in seconds.

SAFETY
------
podlens.db is opened read-only (file:...?mode=ro) and is hashed, together with any -wal
and -shm sidecars, before and after the run. The disposable database lives outside the
repository, under the system temp directory, and is deleted at the end. No network calls,
no package installs, no production code or default changes.

Outputs (never overwrites an earlier report):
  evaluation/phase5_timeline_check_report.md
  evaluation/phase5_timeline_check_report.json
  evaluation/phase5_timeline_data/<video_id>_buckets.csv
  evaluation/phase5_timeline_data/<video_id>_segments.csv
  evaluation/phase5_timeline_data/<video_id>_timeline.json

No comment text appears in any output file: comment IDs and aggregates only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sqlite3
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker

from app.config import get_settings
from app.database import repository
from app.models.database_models import (
    Base,
    Comment,
    CommentAlignmentDecision,
    CommentAlignmentRun,
    CommentAlignmentSegmentMatch,
    CommentAnalysis,
    Video,
)
from app.services.alignment_orchestration_service import (
    AlignmentExecutionStage,
    AlignmentOrchestrationRequest,
    AlignmentOrchestrationService,
)
from app.services.comment_alignment_service import CommentAlignmentService
from app.services.comment_matching import AlignmentMatchingConfig
from evaluation.run_part_7b_calibrated import (
    HELD_OUT_VIDEOS,
    RAW_TRANSCRIPTS,
    TRANSCRIPT_FILES,
    VIDEO_ORDER,
)
from evaluation.run_part_7c_benchmark import (
    PeakRSSSampler,
    _db_total_bytes,
    machine_environment,
)

BASE = Path(__file__).parent
LIVE_DB = BASE.parent / "podlens.db"
DATA_DIR = BASE / "phase5_timeline_data"
REPORT_MD = BASE / "phase5_timeline_check_report.md"
REPORT_JSON = BASE / "phase5_timeline_check_report.json"

# Request configurations exercised per video. bucket_seconds applies only in timestamp
# mode and bucket_count only in estimated mode; the endpoint echoes the ignored one.
DEFAULT_PARAMS: dict[str, object] = {}
SMALL_BUCKET_PARAMS = {"bucket_seconds": 5}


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


def live_db_snapshot() -> dict:
    """Hash the live DB and every sidecar that could carry a hidden write."""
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


def make_disposable_db(db_path: Path):
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 15.0},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _pragmas(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA busy_timeout=5000")
        cur.close()

    Base.metadata.create_all(engine)
    return engine, sessionmaker(
        bind=engine, autoflush=False, autocommit=False, future=True
    )


def copy_subset_readonly(SessionFactory, *, video_ids: list[str]) -> dict[str, int]:
    """Copy videos, comments and comment_analyses out of the live DB, read-only.

    Phase 5 needs the sentiment label, which the shared Part 7B exporter
    (evaluation/annotation_tools.export_readonly_subset_to_disposable_db) does not copy
    because 7B never reads sentiment. Rather than change a helper the frozen 7B scripts
    depend on, this script does its own copy and carries sentiment_label across.
    """
    src = sqlite3.connect(f"file:{LIVE_DB.resolve()}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    counts = {"videos": 0, "comments": 0, "comment_analyses": 0, "with_sentiment": 0}
    try:
        placeholders = ",".join("?" for _ in video_ids)
        v_rows = src.execute(
            f"SELECT * FROM videos WHERE video_id IN ({placeholders}) ORDER BY id ASC",
            list(video_ids),
        ).fetchall()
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
                            is_spam=(
                                bool(ca["is_spam"]) if ca["is_spam"] is not None else None
                            ),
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
            dst.commit()
        return counts
    finally:
        src.close()


def load_transcripts(SessionFactory) -> dict[str, int]:
    from app.services.transcript_service import upload_and_save_transcript

    out: dict[str, int] = {}
    with SessionFactory() as db:
        for video_id in VIDEO_ORDER:
            fname = TRANSCRIPT_FILES[video_id]
            raw = (RAW_TRANSCRIPTS / fname).read_bytes()
            tx = upload_and_save_transcript(db, video_id, filename=fname, raw_bytes=raw)
            db.commit()
            out[video_id] = int(tx.id)
    return out


# ---------------------------------------------------------------------------
# Phase 4 alignment at the shipped defaults
# ---------------------------------------------------------------------------


def load_shared_embedding(settings) -> tuple[object, float]:
    from app.services.embedding_service import get_shared_embedding_service

    t0 = time.perf_counter()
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
    return emb, round(time.perf_counter() - t0, 3)


def run_alignment(orch, *, video_id: str, transcript_id: int, db_path: Path) -> dict:
    stages: list[str] = []

    def _cb(stage: AlignmentExecutionStage, _tx: int | None) -> None:
        stages.append(stage.value if hasattr(stage, "value") else str(stage))

    with PeakRSSSampler() as rss:
        t0 = time.perf_counter()
        result = orch.run(
            AlignmentOrchestrationRequest(
                video_id=video_id, transcript_id=transcript_id, include_topics=True
            ),
            stage_callback=_cb,
        )
        elapsed = time.perf_counter() - t0
    return {
        "video_id": video_id,
        "transcript_id": transcript_id,
        "run_id": result.run_id,
        "lifecycle_status": (
            result.lifecycle_status.value
            if hasattr(result.lifecycle_status, "value")
            else str(result.lifecycle_status)
        ),
        "seconds": round(elapsed, 3),
        "stage_order": stages,
        "peak_rss_mb": (
            round(rss.peak_bytes / (1024**2), 1) if rss.peak_bytes else None
        ),
        "db_size_bytes": _db_total_bytes(db_path),
    }


def persisted_run_counters(SessionFactory, run_id: int) -> dict:
    with SessionFactory() as db:
        run = db.get(CommentAlignmentRun, int(run_id))
        return {
            "status": run.status.value,
            "total_comments": int(run.total_comments),
            "eligible_comments": int(run.eligible_comments),
            "matched_comments": int(run.matched_comments),
            "unmatched_comments": int(run.unmatched_comments),
            "excluded_comments": int(run.excluded_comments),
            "failed_comments": int(run.failed_comments),
            "semantic_match_count": int(run.semantic_match_count),
            "timestamp_match_count": int(run.timestamp_match_count),
            "timestamp_only_match_count": int(run.timestamp_only_match_count),
            "conflict_count": int(run.conflict_count),
            "accepted_segment_match_count": int(run.accepted_segment_match_count),
            "is_degraded": bool(run.is_degraded),
            "video_duration_seconds": run.video_duration_seconds,
        }


def unlabeled_sentiment_audit(SessionFactory, *, run_id: int) -> dict:
    """Where did the comments with no sentiment label end up?

    Every bucket reports ``unlabeled`` separately, and across all four videos it comes
    out as 0. That is a claim worth evidencing rather than asserting, so this counts the
    NULL-sentiment comments in the run and breaks them down by outcome.
    """
    with SessionFactory() as db:
        rows = db.execute(
            select(
                CommentAlignmentDecision.outcome_status,
                CommentAnalysis.sentiment_label,
            )
            .join(Comment, Comment.id == CommentAlignmentDecision.comment_id)
            .outerjoin(CommentAnalysis, CommentAnalysis.comment_id == Comment.id)
            .where(CommentAlignmentDecision.alignment_run_id == int(run_id))
        ).all()
    by_outcome: dict[str, int] = {}
    total_unlabeled = 0
    for outcome, label in rows:
        if label is not None:
            continue
        total_unlabeled += 1
        key = str(outcome)
        by_outcome[key] = by_outcome.get(key, 0) + 1
    return {
        "comments_without_sentiment_label": total_unlabeled,
        "outcome_breakdown": by_outcome,
        "all_non_accepted": all(
            k in ("excluded", "unmatched", "unresolved_conflict", "failed")
            for k in by_outcome
        ),
    }


def persisted_decision_outcomes(SessionFactory, run_id: int) -> dict[int, tuple]:
    """(outcome_status, is_matched, rank-1 segment_id) per comment, from the DB."""
    with SessionFactory() as db:
        rows = db.execute(
            select(
                CommentAlignmentDecision.comment_id,
                CommentAlignmentDecision.outcome_status,
                CommentAlignmentDecision.is_matched,
                CommentAlignmentSegmentMatch.segment_id,
            )
            .outerjoin(
                CommentAlignmentSegmentMatch,
                (CommentAlignmentSegmentMatch.decision_id == CommentAlignmentDecision.id)
                & (CommentAlignmentSegmentMatch.rank == 1),
            )
            .where(CommentAlignmentDecision.alignment_run_id == int(run_id))
        ).all()
    return {
        int(r.comment_id): (
            str(r.outcome_status),
            bool(r.is_matched),
            None if r.segment_id is None else int(r.segment_id),
        )
        for r in rows
    }


# ---------------------------------------------------------------------------
# Reproducibility against the Part 7B matching path
# ---------------------------------------------------------------------------


def part_7b_path_outcomes(
    SessionFactory, *, video_id: str, transcript_id: int
) -> dict[int, tuple]:
    """Re-run the exact matching path Part 7B used, at the production default config.

    DEVIATION, reported in the report: the approved plan said to compare the disposable
    run's counters against "the Part 7B results at 0.38 gate OFF". The frozen Part 7B
    reports store gold-evaluation metrics (TP/FP/FN over annotated rows) only -- they
    contain no per-video total/eligible/matched/unmatched/excluded/failed counters to
    compare with, because the 7B scripts never went through the Stage 5 orchestrator or
    the persistence layer at all. So instead of comparing against stored aggregates this
    re-runs 7B's own code path (CommentAlignmentService.prepare_alignment_inputs +
    match_prepared_inputs with AlignmentMatchingConfig(), i.e. the shipped defaults) and
    compares it with the orchestrator's persisted decisions per comment. That is a
    strictly stronger check than six aggregate counters, and it reads no gold labels.
    """
    service = CommentAlignmentService.from_settings(session_factory=SessionFactory)
    with SessionFactory() as db:
        prepared = service.prepare_alignment_inputs(
            video_id, db=db, transcript_id=transcript_id
        )
        result = service.match_prepared_inputs(
            prepared, db=db, matching_config=AlignmentMatchingConfig()
        )
    out: dict[int, tuple] = {}
    for item in result.items:
        ordered = sorted(item.accepted_matches, key=lambda m: m.rank)
        out[int(item.comment_id)] = (
            str(item.outcome_status),
            bool(item.is_matched),
            int(ordered[0].segment_id) if ordered else None,
        )
    return out


def compare_outcomes(persisted: dict[int, tuple], reference: dict[int, tuple]) -> dict:
    only_persisted = sorted(set(persisted) - set(reference))
    only_reference = sorted(set(reference) - set(persisted))
    shared = sorted(set(persisted) & set(reference))
    differing = [
        {
            "comment_id": cid,
            "persisted": list(persisted[cid]),
            "part_7b_path": list(reference[cid]),
        }
        for cid in shared
        if persisted[cid] != reference[cid]
    ]

    def _counters(src: dict[int, tuple]) -> dict:
        statuses: dict[str, int] = {}
        for status, _m, _s in src.values():
            statuses[status] = statuses.get(status, 0) + 1
        return statuses

    return {
        "comments_in_persisted_run": len(persisted),
        "comments_in_part_7b_path": len(reference),
        "comment_ids_only_in_persisted_run": only_persisted,
        "comment_ids_only_in_part_7b_path": only_reference,
        "differing_comment_count": len(differing),
        "differing_comments": differing[:20],
        "outcome_status_breakdown_persisted": _counters(persisted),
        "outcome_status_breakdown_part_7b_path": _counters(reference),
        "identical": (
            not only_persisted and not only_reference and not differing
        ),
    }


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------


@contextmanager
def api_client_for(SessionFactory, settings):
    """TestClient bound to the disposable DB; the live DB is never opened."""
    from fastapi.testclient import TestClient

    import app.main as app_main
    from app.api import comment_alignment as ca_api
    from app.database.connection import get_db
    from app.main import app

    def _override_get_db():
        db = SessionFactory()
        try:
            yield db
        finally:
            db.close()

    orig_init_db = app_main.init_db
    app_main.init_db = lambda: None
    app.dependency_overrides[get_db] = _override_get_db
    ca_api._ALIGNMENT_JOB_MANAGER.startup(settings)
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        app_main.init_db = orig_init_db


def timeline_request(client, video_id: str, params: dict) -> tuple[dict, float]:
    t0 = time.perf_counter()
    resp = client.get(f"/api/videos/{video_id}/sentiment-timeline", params=params)
    elapsed = time.perf_counter() - t0
    if resp.status_code != 200:
        raise RuntimeError(
            f"sentiment-timeline returned {resp.status_code} for {video_id}: {resp.text[:400]}"
        )
    return resp.json(), elapsed


# ---------------------------------------------------------------------------
# Consistency checks
# ---------------------------------------------------------------------------


def consistency_checks(
    body: dict,
    *,
    body_with_segments: dict,
    body_small_buckets: dict,
    body_verified: dict,
    body_repeat: dict,
    expected_mode: str,
    max_buckets: int,
    run_counters: dict,
) -> list[dict]:
    checks: list[dict] = []

    def _check(name: str, ok: bool, detail: object = "") -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    totals = body["totals"]
    dropped = (
        totals["dropped_no_rank1_match"]
        + totals["dropped_inconsistent_decision"]
        + totals["dropped_unknown_segment_comments"]
        + totals["dropped_unplaceable_comments"]
    )
    accounted = totals["aggregated_comments"] + sum(totals["not_aggregated"].values()) + dropped
    _check(
        "every_decision_accounted_for_exactly_once",
        accounted == totals["total_decisions"],
        {
            "total_decisions": totals["total_decisions"],
            "aggregated": totals["aggregated_comments"],
            "not_aggregated": totals["not_aggregated"],
            "dropped": dropped,
            "sum": accounted,
        },
    )

    # Unplaceable comments never reach aggregated_comments (they are dropped before the
    # per-segment accumulator), so the bucket total equals aggregated_comments exactly.
    # This is also the "each comment counted once" check: a comment counted twice would
    # push the bucket sum above it.
    bucket_sum = sum(b["n_comments"] for b in body["buckets"])
    _check(
        "bucket_comment_sum_equals_aggregated_comments",
        bucket_sum == totals["aggregated_comments"],
        {"bucket_sum": bucket_sum, "aggregated": totals["aggregated_comments"]},
    )

    _check(
        "timeline_mode_as_expected",
        body["timeline_mode"] == expected_mode,
        {"actual": body["timeline_mode"], "expected": expected_mode},
    )

    bad_pct = [
        {
            "bucket_index": b["bucket_index"],
            "sum": (
                b["metrics"]["percent_positive"]
                + b["metrics"]["percent_negative"]
                + b["metrics"]["percent_neutral"]
            ),
        }
        for b in body["buckets"]
        if not b["metrics"]["low_sample"]
        and abs(
            b["metrics"]["percent_positive"]
            + b["metrics"]["percent_negative"]
            + b["metrics"]["percent_neutral"]
            - 100.0
        )
        > 0.01
    ]
    _check("unmasked_bucket_percentages_sum_to_100", not bad_pct, bad_pct)

    _check(
        "include_segments_changes_no_aggregate",
        body_with_segments["buckets"] == body["buckets"]
        and body_with_segments["totals"] == body["totals"]
        and body_with_segments["parameters"] == body["parameters"],
        "",
    )
    _check(
        "include_segments_actually_returns_segments",
        bool(body_with_segments["segments"]) and not body["segments"],
        {"n_segments": len(body_with_segments["segments"])},
    )

    _check(
        "bucket_count_never_exceeds_max_buckets",
        len(body["buckets"]) <= max_buckets
        and len(body_small_buckets["buckets"]) <= max_buckets,
        {
            "default_buckets": len(body["buckets"]),
            "bucket_seconds_5_buckets": len(body_small_buckets["buckets"]),
            "max_buckets": max_buckets,
        },
    )

    _check(
        "verify_currentness_true_is_current_verified",
        body_verified["currentness_status"] == "current_verified"
        and body_verified["verification_ran"] is True,
        {
            "status": body_verified["currentness_status"],
            "reasons": body_verified["currentness_reasons"],
        },
    )
    _check(
        "verify_currentness_false_is_current_unverified",
        body["currentness_status"] == "current_unverified"
        and body["verification_ran"] is False,
        {"status": body["currentness_status"]},
    )

    # Stage 5 clamp. The guarantee the clamp actually provides is that the estimated-mode
    # bucket count never exceeds the number of placeable segments. It does NOT guarantee
    # zero structurally empty buckets, because segment midpoints are unevenly spaced on
    # the progress axis -- two can share a bucket and leave another with none. That
    # residual is measured and reported in §3.2 rather than asserted here, because a
    # check must test an implemented property, not a hoped-for one.
    if body["timeline_mode"] == "estimated_relative":
        placeable = sum(
            1 for s in body_with_segments["segments"] if s["is_placeable"]
        )
        _check(
            "estimated_bucket_count_never_exceeds_placeable_segments",
            len(body["buckets"]) <= placeable,
            {"buckets": len(body["buckets"]), "placeable_segments": placeable},
        )
    else:
        _check(
            "timestamp_mode_exempt_from_the_estimated_bucket_clamp",
            "requested_bucket_count" not in body["parameters"]["applied"],
            {"applied": body["parameters"]["applied"]},
        )

    _check("repeated_request_is_byte_identical", body_repeat == body, "")

    _check(
        "totals_reconcile_with_run_counters",
        totals["run_counters"]["total_comments"] == run_counters["total_comments"]
        and totals["run_counters"]["matched_comments"] == run_counters["matched_comments"]
        and totals["total_decisions"] == run_counters["total_comments"],
        {
            "response_run_counters": totals["run_counters"],
            "db_run_counters": run_counters,
        },
    )

    return checks


# ---------------------------------------------------------------------------
# Chart-ready output
# ---------------------------------------------------------------------------


def write_chart_data(body: dict, body_with_segments: dict, video_id: str) -> list[str]:
    """One buckets CSV, one segments CSV and the verbatim response per video.

    Column names never mix axes: timestamp mode writes start_seconds/end_seconds and
    estimated mode writes progress_start_pct/progress_end_pct. No comment text is
    written anywhere -- IDs and aggregates only.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    timestamp_mode = body["timeline_mode"] == "timestamp"
    axis_cols = (
        ["start_seconds", "end_seconds"]
        if timestamp_mode
        else ["progress_start_pct", "progress_end_pct"]
    )
    written: list[str] = []

    bucket_path = DATA_DIR / f"{video_id}_buckets.csv"
    with bucket_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["video_id", "timeline_mode", "bucket_index"]
            + axis_cols
            + [
                "n_comments",
                "positive",
                "negative",
                "neutral",
                "unlabeled",
                "n_scored",
                "low_sample",
                "percent_positive",
                "percent_negative",
                "percent_neutral",
                "net_sentiment",
                "mean_sentiment_confidence",
                "reply_count",
                "like_sum",
                "segment_count",
            ]
        )
        for b in body["buckets"]:
            if timestamp_mode:
                axis = [round(b["bucket_start"], 3), round(b["bucket_end"], 3)]
            else:
                axis = [
                    round(b["bucket_start"] * 100.0, 4),
                    round(b["bucket_end"] * 100.0, 4),
                ]
            m, c = b["metrics"], b["counts"]
            w.writerow(
                [video_id, body["timeline_mode"], b["bucket_index"]]
                + axis
                + [
                    b["n_comments"],
                    c["positive"],
                    c["negative"],
                    c["neutral"],
                    c["unlabeled"],
                    c["n_scored"],
                    int(m["low_sample"]),
                    m["percent_positive"],
                    m["percent_negative"],
                    m["percent_neutral"],
                    m["net_sentiment"],
                    m["mean_sentiment_confidence"],
                    b["reply_count"],
                    b["like_sum"],
                    len(b["segment_ids"]),
                ]
            )
    written.append(bucket_path.name)

    segment_path = DATA_DIR / f"{video_id}_segments.csv"
    with segment_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["video_id", "timeline_mode", "segment_id", "segment_index"]
            + axis_cols
            + [
                "timing_source",
                "is_placeable",
                "n_comments",
                "positive",
                "negative",
                "neutral",
                "unlabeled",
                "n_scored",
                "low_sample",
                "net_sentiment",
                "reply_count",
                "like_sum",
            ]
        )
        for s in body_with_segments["segments"]:
            if timestamp_mode:
                axis = [s["start_seconds"], s["end_seconds"]]
            else:
                axis = [
                    round(s["position_rel_start"] * 100.0, 4),
                    round(s["position_rel_end"] * 100.0, 4),
                ]
            m, c = s["metrics"], s["counts"]
            w.writerow(
                [video_id, body["timeline_mode"], s["segment_id"], s["segment_index"]]
                + axis
                + [
                    s["timing_source"],
                    int(s["is_placeable"]),
                    s["n_comments"],
                    c["positive"],
                    c["negative"],
                    c["neutral"],
                    c["unlabeled"],
                    c["n_scored"],
                    int(m["low_sample"]),
                    m["net_sentiment"],
                    s["reply_count"],
                    s["like_sum"],
                ]
            )
    written.append(segment_path.name)

    json_path = DATA_DIR / f"{video_id}_timeline.json"
    json_path.write_text(
        json.dumps(body_with_segments, indent=2, default=str), encoding="utf-8"
    )
    written.append(json_path.name)
    return written


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _fmt_check_table(checks: list[dict]) -> str:
    lines = ["| Check | Result |", "| --- | --- |"]
    for c in checks:
        lines.append(f"| `{c['check']}` | {'PASS' if c['passed'] else 'FAIL'} |")
    return "\n".join(lines)


def write_report(result: dict) -> None:
    per_video = result["per_video"]
    all_checks = [c for v in per_video.values() for c in v["consistency_checks"]]
    n_pass = sum(1 for c in all_checks if c["passed"])
    overall = "PASS" if n_pass == len(all_checks) else "FAIL"

    md: list[str] = []
    md.append("# Phase 5 Stage 4 — Sentiment Timeline Consistency & Performance Check\n")
    md.append(f"_Generated: {result['generated_at']}_\n")

    md.append("## 0. This is NOT an accuracy evaluation\n")
    md.append(
        "> **PodLens has no sentiment gold labels.** The per-comment sentiment aggregated "
        "into these timelines comes from the Phase 1–2 classifier and has never been "
        "human-verified against a reference. Nothing in this report measures whether a "
        "timeline's sentiment is *correct*, and no number here may be cited as a sentiment "
        "accuracy result. What is measured is internal consistency (every comment "
        "accounted for exactly once, percentages well-formed, buckets capped, responses "
        "deterministic) and endpoint performance on real transcripts and real comments.\n"
    )

    md.append("## 1. Design, and what it does and does not establish\n")
    md.append(
        "- Four transcripts from `evaluation/raw_transcripts/`, loaded into a disposable "
        "database through the production `upload_and_save_transcript` path.\n"
        "- Comments and their existing Phase 1–2 analyses are copied out of `podlens.db` "
        "**read-only** (`file:...?mode=ro`). The live database is hashed, with its `-wal` "
        "and `-shm` sidecars, before and after — see §7.\n"
        "- Phase 4 runs at the **shipped production defaults**: "
        "`alignment_min_similarity=0.38`, relevance gate **OFF**, `align-v1.0`. No "
        "production default, embedding model, schema or `podlens.db` row is changed.\n"
        "- `video_duration_seconds` is left **NULL**, exactly as in the Part 7B runs. That "
        "column feeds the alignment compatibility fingerprint and explicit-timestamp "
        "validation, so populating it would make these runs incomparable with Part 7B. "
        "The consequence: the three TXT transcripts have no real time axis and their "
        "timelines are reported on a **0–100% episode-progress axis**, never in seconds.\n"
        f"- **Held-out rule.** `{HELD_OUT_VIDEOS[0]}` is the Part 7B held-out podcast. It is "
        "re-aligned here *only* for this consistency and performance check. **No gold "
        "labels are read, no comparison against gold is made, and nothing is tuned.** No "
        "threshold, configuration or decision in PodLens depends on anything measured in "
        "this report, so re-running an alignment over it is not a second look at held-out.\n"
        "- No network calls, no package installs, no commit or push.\n"
    )

    env = result["machine_environment"]
    md.append("## 2. Machine environment\n")
    md.append(
        f"- CPU: {env['cpu']} ({env['cpu_logical_cores']} logical cores)\n"
        f"- RAM: {env['total_ram_gb']} GB\n"
        f"- OS: {env['os']}\n"
        f"- Python {env['python']}, torch {env['torch']} "
        f"({env['torch_num_threads']} threads), numpy {env['numpy']}\n"
        f"- Embedding model load: {result['model_load_seconds']} s (excluded from all "
        "timings below)\n"
    )

    md.append("## 3. Per-video timeline summary\n")
    md.append(
        "| Video | Transcript | Mode | Segments | Buckets | Decisions | Aggregated | "
        "Not aggregated | Dropped |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    for vid in VIDEO_ORDER:
        v = per_video[vid]
        t = v["totals"]
        dropped = (
            t["dropped_no_rank1_match"]
            + t["dropped_inconsistent_decision"]
            + t["dropped_unknown_segment_comments"]
            + t["dropped_unplaceable_comments"]
        )
        md.append(
            f"| `{vid}` | {v['transcript_file']} | {v['timeline_mode']} | "
            f"{v['segment_count']} | {v['bucket_count']} | {t['total_decisions']} | "
            f"{t['aggregated_comments']} | {sum(t['not_aggregated'].values())} | {dropped} |"
        )
    md.append("")
    md.append(
        "`Not aggregated` is excluded + unmatched + any other non-accepted outcome; "
        "`Dropped` is the four diagnostic counters combined (no rank-1 match, inconsistent "
        "decision, unknown segment, unplaceable). Every column sums to `Decisions` — "
        "checked per video in §4.\n"
    )

    md.append("### 3.1 Sentiment mix of the aggregated comments\n")
    md.append(
        "| Video | Positive | Negative | Neutral | Unlabeled | Reply count | Like sum |\n"
        "| --- | --- | --- | --- | --- | --- | --- |"
    )
    for vid in VIDEO_ORDER:
        v = per_video[vid]
        mix = v["aggregated_sentiment_mix"]
        md.append(
            f"| `{vid}` | {mix['positive']} | {mix['negative']} | {mix['neutral']} | "
            f"{mix['unlabeled']} | {v['totals']['reply_count']} | {v['totals']['like_sum']} |"
        )
    md.append(
        "\nThese are classifier outputs with no gold reference — counts only, not an "
        "accuracy claim.\n"
    )
    md.append(
        f"`Unlabeled` is 0 everywhere, which needs explaining rather than asserting. Of "
        f"the {result['copy_counts']['comment_analyses']} copied analyses, "
        f"{result['copy_counts']['comment_analyses'] - result['copy_counts']['with_sentiment']} "
        "carry no sentiment label. Per video, every one of them lands on a **non-accepted** "
        "decision (spam is excluded before matching), so none reaches a bucket:\n"
    )
    for vid in VIDEO_ORDER:
        a = per_video[vid]["unlabeled_sentiment_audit"]
        md.append(
            f"- `{vid}`: {a['comments_without_sentiment_label']} unlabeled → "
            f"`{a['outcome_breakdown']}` "
            f"({'all non-accepted' if a['all_non_accepted'] else '**some accepted**'})\n"
        )

    md.append("### 3.2 Stage 5 change: the estimated-mode bucket clamp\n")
    md.append(
        "The first run of this check (before Stage 5) exposed a presentation defect "
        "rather than a correctness one. `RmLj4B4xkfY` has 8 transcript segments, but the "
        "default `bucket_count` is 20, and in estimated mode a bucket only ever receives "
        "a segment whose **midpoint** falls inside it. With 8 midpoints spread over 20 "
        "buckets, 12 buckets could never receive a segment at all — yet they were "
        "serialised with `n_comments: 0`, which a chart reads as *\"no comments here\"* "
        "when the truth is *\"no transcript segment here\"*. Two different facts rendered "
        "identically.\n"
    )
    md.append(
        "Stage 5 clamps `bucket_count` in estimated mode to the number of placeable "
        "segments, records the original as `requested_bucket_count`, and warns. "
        "`timestamp` mode is deliberately **not** clamped: there an empty bucket means "
        "\"no comments in this stretch of the episode\", which is real information. The "
        "effect in this run:\n"
    )
    md.append(
        "| Video | Mode | Requested buckets | Applied buckets | Buckets with no segment |\n"
        "| --- | --- | --- | --- | --- |"
    )
    for vid in VIDEO_ORDER:
        v = per_video[vid]
        applied = v["parameters_applied"]
        if v["timeline_mode"] == "estimated_relative":
            requested = applied.get("requested_bucket_count", applied["bucket_count"])
            applied_desc = str(applied["bucket_count"])
        else:
            requested = "n/a (width-based)"
            applied_desc = f"{applied['bucket_seconds']:g}s width"
        md.append(
            f"| `{vid}` | {v['timeline_mode']} | {requested} | {applied_desc} | "
            f"{v['buckets_with_no_segment']} |"
        )
    md.append(
        "\nTimestamp mode legitimately retains buckets with no segment, so `oX7OduG1YmI` "
        "is expected to be non-zero in the last column.\n"
    )
    md.append("#### The clamp reduces the problem but does not eliminate it\n")
    md.append(
        "On `RmLj4B4xkfY` the clamp takes structurally empty buckets from **12 of 20 "
        f"down to {per_video['RmLj4B4xkfY']['buckets_with_no_segment']} of 8** — a real "
        "improvement, but **not zero**, and the report says so rather than claiming a "
        "clean result. Clamping to the segment count is necessary but not sufficient, "
        "because segment midpoints are **unevenly spaced** on the cumulative-text-length "
        "progress axis while buckets are equal width. Two midpoints can share one bucket "
        "and leave a neighbour with none. The measured positions on this transcript:\n"
    )
    md.append(
        "| Segment | Progress span | Midpoint | Bucket (width 12.5%) |\n| --- | --- | --- | --- |"
    )
    for seg in per_video["RmLj4B4xkfY"]["segment_positions"]:
        md.append(
            f"| {seg['segment_index']} | {seg['start_pct']:.2f}–{seg['end_pct']:.2f}% | "
            f"{seg['mid_pct']:.2f}% | {seg['bucket_index']} |"
        )
    md.append(
        "\nSegments 6 and 7 both land in bucket 7 (midpoints 89.60% and 98.27%), so "
        "bucket 5 (62.5–75%) receives nothing. Eliminating the residual entirely would "
        "require abandoning equal-width buckets for equal-segment-count (quantile) "
        "buckets, which changes what a bucket *means*: it would no longer be a fixed "
        "slice of episode progress, and bucket widths would vary within one chart. That "
        "is a design change beyond this stage's approved scope and is **not** made here. "
        "The residual is listed as limitation 7.\n"
    )

    md.append("## 4. Consistency checks\n")
    md.append(f"**{n_pass}/{len(all_checks)} checks passed — {overall}.**\n")
    for vid in VIDEO_ORDER:
        md.append(f"### `{vid}`\n")
        md.append(_fmt_check_table(per_video[vid]["consistency_checks"]))
        md.append("")
        failed = [c for c in per_video[vid]["consistency_checks"] if not c["passed"]]
        for c in failed:
            md.append(f"- **FAILED** `{c['check']}`: `{c['detail']}`\n")

    md.append("### 4.1 What the bucket-cap check actually exercised\n")
    md.append(
        "`bucket_count_never_exceeds_max_buckets` passes on all four videos, but it is "
        "only a *real* test of the widening logic where `bucket_seconds` is applied at "
        "all. In estimated mode `bucket_seconds` is the ignored parameter, so the "
        "`bucket_seconds=5` request there changes nothing and the check passes trivially. "
        "Stated explicitly so the four PASS rows are not read as four independent "
        "confirmations:\n"
    )
    triggered = []
    for vid in VIDEO_ORDER:
        v = per_video[vid]
        applied = v["parameters_applied_bucket_seconds_5"]
        if "requested_bucket_seconds" in applied:
            triggered.append(vid)
            md.append(
                f"- `{vid}` ({v['timeline_mode']}): **widening fired** — requested "
                f"{applied['requested_bucket_seconds']}s, applied "
                f"{applied['bucket_seconds']}s, "
                f"{v['buckets_at_bucket_seconds_5']} buckets (cap "
                f"{result['configuration']['sentiment_timeline_max_buckets']}).\n"
            )
        else:
            md.append(
                f"- `{vid}` ({v['timeline_mode']}): `bucket_seconds` ignored by mode; "
                f"applied `{applied}` — the cap was never approached, so this row is "
                "not evidence about widening.\n"
            )
    md.append(
        f"\nSo the timestamp-mode bucket cap is exercised by **{len(triggered)} of 4** "
        "videos here, for the same reason as limitation 3: only one evaluation "
        "transcript has real timestamps. The unit tests in "
        "`tests/test_sentiment_timeline_service.py` cover the widening arithmetic "
        "directly, including the floating-point edge where `end/cap` rounds to `cap + 1` "
        "buckets.\n"
    )

    md.append("## 5. Endpoint performance\n")
    md.append(
        "| Video | Comments | Segments | Cold (s) | Warm (s) | verify=true (s) | "
        "include_segments (s) |\n| --- | --- | --- | --- | --- | --- | --- |"
    )
    for vid in VIDEO_ORDER:
        v = per_video[vid]
        tm = v["timings_seconds"]
        md.append(
            f"| `{vid}` | {v['comment_count']} | {v['segment_count']} | {tm['cold']} | "
            f"{tm['warm']} | {tm['verify_currentness_true']} | {tm['include_segments']} |"
        )
    md.append("")
    md.append(
        "`verify_currentness=true` is the only O(comments) work on the read path: it "
        "re-prepares every comment and recomputes the source and compatibility "
        "fingerprints. The gap between the `warm` and `verify=true` columns is the cost of "
        "that guarantee. Neither path loads embedding-model weights.\n"
    )
    md.append("### 5.1 Phase 4 alignment cost (setup, not the endpoint)\n")
    md.append("| Video | Alignment (s) | Peak RSS (MB) | Run status |\n| --- | --- | --- | --- |")
    for vid in VIDEO_ORDER:
        a = per_video[vid]["alignment"]
        md.append(
            f"| `{vid}` | {a['seconds']} | {a['peak_rss_mb']} | "
            f"{per_video[vid]['run_counters']['status']} |"
        )
    md.append("")
    md.append(
        "The three TXT transcripts finish as `semantic_only_completed`, not `completed`: "
        "with no segment timestamps the explicit-timestamp matching leg has nothing to "
        "work with, so the run is semantically complete but not timestamp-ready. That is "
        "a clean run status (`_SUPPORTED_CLEAN_RUN_STATUSES` includes it), which is why "
        "all four timelines are served. It is distinct from `timestamp_only_completed`, "
        "the degraded case where *semantic* matching was unavailable — none of these runs "
        "hit it, so no \"semantic matching was unavailable\" warning appears in any "
        "response.\n"
    )

    md.append("## 6. Reproducibility against the Part 7B matching path\n")
    md.append(
        "**Deviation from the approved plan, stated plainly.** The plan asked for the "
        "disposable run's counters (total/eligible/matched/unmatched/excluded/failed) to "
        "be compared with \"the Part 7B results at 0.38 gate OFF\". The frozen Part 7B "
        "reports do not contain those counters: they store gold-evaluation metrics "
        "(TP/FP/FN over annotated rows) only, because the 7B scripts never went through "
        "the Stage 5 orchestrator or the persistence layer. There is therefore nothing "
        "stored to compare six aggregates against. Instead this re-runs **Part 7B's own "
        "code path** — `CommentAlignmentService.prepare_alignment_inputs` + "
        "`match_prepared_inputs` with `AlignmentMatchingConfig()` (the shipped defaults) — "
        "and compares it with the orchestrator's persisted decisions **per comment**, "
        "which is strictly stronger than comparing aggregates. No gold labels are read. "
        "Nothing was changed to make the two agree.\n"
    )
    md.append(
        "| Video | Comments (persisted / 7B path) | Differing comments | Identical |\n"
        "| --- | --- | --- | --- |"
    )
    for vid in VIDEO_ORDER:
        r = per_video[vid]["reproducibility"]
        md.append(
            f"| `{vid}` | {r['comments_in_persisted_run']} / "
            f"{r['comments_in_part_7b_path']} | {r['differing_comment_count']} | "
            f"{'yes' if r['identical'] else 'NO'} |"
        )
    md.append("")
    for vid in VIDEO_ORDER:
        r = per_video[vid]["reproducibility"]
        md.append(
            f"- `{vid}` outcome mix — persisted: `{r['outcome_status_breakdown_persisted']}`; "
            f"7B path: `{r['outcome_status_breakdown_part_7b_path']}`\n"
        )
        if not r["identical"]:
            md.append(
                f"  - differing comment ids (first 20): "
                f"`{[d['comment_id'] for d in r['differing_comments']]}`\n"
                f"  - only in persisted run: `{r['comment_ids_only_in_persisted_run'][:20]}`\n"
                f"  - only in 7B path: `{r['comment_ids_only_in_part_7b_path'][:20]}`\n"
            )

    before, after = result["live_db_before"], result["live_db_after"]
    md.append("## 7. Live database integrity\n")
    md.append(
        "| Artifact | Before | After | Unchanged |\n| --- | --- | --- | --- |"
    )
    for label in ("db", "wal", "shm"):
        b, a = before[f"{label}_sha256"], after[f"{label}_sha256"]
        md.append(
            f"| `podlens.db{'' if label == 'db' else '-' + label}` | "
            f"`{(b or 'absent')[:16]}` | `{(a or 'absent')[:16]}` | "
            f"{'yes' if b == a else '**NO**'} |"
        )
    md.append("")
    md.append(
        f"- `podlens.db` size: {before['db_bytes']} → {after['db_bytes']} bytes\n"
        f"- Full before SHA-256: `{before['db_sha256']}`\n"
        f"- Full after SHA-256: `{after['db_sha256']}`\n"
        f"- Opened read-only as `file:...?mode=ro`; the copy step issues no writes.\n"
        f"- Disposable database: `{result['disposable_db_path']}` "
        f"({result['disposable_db_bytes']} bytes at end of run), "
        f"{'deleted' if result['disposable_db_deleted'] else '**NOT DELETED**'}.\n"
    )
    md.append(
        f"- Read-only subset copied: {result['copy_counts']}\n"
    )

    md.append("## 8. Chart-ready data\n")
    md.append(
        "Written under `evaluation/phase5_timeline_data/`. Charts are produced outside "
        "the repository: matplotlib is not installed and nothing was installed for this "
        "run. **Axis columns are never mixed** — timestamp mode writes "
        "`start_seconds`/`end_seconds`, estimated mode writes "
        "`progress_start_pct`/`progress_end_pct` (0–100% of episode progress, not time). "
        "No comment text appears in any file: comment IDs and aggregates only.\n"
    )
    md.append("| Video | Mode | Axis columns | Files |\n| --- | --- | --- | --- |")
    for vid in VIDEO_ORDER:
        v = per_video[vid]
        axis = (
            "start_seconds / end_seconds"
            if v["timeline_mode"] == "timestamp"
            else "progress_start_pct / progress_end_pct"
        )
        md.append(
            f"| `{vid}` | {v['timeline_mode']} | {axis} | "
            + ", ".join(f"`{f}`" for f in v["chart_files"])
            + " |"
        )
    md.append("")

    md.append("## 9. Limitations\n")
    md.append(
        "1. **No sentiment gold.** Repeated from §0 because it is the single most "
        "important caveat: nothing here establishes sentiment accuracy.\n"
        "2. **Four podcasts, one language.** 801 comments over four English episodes is a "
        "narrow sample; the timings in §5 are a single machine's single run.\n"
        "3. **Only one transcript has real timestamps.** `oX7OduG1YmI` (SRT) is the only "
        "timestamp-mode timeline. The other three are estimated-relative, so the "
        "timestamp-mode bucketing path is exercised by exactly one real transcript.\n"
        "4. **Estimated mode is an ordering, not a clock.** A 0–100% progress position "
        "assumes a roughly constant speech rate across the episode. It is labelled "
        "`estimated_relative` in every response and must never be presented as time.\n"
        "5. **Alignment quality is inherited.** A timeline can only be as good as the "
        "Phase 4 matches under it; Part 7B's precision/recall numbers are the relevant "
        "quality evidence, and they are modest.\n"
        "6. **Timings exclude model load** and were taken with the embedding model already "
        "resident; a cold process pays the load cost once.\n"
        "7. **Structurally empty buckets are reduced, not eliminated.** The Stage 5 clamp "
        "takes `RmLj4B4xkfY` from 12 structurally empty buckets of 20 down to "
        f"{per_video['RmLj4B4xkfY']['buckets_with_no_segment']} of 8, but equal-width "
        "buckets over unevenly spaced segment midpoints cannot reach zero — see §3.2. A "
        "chart of an 8-segment transcript can therefore still show one bucket that reads "
        "as \"no comments\" when it means \"no segment\". Quantile bucketing would fix it "
        "at the cost of equal-width progress slices; that trade-off is not taken here.\n"
        "8. **A coarse transcript still gives a coarse timeline.** With 8 segments each "
        "bucket covers roughly an eighth of the episode. Low segment resolution is "
        "inherent to the transcript and no bucketing choice can recover detail that is "
        "not there: a comment matched to a 13%-wide segment is localised to 13% of the "
        "episode, no better.\n"
        "9. **Spam removal, not sentiment coverage, is why `unlabeled` is 0.** See §3.1: "
        "every NULL-sentiment comment is excluded before aggregation. A corpus where "
        "non-spam comments lacked sentiment would populate the `unlabeled` column, and "
        "that path is covered only by unit tests here.\n"
    )

    md.append("## 10. Status\n")
    md.append(
        f"- Consistency checks: **{n_pass}/{len(all_checks)} passed** ({overall}).\n"
        f"- Reproducibility vs the Part 7B matching path: "
        f"{sum(1 for v in per_video.values() if v['reproducibility']['identical'])}/"
        f"{len(per_video)} videos identical per comment.\n"
        f"- `podlens.db` unchanged: "
        f"{'yes' if before['db_sha256'] == after['db_sha256'] else '**NO**'}.\n"
        "- No production defaults, embedding model, schema or `podlens.db` rows changed. "
        "No packages installed. No network calls. No commit or push.\n"
    )

    REPORT_MD.write_text("\n".join(md), encoding="utf-8")
    REPORT_JSON.write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    from datetime import datetime, timezone

    settings = get_settings()
    max_buckets = int(settings.sentiment_timeline_max_buckets)

    print("Hashing live podlens.db (read-only) ...")
    before = live_db_snapshot()
    print(f"  db sha256={before['db_sha256']}  bytes={before['db_bytes']}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="podlens_phase5_"))
    db_path = tmp_dir / "phase5_timeline.db"
    print(f"Disposable DB: {db_path}")
    engine, SessionFactory = make_disposable_db(db_path)

    result: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "machine_environment": machine_environment(),
        "live_db_before": before,
        "disposable_db_path": str(db_path),
        "configuration": {
            "alignment_min_similarity": settings.alignment_min_similarity,
            "alignment_relevance_gate_enabled": settings.alignment_relevance_gate_enabled,
            "alignment_algorithm_version": settings.alignment_algorithm_version,
            "sentiment_timeline_min_sample": settings.sentiment_timeline_min_sample,
            "sentiment_timeline_default_bucket_seconds": settings.sentiment_timeline_default_bucket_seconds,
            "sentiment_timeline_default_bucket_count": settings.sentiment_timeline_default_bucket_count,
            "sentiment_timeline_max_buckets": max_buckets,
            "video_duration_seconds": "left NULL (as in Part 7B)",
        },
        "per_video": {},
    }

    try:
        print("Copying read-only subset (videos, comments, analyses incl. sentiment) ...")
        result["copy_counts"] = copy_subset_readonly(
            SessionFactory, video_ids=VIDEO_ORDER
        )
        print(f"  {result['copy_counts']}")

        print("Loading the four transcripts ...")
        tx_by_video = load_transcripts(SessionFactory)
        print(f"  {tx_by_video}")

        print("Loading the embedding model once ...")
        emb, model_load_seconds = load_shared_embedding(settings)
        result["model_load_seconds"] = model_load_seconds
        print(f"  {model_load_seconds} s (excluded from all reported timings)")

        orch = AlignmentOrchestrationService.from_settings(
            settings, session_factory=SessionFactory, embedding_service=emb
        )

        alignment_by_video: dict[str, dict] = {}
        for video_id in VIDEO_ORDER:
            print(f"Aligning {video_id} at the shipped defaults ...")
            alignment_by_video[video_id] = run_alignment(
                orch,
                video_id=video_id,
                transcript_id=tx_by_video[video_id],
                db_path=db_path,
            )
            print(
                f"  {alignment_by_video[video_id]['lifecycle_status']} in "
                f"{alignment_by_video[video_id]['seconds']}s"
            )

        print("Re-running the Part 7B matching path for comparison ...")
        repro_by_video: dict[str, dict] = {}
        for video_id in VIDEO_ORDER:
            run_id = alignment_by_video[video_id]["run_id"]
            persisted = persisted_decision_outcomes(SessionFactory, run_id)
            reference = part_7b_path_outcomes(
                SessionFactory, video_id=video_id, transcript_id=tx_by_video[video_id]
            )
            repro_by_video[video_id] = compare_outcomes(persisted, reference)
            print(
                f"  {video_id}: "
                f"{'identical' if repro_by_video[video_id]['identical'] else 'DIFFERS'}"
            )

        print("Exercising the sentiment-timeline endpoint ...")
        with api_client_for(SessionFactory, settings) as client:
            for video_id in VIDEO_ORDER:
                with SessionFactory() as db:
                    segs = repository.get_transcript_segments(
                        db, tx_by_video[video_id]
                    )
                    segment_count = len(segs)
                    video = repository.get_video_by_video_id(db, video_id)
                    comment_count = (
                        db.query(Comment).filter(Comment.video_id == video.id).count()
                    )

                body_cold, t_cold = timeline_request(client, video_id, DEFAULT_PARAMS)
                body_warm, t_warm = timeline_request(client, video_id, DEFAULT_PARAMS)
                body_repeat, _ = timeline_request(client, video_id, DEFAULT_PARAMS)
                body_seg, t_seg = timeline_request(
                    client, video_id, {"include_segments": "true"}
                )
                body_small, _ = timeline_request(
                    client, video_id, SMALL_BUCKET_PARAMS
                )
                body_verified, t_verified = timeline_request(
                    client, video_id, {"verify_currentness": "true"}
                )

                expected_mode = (
                    "timestamp"
                    if TRANSCRIPT_FILES[video_id].endswith(".srt")
                    else "estimated_relative"
                )
                run_counters = persisted_run_counters(
                    SessionFactory, alignment_by_video[video_id]["run_id"]
                )
                checks = consistency_checks(
                    body_warm,
                    body_with_segments=body_seg,
                    body_small_buckets=body_small,
                    body_verified=body_verified,
                    body_repeat=body_repeat,
                    expected_mode=expected_mode,
                    max_buckets=max_buckets,
                    run_counters=run_counters,
                )
                chart_files = write_chart_data(body_warm, body_seg, video_id)

                mix = {"positive": 0, "negative": 0, "neutral": 0, "unlabeled": 0}
                for b in body_warm["buckets"]:
                    for key in mix:
                        mix[key] += b["counts"][key]

                result["per_video"][video_id] = {
                    "transcript_file": TRANSCRIPT_FILES[video_id],
                    "transcript_id": tx_by_video[video_id],
                    "segment_count": segment_count,
                    "comment_count": comment_count,
                    "timeline_mode": body_warm["timeline_mode"],
                    "bucket_count": len(body_warm["buckets"]),
                    "currentness_status_default": body_warm["currentness_status"],
                    "currentness_status_verified": body_verified["currentness_status"],
                    "parameters_applied": body_warm["parameters"]["applied"],
                    "parameters_applied_bucket_seconds_5": body_small["parameters"][
                        "applied"
                    ],
                    "buckets_at_bucket_seconds_5": len(body_small["buckets"]),
                    "buckets_with_no_segment": sum(
                        1 for b in body_warm["buckets"] if not b["segment_ids"]
                    ),
                    # Only useful for a transcript coarse enough to inspect by eye; kept
                    # for every video so the report's §3.2 table is never hand-written.
                    "segment_positions": (
                        [
                            {
                                "segment_index": s["segment_index"],
                                "start_pct": s["position_rel_start"] * 100.0,
                                "end_pct": s["position_rel_end"] * 100.0,
                                "mid_pct": (
                                    s["position_rel_start"] + s["position_rel_end"]
                                )
                                / 2.0
                                * 100.0,
                                "bucket_index": next(
                                    (
                                        b["bucket_index"]
                                        for b in body_warm["buckets"]
                                        if s["segment_id"] in b["segment_ids"]
                                    ),
                                    None,
                                ),
                            }
                            for s in body_seg["segments"]
                        ]
                        if len(body_seg["segments"]) <= 20
                        else []
                    ),
                    "unlabeled_sentiment_audit": unlabeled_sentiment_audit(
                        SessionFactory,
                        run_id=alignment_by_video[video_id]["run_id"],
                    ),
                    "warnings": body_warm["warnings"],
                    "reasons": body_warm["reasons"],
                    "totals": body_warm["totals"],
                    "aggregated_sentiment_mix": mix,
                    "run_counters": run_counters,
                    "alignment": alignment_by_video[video_id],
                    "reproducibility": repro_by_video[video_id],
                    "consistency_checks": checks,
                    "timings_seconds": {
                        "cold": round(t_cold, 4),
                        "warm": round(t_warm, 4),
                        "include_segments": round(t_seg, 4),
                        "verify_currentness_true": round(t_verified, 4),
                    },
                    "chart_files": chart_files,
                }
                n_ok = sum(1 for c in checks if c["passed"])
                print(
                    f"  {video_id}: {body_warm['timeline_mode']}, "
                    f"{len(body_warm['buckets'])} buckets, {n_ok}/{len(checks)} checks"
                )

        result["disposable_db_bytes"] = _db_total_bytes(db_path)
    finally:
        engine.dispose()
        deleted = False
        try:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            deleted = not tmp_dir.exists()
        except Exception:
            deleted = False
        result["disposable_db_deleted"] = deleted
        result.setdefault("disposable_db_bytes", None)

    result["live_db_after"] = live_db_snapshot()
    write_report(result)

    after = result["live_db_after"]
    all_checks = [
        c for v in result["per_video"].values() for c in v["consistency_checks"]
    ]
    print("\n--- summary ---")
    print(
        f"consistency: {sum(1 for c in all_checks if c['passed'])}/{len(all_checks)} passed"
    )
    print(
        "reproducibility identical: "
        f"{sum(1 for v in result['per_video'].values() if v['reproducibility']['identical'])}"
        f"/{len(result['per_video'])}"
    )
    print(f"podlens.db unchanged: {before['db_sha256'] == after['db_sha256']}")
    print(f"disposable DB deleted: {result['disposable_db_deleted']} ({tmp_dir})")
    print(f"report: {REPORT_MD}")


if __name__ == "__main__":
    main()
