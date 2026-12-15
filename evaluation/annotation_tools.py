"""Blind annotation sheet generator, validator, read-only exporter, and kappa helper."""
from __future__ import annotations

import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import repository
from app.models.database_models import (
    Base,
    Comment,
    CommentAnalysis,
    Transcript,
    TranscriptSegment,
    Video,
)
from evaluation.schema import (
    TARGET_CATEGORY_COUNTS,
    AnnotationCategory,
    AnnotationItem,
    AnnotationValidationReport,
    BlindAnnotationSheet,
    BlindCommentRow,
    BlindTranscriptSegment,
)

_EMPTY_GOLD_CATEGORIES = {
    AnnotationCategory.GENERIC.value,
    AnnotationCategory.SPAM.value,
    AnnotationCategory.OFF_TOPIC.value,
    AnnotationCategory.HARD_NEGATIVES.value,
}


def export_readonly_subset_to_disposable_db(
    source_db_path: str | Path,
    target_db_path: str | Path,
    *,
    video_ids: Sequence[str] | None = None,
) -> dict[str, int]:
    """Copy videos, comments, and comment_analyses read-only into a fresh disposable 17-table DB."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    src_uri = f"file:{Path(source_db_path).resolve()}?mode=ro"
    src_conn = sqlite3.connect(src_uri, uri=True)
    src_conn.row_factory = sqlite3.Row

    target_engine = create_engine(f"sqlite:///{Path(target_db_path).resolve()}", future=True)
    Base.metadata.create_all(target_engine)
    TargetSession = sessionmaker(bind=target_engine, autoflush=False, autocommit=False, future=True)

    counts = {"videos": 0, "comments": 0, "comment_analyses": 0}
    try:
        if video_ids:
            placeholders = ",".join("?" for _ in video_ids)
            v_rows = src_conn.execute(
                f"SELECT * FROM videos WHERE video_id IN ({placeholders}) ORDER BY id ASC",
                list(video_ids),
            ).fetchall()
        else:
            v_rows = src_conn.execute("SELECT * FROM videos ORDER BY id ASC").fetchall()

        with TargetSession() as dst:
            for vr in v_rows:
                v_obj = Video(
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
                dst.add(v_obj)
                dst.flush()
                counts["videos"] += 1

                c_rows = src_conn.execute(
                    "SELECT * FROM comments WHERE video_id = ? ORDER BY id ASC",
                    (vr["id"],),
                ).fetchall()
                for cr in c_rows:
                    c_obj = Comment(
                        video_id=v_obj.id,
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
                    dst.add(c_obj)
                    dst.flush()
                    counts["comments"] += 1

                    ca = src_conn.execute(
                        "SELECT * FROM comment_analyses WHERE comment_id = ?",
                        (cr["id"],),
                    ).fetchone()
                    if ca is not None:
                        dst.add(
                            CommentAnalysis(
                                comment_id=c_obj.id,
                                is_spam=bool(ca["is_spam"]) if ca["is_spam"] is not None else None,
                                spam_confidence=ca["spam_confidence"],
                                spam_model_version=ca["spam_model_version"],
                                sentiment_confidence=ca["sentiment_confidence"],
                                sentiment_model_version=ca["sentiment_model_version"],
                            )
                        )
                        counts["comment_analyses"] += 1
            dst.commit()
        return counts
    finally:
        src_conn.close()
        target_engine.dispose()


def generate_blind_annotation_sheet(
    db: Session,
    *,
    video_id: str,
    transcript_id: int | None = None,
    comment_limit: int | None = None,
) -> BlindAnnotationSheet:
    """Generate a strictly blind annotation sheet (no system predictions or similarity scores)."""
    video = repository.get_video_by_video_id(db, video_id)
    if video is None:
        raise ValueError(f"Video '{video_id}' not found.")

    if transcript_id is not None:
        tx = repository.get_transcript_by_id(db, int(transcript_id))
        if tx is None or int(tx.video_id) != int(video.id):
            raise ValueError(f"Transcript '{transcript_id}' not found for video '{video_id}'.")
    else:
        tx = repository.resolve_selected_transcript(db, video.id)
        if tx is None:
            raise ValueError(f"No available transcript found for video '{video_id}'.")

    segs = list(
        db.scalars(
            select(TranscriptSegment)
            .where(TranscriptSegment.transcript_id == tx.id)
            .order_by(TranscriptSegment.segment_index.asc())
        ).all()
    )
    stmt = select(Comment).where(Comment.video_id == video.id).order_by(Comment.id.asc())
    if comment_limit is not None and comment_limit > 0:
        stmt = stmt.limit(int(comment_limit))
    comments = list(db.scalars(stmt).all())

    return BlindAnnotationSheet(
        video_id=video.video_id,
        video_title=video.title,
        transcript_id=int(tx.id),
        transcript_version=int(tx.version_number),
        source_type=tx.source_type.value,
        timestamp_available=bool(tx.timestamp_available),
        segments=[
            BlindTranscriptSegment(
                segment_id=int(s.id),
                segment_index=int(s.segment_index),
                start_seconds=s.start_seconds if tx.timestamp_available else None,
                end_seconds=s.end_seconds if tx.timestamp_available else None,
                text=str(s.text),
            )
            for s in segs
        ],
        comments=[
            BlindCommentRow(
                comment_id=int(c.id),
                youtube_comment_id=str(c.youtube_comment_id),
                video_id=video.video_id,
                transcript_id=int(tx.id),
                transcript_version=int(tx.version_number),
                comment_text=str(c.original_text),
            )
            for c in comments
        ],
    )


def export_blind_sheet_files(sheet: BlindAnnotationSheet, out_dir: str | Path) -> tuple[Path, Path]:
    """Write blind transcript segments (JSON) and blank annotation CSV template to *out_dir*."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    seg_file = out_path / f"{sheet.video_id}_tx{sheet.transcript_id}_segments.json"
    csv_file = out_path / f"{sheet.video_id}_tx{sheet.transcript_id}_annotations_blank.csv"

    seg_payload = {
        "video_id": sheet.video_id,
        "video_title": sheet.video_title,
        "transcript_id": sheet.transcript_id,
        "transcript_version": sheet.transcript_version,
        "source_type": sheet.source_type,
        "timestamp_available": sheet.timestamp_available,
        "segments": [
            {
                "segment_id": s.segment_id,
                "segment_index": s.segment_index,
                "start_seconds": s.start_seconds,
                "end_seconds": s.end_seconds,
                "text": s.text,
            }
            for s in sheet.segments
        ],
    }
    seg_file.write_text(json.dumps(seg_payload, indent=2), encoding="utf-8")

    fieldnames = [
        "comment_id",
        "youtube_comment_id",
        "video_id",
        "transcript_id",
        "transcript_version",
        "comment_text",
        "category",
        "gold_relevant_segment_ids",
        "gold_primary_segment_id",
        "gold_topic_labels",
        "gold_topic_ids",
        "explicit_timestamp_seconds",
        "is_spam_or_noise",
        "is_ambiguous",
        "annotator_notes",
    ]
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for c in sheet.comments:
            writer.writerow(
                {
                    "comment_id": c.comment_id,
                    "youtube_comment_id": c.youtube_comment_id,
                    "video_id": c.video_id,
                    "transcript_id": c.transcript_id,
                    "transcript_version": c.transcript_version,
                    "comment_text": c.comment_text,
                    "category": "",
                    "gold_relevant_segment_ids": "[]",
                    "gold_primary_segment_id": "",
                    "gold_topic_labels": "[]",
                    "gold_topic_ids": "[]",
                    "explicit_timestamp_seconds": "",
                    "is_spam_or_noise": "false",
                    "is_ambiguous": "false",
                    "annotator_notes": "",
                }
            )
    return seg_file, csv_file


def validate_annotation_dataset(
    items: Sequence[AnnotationItem],
    *,
    valid_segment_ids_by_transcript: dict[int, set[int]],
    category_targets: dict[str, int] | None = None,
    strict_targets: bool = False,
) -> AnnotationValidationReport:
    """Validate filled annotation items for completeness, ID integrity, and category distribution."""
    errors: list[str] = []
    warnings: list[str] = []
    seen_pairs: set[tuple[int, int]] = set()
    valid_categories = {c.value for c in AnnotationCategory}
    cat_counts: Counter[str] = Counter()

    for idx, item in enumerate(items):
        prefix = f"item[{idx}] (comment_id={item.comment_id}, tx={item.transcript_id})"
        pair = (int(item.comment_id), int(item.transcript_id))
        if pair in seen_pairs:
            errors.append(f"{prefix}: duplicate (comment_id, transcript_id) pair.")
        seen_pairs.add(pair)

        if not item.video_id or not item.video_id.strip():
            errors.append(f"{prefix}: missing video_id.")
        if item.transcript_version < 1:
            errors.append(f"{prefix}: transcript_version must be >= 1.")

        if item.category not in valid_categories:
            errors.append(f"{prefix}: invalid category '{item.category}'.")
        else:
            cat_counts[item.category] += 1

        valid_segs = valid_segment_ids_by_transcript.get(int(item.transcript_id))
        if valid_segs is None:
            errors.append(f"{prefix}: unknown transcript_id {item.transcript_id}.")
        else:
            for sid in item.gold_relevant_segment_ids:
                if int(sid) not in valid_segs:
                    errors.append(f"{prefix}: segment_id {sid} does not belong to transcript {item.transcript_id}.")

        rel_set = {int(s) for s in item.gold_relevant_segment_ids}
        if item.gold_primary_segment_id is not None and int(item.gold_primary_segment_id) not in rel_set:
            errors.append(
                f"{prefix}: gold_primary_segment_id {item.gold_primary_segment_id} is not in gold_relevant_segment_ids."
            )

        if item.category == AnnotationCategory.MULTIPLE_RELEVANT_SEGMENTS.value and len(rel_set) < 2:
            errors.append(f"{prefix}: multiple_relevant_segments requires >= 2 gold_relevant_segment_ids.")

        if item.category == AnnotationCategory.EXPLICIT_TIMESTAMP.value and item.explicit_timestamp_seconds is None:
            errors.append(f"{prefix}: explicit_timestamp category requires explicit_timestamp_seconds.")

        if item.explicit_timestamp_seconds is not None and item.explicit_timestamp_seconds < 0.0:
            errors.append(f"{prefix}: explicit_timestamp_seconds must be >= 0.")

        if item.category in _EMPTY_GOLD_CATEGORIES and rel_set:
            warnings.append(f"{prefix}: category '{item.category}' usually has empty gold_relevant_segment_ids.")

    targets = category_targets if category_targets is not None else TARGET_CATEGORY_COUNTS
    for cat, target in targets.items():
        actual = cat_counts.get(cat, 0)
        if actual < target:
            msg = f"Category '{cat}' has {actual} items (target {target})."
            if strict_targets:
                errors.append(msg)
            else:
                warnings.append(msg)

    return AnnotationValidationReport(
        valid=len(errors) == 0,
        total_items=len(items),
        category_counts=dict(cat_counts),
        errors=errors,
        warnings=warnings,
    )


def compute_cohens_kappa(labels_a: Sequence[object], labels_b: Sequence[object]) -> float:
    """Compute intra-annotator Cohen's kappa for delayed re-annotation agreement."""
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("labels_a and labels_b must be non-empty sequences of equal length.")
    from sklearn.metrics import cohen_kappa_score

    if len(set(labels_a) | set(labels_b)) == 1:
        return 1.0
    return float(cohen_kappa_score(list(labels_a), list(labels_b)))
