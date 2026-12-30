"""Two things the in-memory SQLite tests cannot show on their own.

1. Column widths and allowed-value lists for every field the spam check now
   writes a new value into. SQLite is lax about VARCHAR length -- it stores an
   over-long string happily -- so a value that would be truncated or rejected by
   PostgreSQL has to be checked against the *declared* lengths instead.
2. That the pipeline's database session holds no open transaction while the
   spam AI call is in flight, so a slow provider cannot pin a connection.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from sqlalchemy import String, select

from app.database.alignment_repository import (
    _VALID_SPAM_STATUSES,
    get_comment_alignment_decisions_with_matches,
    get_comment_alignment_run,
    reconstruct_alignment_result,
    save_comment_alignment_result,
)
from app.models.database_models import (
    OTHER_LANGUAGE_MARKER,
    CommentAlignmentDecision,
    CommentAnalysis,
)
from app.services import spam_rules
from app.services.comment_alignment_service import (
    PERSISTED_SPAM_STATUSES,
    compute_comment_content_hash,
    hash_spam_status,
)
from app.services.alignment_compatibility import (
    compute_source_comment_snapshot_fingerprint,
)

# The persistence fixtures already build a complete, valid alignment run.
from tests.test_alignment_persistence import (
    PREPROCESSING_VERSION,
    _build_rich_alignment_bundle,
    _seed_video_fixture,
    _sqlite_session_factory,
)


def declared_length(column) -> int | None:
    return column.type.length if isinstance(column.type, String) else None


# ---------------------------------------------------------------------------
# 1. Column widths and allowed values
# ---------------------------------------------------------------------------

#: Every column the spam check can now write a new value into, with the longest
#: value it can ever receive from this code.
WRITE_SITES = [
    (
        "comment_analyses.spam_model_version",
        CommentAnalysis.__table__.c.spam_model_version,
        [spam_rules.SPAM_DECISION_VERSION, spam_rules.SPAM_DECISION_VERSION_DEGRADED],
    ),
    (
        "comment_analyses.sentiment_model_version",
        CommentAnalysis.__table__.c.sentiment_model_version,
        [OTHER_LANGUAGE_MARKER, "roberta"],
    ),
    (
        "comment_alignment_decisions.spam_status",
        CommentAlignmentDecision.__table__.c.spam_status,
        sorted(PERSISTED_SPAM_STATUSES),
    ),
    (
        "comment_alignment_decisions.rejection_reason",
        CommentAlignmentDecision.__table__.c.rejection_reason,
        ["other_language", "confirmed_spam", "excluded"],
    ),
]


@pytest.mark.parametrize("name,column,values", WRITE_SITES, ids=[w[0] for w in WRITE_SITES])
def test_every_written_value_fits_the_declared_column_length(name, column, values):
    limit = declared_length(column)
    assert limit is not None, f"{name} is not a length-bounded String column"
    for value in values:
        assert len(value) <= limit, (
            f"{name} is VARCHAR({limit}) but would receive {len(value)} characters: {value!r}. "
            "PostgreSQL would reject this even though SQLite accepts it."
        )


def test_spam_status_values_are_all_accepted_by_validator_and_check_constraint():
    """The three gates on spam_status must agree with what the code writes."""
    check = next(
        c
        for c in CommentAlignmentDecision.__table__.constraints
        if getattr(c, "name", None) == "ck_align_decision_spam_status"
    )
    constraint_sql = str(check.sqltext)

    # The Python validator in alignment_repository and the DB CHECK must match.
    assert _VALID_SPAM_STATUSES == set(PERSISTED_SPAM_STATUSES)
    for value in PERSISTED_SPAM_STATUSES:
        assert f"'{value}'" in constraint_sql, f"{value!r} is not in {constraint_sql}"

    # Guard the actual bug: "other_language" must never reach this column.
    assert "other_language" not in constraint_sql
    assert OTHER_LANGUAGE_MARKER not in _VALID_SPAM_STATUSES


def test_the_other_language_hash_status_is_never_written_to_a_column():
    """It is a hash input only, so it is free to be longer than the column."""
    hashed = hash_spam_status("not_spam", other_language=True)

    assert hashed == "not_spam+other_language"
    assert hashed not in PERSISTED_SPAM_STATUSES
    assert hashed not in _VALID_SPAM_STATUSES
    assert len(hashed) > declared_length(CommentAlignmentDecision.__table__.c.spam_status)
    # A comment that is not in another language keeps the plain, storable value.
    for value in sorted(PERSISTED_SPAM_STATUSES):
        assert hash_spam_status(value, other_language=False) == value
    # Only not_spam carries the suffix: spam and unknown are decided earlier.
    assert hash_spam_status("spam", other_language=True) == "spam"
    assert hash_spam_status("unknown", other_language=True) == "unknown"


def test_an_other_language_comment_hashes_differently_from_a_normal_one():
    """Otherwise a comment that stopped being other-language would be served its
    stale excluded decision out of the cache."""
    assert hash_spam_status("not_spam", other_language=True) != hash_spam_status(
        "not_spam", other_language=False
    )


# ---------------------------------------------------------------------------
# 1b. A real alignment containing an other-language comment round-trips
# ---------------------------------------------------------------------------


def test_an_alignment_with_an_other_language_comment_saves_and_reloads(tmp_path: Path):
    db_path = tmp_path / "other_language_alignment.db"
    engine, Session = _sqlite_session_factory(db_path)
    try:
        with Session() as db:
            video, transcript, segs, comments, topic, topic_fp = _seed_video_fixture(db)
            bundle = _build_rich_alignment_bundle(
                transcript, segs, comments, topic=topic, topic_map_fp=topic_fp
            )

        # Make the third comment genuinely other-language in the database, then
        # rebuild its hash, the source fingerprint and its item to match what the
        # spam check now produces: a storable spam_status, with the language
        # carried by the rejection reason. This exercises the staleness check,
        # which compares the stored column and the hash separately.
        target_id = comments[2].id
        with Session() as db:
            row = db.query(CommentAnalysis).filter_by(comment_id=target_id).one()
            row.is_spam = False
            row.sentiment_label = None
            row.sentiment_model_version = OTHER_LANGUAGE_MARKER
            db.commit()

        new_hash = compute_comment_content_hash(
            original_text=comments[2].original_text,
            processed_text=comments[2].processed_text,
            spam_status=hash_spam_status("not_spam", other_language=True),
            is_reply=bool(comments[2].is_reply),
            parent_youtube_comment_id=comments[2].parent_youtube_comment_id,
            preprocessing_version=PREPROCESSING_VERSION,
            filter_spam=True,
        )
        hashes = [(cid, new_hash if cid == target_id else h) for cid, h in bundle["hashes"]]
        src_fp = compute_source_comment_snapshot_fingerprint(hashes)

        result = bundle["result"]
        items = list(result.items)
        items[2] = replace(
            items[2],
            comment_content_hash=new_hash,
            spam_status="not_spam",
            is_matched=False,
            outcome_status="excluded",
            primary_match=None,
            accepted_matches=[],
            diagnostic_candidates=[],
            rejection_reason="other_language",
            ambiguity_status=None,
            semantic_evaluated=False,
        )
        result = replace(
            result,
            items=items,
            eligible_comments=1,
            unmatched_comments=0,
            excluded_comments=2,
        )

        persisted = save_comment_alignment_result(
            result,
            transcript_segment_fingerprint=bundle["seg_fp"],
            source_comment_snapshot_fingerprint=src_fp,
            alignment_compatibility_fingerprint=bundle["compat_fp"],
            preprocessing_version=PREPROCESSING_VERSION,
            embedding_dimensions=384,
            video_duration_seconds=600.0,
            session_factory=Session,
        )

        with Session() as db:
            run = get_comment_alignment_run(db, persisted.run_id)
            decisions = get_comment_alignment_decisions_with_matches(db, persisted.run_id)
            reloaded = reconstruct_alignment_result(run, decisions, db=db)

        other = next(i for i in reloaded.items if i.rejection_reason == "other_language")
        assert other.spam_status == "not_spam"
        assert other.outcome_status == "excluded"
        assert other.is_matched is False
        assert other.accepted_matches == []
        # Counted as excluded, never as spam: the spam item is the other one.
        assert reloaded.excluded_comments == 2
        assert {i.spam_status for i in reloaded.items} == {"not_spam", "spam"}
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 2. No open transaction during the AI call
# ---------------------------------------------------------------------------


def test_the_pipeline_session_holds_no_transaction_during_the_spam_ai_call(db_session):
    """A slow or hanging provider must not pin a database connection.

    The AI call is the one step in the pipeline that waits on a third party, and
    the deployed database is a remote Supabase instance with a connection limit.
    """
    from tests.test_spam_check import PS5_COMMENT, StubLLM, make_comment, run_pipeline

    observed: list[dict] = []

    class ObservingLLM(StubLLM):
        def review_spam_batch(self, items):
            observed.append(
                {
                    "in_transaction": db_session.in_transaction(),
                    "pending_new": len(db_session.new),
                    "pending_dirty": len(db_session.dirty),
                    "pending_deleted": len(db_session.deleted),
                }
            )
            return super().review_spam_batch(items)

    result = run_pipeline(
        db_session,
        [make_comment("1", PS5_COMMENT)],
        spam_texts=[PS5_COMMENT],
        llm=ObservingLLM(verdicts={PS5_COMMENT: "normal"}),
    )

    assert observed, "the AI call never ran, so nothing was proved"

    # The probe is only meaningful if it can report True: SQLAlchemy opens a
    # transaction on any statement, including a plain SELECT, and closes it on
    # commit. Without this guard the assertion below could pass vacuously.
    db_session.execute(select(CommentAnalysis))
    assert db_session.in_transaction() is True
    db_session.commit()

    state = observed[0]
    assert state["in_transaction"] is False, (
        "the pipeline session had an open transaction while waiting on the AI; "
        "a slow provider would hold a database connection for the whole call"
    )
    assert state["pending_new"] == 0
    assert state["pending_dirty"] == 0
    assert state["pending_deleted"] == 0
    # The analysis still finished and the comment was kept.
    assert result.spam_count == 0
