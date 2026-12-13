"""Part 7B revision Step R2 tests: rule-based pre-alignment relevance gate.

Covers: gate-OFF byte-for-byte regression pin, each rule's positive/near-miss case,
guard suppression and guard-priority ordering, cache-identity implications of toggling
the flag (content hash + compatibility fingerprint), config validation cross-checks,
the rejection_reason length bound, and the dev/held-out query-level leakage guard used
by evaluation/relevance_gate_tuning.py.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.database import repository
from app.models.database_models import Base, Comment, CommentAnalysis, TranscriptSourceType
from app.services.alignment_compatibility import compute_alignment_compatibility_fingerprint
from app.services.comment_matching import AlignmentInputValidationError, AlignmentMatchingConfig
from app.services.comment_alignment_service import (
    TranscriptRelevanceIndex,
    build_transcript_relevance_index,
    compute_comment_content_hash,
    evaluate_relevance_gate,
    prepare_comment_for_alignment,
)
from app.services.youtube_service import VideoMetadata
from evaluation.relevance_gate_tuning import DEV_VIDEO_IDS, load_dev_comments_only


def _orm_comment(
    cid: int,
    original_text: str,
    processed_text: str | None = None,
    *,
    is_spam: bool | None = False,
) -> Comment:
    c = Comment(
        id=cid,
        video_id=1,
        youtube_comment_id=f"yt_{cid}",
        parent_youtube_comment_id=None,
        is_reply=False,
        original_text=original_text,
        processed_text=processed_text if processed_text is not None else original_text,
    )
    c.analysis = CommentAnalysis(comment_id=cid, is_spam=is_spam)
    return c


# ---------------------------------------------------------------------------
# Gate-OFF regression pin
# ---------------------------------------------------------------------------


def test_gate_off_reproduces_pre_r2_hash_exactly():
    payload = {
        "v": "prep-v1.0",
        "filter_spam": True,
        "original_text": "hello there",
        "processed_text": "hello there",
        "spam_status": "not_spam",
        "is_reply": False,
        "parent_youtube_comment_id": None,
    }
    expected = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()

    hash_default = compute_comment_content_hash(
        original_text="hello there",
        processed_text="hello there",
        spam_status="not_spam",
    )
    hash_explicit_off = compute_comment_content_hash(
        original_text="hello there",
        processed_text="hello there",
        spam_status="not_spam",
        relevance_gate_enabled=False,
    )
    assert hash_default == expected
    assert hash_explicit_off == expected


def test_gate_off_prepare_comment_is_unaffected_by_text_that_would_otherwise_gate():
    # "wow" would trigger near_empty if the gate were on; with the gate off the
    # existing pre-R2 pipeline must behave identically (no gate_reason, unaffected).
    c = _orm_comment(1, "wow")
    pc_default = prepare_comment_for_alignment(c, timestamp_available=False)
    pc_explicit_off = prepare_comment_for_alignment(c, timestamp_available=False, relevance_gate_enabled=False)
    assert pc_default.gate_reason is None
    assert pc_explicit_off.gate_reason is None
    assert pc_default.comment_content_hash == pc_explicit_off.comment_content_hash
    # "wow" is still caught by the pre-existing generic-noise layer, independent of the gate.
    assert pc_default.exclusion_reason == "generic_noise"


# ---------------------------------------------------------------------------
# Per-rule positive / near-miss cases (unit-level, no DB)
# ---------------------------------------------------------------------------


def test_near_empty_rule_fires_on_single_content_token():
    rule, guard = evaluate_relevance_gate("wow", has_explicit_timestamp=False, relevance_index=None)
    assert rule == "near_empty"
    assert guard is None


def test_near_empty_rule_does_not_fire_on_two_content_tokens():
    rule, guard = evaluate_relevance_gate("nice analysis", has_explicit_timestamp=False, relevance_index=None)
    assert rule is None
    assert guard is None


def test_praise_reaction_only_fires_when_all_content_tokens_are_praise_words():
    rule, guard = evaluate_relevance_gate(
        "This is amazing and wonderful", has_explicit_timestamp=False, relevance_index=None
    )
    assert rule == "praise_reaction_only"
    assert guard is None


def test_praise_reaction_only_does_not_fire_with_a_non_lexicon_content_word():
    rule, guard = evaluate_relevance_gate(
        "amazing analysis of quantum computing", has_explicit_timestamp=False, relevance_index=None
    )
    assert rule is None
    assert guard is None


def test_guest_meta_request_fires_on_bring_pattern():
    rule, guard = evaluate_relevance_gate(
        "please bring Elon Musk on the show", has_explicit_timestamp=False, relevance_index=None
    )
    assert rule == "guest_meta_request"
    assert guard is None


def test_guest_meta_request_near_miss_does_not_fire():
    rule, guard = evaluate_relevance_gate(
        "I brought my own lunch today for the trip", has_explicit_timestamp=False, relevance_index=None
    )
    assert rule is None
    assert guard is None


def test_viewer_meta_fires_on_who_is_here_pattern():
    rule, guard = evaluate_relevance_gate(
        "who is here in 2026 after the news", has_explicit_timestamp=False, relevance_index=None
    )
    assert rule == "viewer_meta"
    assert guard is None


def test_viewer_meta_near_miss_does_not_fire():
    rule, guard = evaluate_relevance_gate(
        "who are you talking about in this episode", has_explicit_timestamp=False, relevance_index=None
    )
    assert rule is None
    assert guard is None


# ---------------------------------------------------------------------------
# Guards and guard-priority ordering
# ---------------------------------------------------------------------------


def test_explicit_timestamp_guard_suppresses_before_any_rule_check():
    rule, guard = evaluate_relevance_gate("wow", has_explicit_timestamp=True, relevance_index=None)
    assert rule is None
    assert guard == "explicit_timestamp_guard"


_SEG0 = "quantum entanglement photon superposition wavefunction collapse happens here too for testing"
_SEG1 = "classical mechanics newton gravity momentum happens here too for testing"
_SEG2 = "thermodynamics entropy heat engine cycles happens here too for testing"


def _three_segment_index() -> TranscriptRelevanceIndex:
    return build_transcript_relevance_index([_SEG0, _SEG1, _SEG2])


def test_shared_rare_token_guard_suppresses_when_three_rare_tokens_shared():
    idx = _three_segment_index()
    rule, guard = evaluate_relevance_gate(
        "please bring quantum entanglement superposition expert",
        has_explicit_timestamp=False,
        relevance_index=idx,
    )
    assert rule is None
    assert guard == "shared_rare_token_guard"


def test_quote_overlap_guard_suppresses_with_verbatim_run_and_no_rare_overlap():
    idx = _three_segment_index()
    candidate = "please bring your friend because happens here too for testing is great"
    rule, guard = evaluate_relevance_gate(candidate, has_explicit_timestamp=False, relevance_index=idx)
    assert rule is None
    assert guard == "quote_overlap_guard"


def test_shared_rare_token_guard_takes_priority_over_quote_overlap_guard():
    idx = _three_segment_index()
    # Contains 5 rare tokens from _SEG1 AND the common verbatim run -- shared-rare must win.
    candidate = "please bring classical mechanics newton gravity momentum happens here too for testing"
    rule, guard = evaluate_relevance_gate(candidate, has_explicit_timestamp=False, relevance_index=idx)
    assert rule is None
    assert guard == "shared_rare_token_guard"


def test_guards_require_a_rule_to_have_fired_first():
    # Plenty of rare-token overlap, but no rule condition is met -> no gating at all.
    idx = _three_segment_index()
    rule, guard = evaluate_relevance_gate(
        "quantum entanglement photon superposition is a deep topic to explore further",
        has_explicit_timestamp=False,
        relevance_index=idx,
    )
    assert rule is None
    assert guard is None


# ---------------------------------------------------------------------------
# Step R2.1: video-metadata (title/channel_title) tokens never count as "rare"
# ---------------------------------------------------------------------------


def test_metadata_title_tokens_excluded_from_rare_tokens():
    # "zorblatt" is IDF-rare within the transcript (appears in only one of three
    # segments) but is part of this video's own title -- a host/guest name should
    # never by itself count as topical overlap evidence.
    seg0 = "zorblatt welcomes a guest to discuss quantum entanglement photon superposition today"
    seg1 = "classical mechanics newton gravity momentum happens here too for testing"
    seg2 = "thermodynamics entropy heat engine cycles happens here too for testing"

    idx_with_title = build_transcript_relevance_index(
        [seg0, seg1, seg2], video_title="The Zorblatt Show", channel_title="PodChannel"
    )
    idx_without_title = build_transcript_relevance_index([seg0, seg1, seg2])

    assert "zorblatt" not in idx_with_title.rare_tokens
    assert "zorblatt" in idx_without_title.rare_tokens


# ---------------------------------------------------------------------------
# Step R2.2: shared_rare_token_guard must only consider content tokens, never
# stopwords/function words, regardless of their IDF within a short transcript.
# ---------------------------------------------------------------------------


def test_common_function_words_are_never_in_rare_tokens():
    # Each of these words appears in only ONE of three short segments, so the raw
    # IDF bar (>=1.5) would otherwise be cleared easily -- they must still never be
    # "rare" because they are stopwords/function words, not content.
    seg0 = "it so could please bring quantum entanglement photon superposition today"
    seg1 = "classical mechanics newton gravity momentum happens here too for testing"
    seg2 = "thermodynamics entropy heat engine cycles happens here too for testing"
    idx = build_transcript_relevance_index([seg0, seg1, seg2])
    for stopword in ("it", "so", "could", "please"):
        assert stopword not in idx.rare_tokens, f"{stopword!r} should never count as rare"
    # Genuine content words from seg0 are unaffected and remain rare.
    assert "quantum" in idx.rare_tokens
    assert "entanglement" in idx.rare_tokens


def test_realistic_guest_request_comment_is_gated_despite_stray_shared_words():
    # A realistic ~20-segment transcript about a specific topic (not touching on
    # Elon Musk, Raj, or "vibrations" at all). The comment's only overlap with the
    # transcript is ordinary connective words, which must no longer rescue it.
    transcript_segments = [
        "welcome back to the show everyone glad to have you here today",
        "today we are going to talk about habit formation and discipline",
        "the first thing i want to discuss is how small habits compound over time",
        "a lot of people think motivation is the key but it is really about systems",
        "when you build a system you do not have to rely on willpower every day",
        "let's talk about the science behind dopamine and reward loops",
        "every time you complete a small task your brain releases a little dopamine",
        "that feedback loop is what keeps you coming back to the habit",
        "now i want to bring up the idea of identity based habits",
        "instead of focusing on the outcome you focus on who you want to become",
        "so if you want to be a reader you start by reading one page a day",
        "that is a much more sustainable approach than relying on big goals",
        "let's also talk about environment design for habits",
        "if you make the cue for a good habit obvious you are more likely to do it",
        "and if you make the cue for a bad habit invisible you are less likely to do it",
        "this is something that applies to diet exercise and even finances",
        "i think the biggest mistake people make is trying to change too much at once",
        "start with one tiny habit and build from there",
        "that wraps up our discussion on habits for today",
        "thank you all so much for watching and we will see you next time",
    ]
    idx = build_transcript_relevance_index(transcript_segments)
    comment = (
        "Raj please bring elon musk, im sending you lots of positive vibrations "
        "so that you could make it happen"
    )
    rule, guard = evaluate_relevance_gate(comment, has_explicit_timestamp=False, relevance_index=idx)
    assert rule == "guest_meta_request"
    assert guard is None


def test_shared_rare_token_guard_does_not_fire_on_host_name_alone():
    seg0 = "zorblatt welcomes a guest to discuss quantum entanglement photon superposition today"
    seg1 = "classical mechanics newton gravity momentum happens here too for testing"
    seg2 = "thermodynamics entropy heat engine cycles happens here too for testing"
    idx = build_transcript_relevance_index(
        [seg0, seg1, seg2], video_title="The Zorblatt Show", channel_title="PodChannel"
    )
    # Only rare-token overlap is the host's own name (appearing three times, but each
    # occurrence is excluded as a metadata token) plus two non-rare words -- not enough
    # to clear the guard, so the rule (if any) is not suppressed.
    rule, guard = evaluate_relevance_gate(
        "zorblatt zorblatt zorblatt please bring your friend on",
        has_explicit_timestamp=False,
        relevance_index=idx,
    )
    assert rule == "guest_meta_request"
    assert guard is None


# ---------------------------------------------------------------------------
# End-to-end prepare_comment_for_alignment with the gate ON
# ---------------------------------------------------------------------------


def test_prepare_comment_for_alignment_gate_on_records_gate_reason_and_exclusion():
    c = _orm_comment(1, "please bring Elon Musk on the show")
    pc = prepare_comment_for_alignment(
        c, timestamp_available=False, relevance_gate_enabled=True, relevance_index=None
    )
    assert pc.semantic_eligible is False
    assert pc.gate_reason == "guest_meta_request"
    assert pc.exclusion_reason == f"gated_non_content:{pc.gate_reason}"


def test_prepare_comment_for_alignment_gate_off_lets_same_text_through():
    c = _orm_comment(1, "please bring Elon Musk on the show")
    pc = prepare_comment_for_alignment(c, timestamp_available=False, relevance_gate_enabled=False)
    assert pc.semantic_eligible is True
    assert pc.gate_reason is None


def test_prepare_comment_for_alignment_gate_on_hash_differs_from_gate_off():
    c = _orm_comment(1, "please bring Elon Musk on the show")
    pc_off = prepare_comment_for_alignment(c, timestamp_available=False, relevance_gate_enabled=False)
    pc_on = prepare_comment_for_alignment(c, timestamp_available=False, relevance_gate_enabled=True)
    assert pc_off.comment_content_hash != pc_on.comment_content_hash


# ---------------------------------------------------------------------------
# Cache-identity: toggling the flag must never let gate-on/gate-off runs collide
# ---------------------------------------------------------------------------


def test_toggling_gate_flag_changes_content_hash_but_off_default_is_stable():
    base = dict(original_text="please bring someone cool", processed_text="please bring someone cool", spam_status="not_spam")
    hash_off_default = compute_comment_content_hash(**base)
    hash_off_explicit = compute_comment_content_hash(**base, relevance_gate_enabled=False)
    hash_on = compute_comment_content_hash(**base, relevance_gate_enabled=True)
    assert hash_off_default == hash_off_explicit
    assert hash_on != hash_off_default


def test_compatibility_fingerprint_changes_with_gate_flag_independent_of_version_bump():
    base_kwargs = dict(
        transcript_id=1,
        transcript_version=1,
        transcript_segment_fingerprint="seg_fp_1",
        timestamp_available=True,
        coverage_start_seconds=0.0,
        coverage_end_seconds=100.0,
        video_duration_seconds=120.0,
        max_timestamp_hours=24,
        timestamp_duration_tolerance_seconds=2.0,
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_model_revision="rev1",
        embedding_dimensions=384,
        embedding_max_seq_length=256,
        embedding_batch_size=32,
        embedding_force_cpu=True,
        preprocessing_version="prep-v1.0",
        filter_spam=True,
        topic_attribution_status="loaded",
        topic_attribution_fingerprint="top_fp_1",
    )
    cfg_off = AlignmentMatchingConfig()
    cfg_on = AlignmentMatchingConfig(
        alignment_relevance_gate_enabled=True, alignment_algorithm_version="align-v1.1"
    )
    fp_off = compute_alignment_compatibility_fingerprint(**base_kwargs, matching_config=cfg_off)
    fp_on = compute_alignment_compatibility_fingerprint(**base_kwargs, matching_config=cfg_on)
    assert fp_off != fp_on

    # Isolate: the gate flag alone (not the version bump) must already change the fingerprint.
    cfg_on_same_version_object = replace(
        cfg_off, alignment_relevance_gate_enabled=True, alignment_algorithm_version="align-v1.1"
    )
    fp_on_isolated = compute_alignment_compatibility_fingerprint(
        **base_kwargs, matching_config=cfg_on_same_version_object
    )
    cfg_version_bump_only = replace(cfg_off, alignment_algorithm_version="align-v1.1")
    fp_version_bump_only = compute_alignment_compatibility_fingerprint(
        **base_kwargs, matching_config=cfg_version_bump_only
    )
    assert fp_on_isolated != fp_version_bump_only


# ---------------------------------------------------------------------------
# Config validation cross-checks
# ---------------------------------------------------------------------------


def test_settings_rejects_gate_enabled_with_default_version(monkeypatch):
    monkeypatch.setenv("ALIGNMENT_RELEVANCE_GATE_ENABLED", "true")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_allows_gate_enabled_with_bumped_version(monkeypatch):
    monkeypatch.setenv("ALIGNMENT_RELEVANCE_GATE_ENABLED", "true")
    monkeypatch.setenv("ALIGNMENT_ALGORITHM_VERSION", "align-v1.1")
    s = Settings(_env_file=None)
    assert s.alignment_relevance_gate_enabled is True


def test_matching_config_rejects_gate_enabled_with_default_version():
    with pytest.raises(AlignmentInputValidationError):
        AlignmentMatchingConfig(alignment_relevance_gate_enabled=True, alignment_algorithm_version="align-v1.0")


def test_matching_config_allows_gate_enabled_with_bumped_version():
    cfg = AlignmentMatchingConfig(alignment_relevance_gate_enabled=True, alignment_algorithm_version="align-v1.1")
    assert cfg.alignment_relevance_gate_enabled is True


# ---------------------------------------------------------------------------
# rejection_reason String(64) bound
# ---------------------------------------------------------------------------


def test_longest_gated_non_content_reason_fits_in_rejection_reason_column():
    rule_names = ["near_empty", "praise_reaction_only", "guest_meta_request", "viewer_meta"]
    longest = max(f"gated_non_content:{r}" for r in rule_names)
    assert len(longest) <= 64


# ---------------------------------------------------------------------------
# Dev/held-out query-level leakage guard
# ---------------------------------------------------------------------------


def _make_db(tmp_path: Path):
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'leakage.db').as_posix()}", connect_args={"check_same_thread": False}
    )

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    return engine, SessionLocal


def test_load_dev_comments_only_never_returns_held_out_rows(tmp_path: Path):
    _, SessionLocal = _make_db(tmp_path)
    dev_video_id = DEV_VIDEO_IDS[0]
    held_out_video_id = "RmLj4B4xkfY"

    with SessionLocal() as db:
        for vid in (dev_video_id, held_out_video_id):
            from datetime import datetime, timezone

            meta = VideoMetadata(
                video_id=vid,
                title=f"Podcast {vid}",
                channel_title="PodChannel",
                channel_id=f"ch_{vid}",
                description="desc",
                published_at=datetime.now(timezone.utc),
                thumbnail_url=None,
                view_count=10,
                like_count=1,
                comment_count=1,
                comments_disabled=False,
            )
            video = repository.get_or_create_video(db, meta, f"https://www.youtube.com/watch?v={vid}")
            repository.create_transcript_with_segments(
                db,
                video,
                source_type=TranscriptSourceType.UPLOADED_TXT,
                raw_content="some transcript text",
                segments=[{"segment_index": 0, "start_seconds": None, "end_seconds": None, "text": "some transcript text"}],
                language="en",
                timestamp_available=False,
            )
            c = Comment(
                video_id=video.id,
                youtube_comment_id=f"ytc_{vid}",
                parent_youtube_comment_id=None,
                is_reply=False,
                original_text=f"a comment on {vid}",
                processed_text=f"a comment on {vid}",
            )
            db.add(c)
        db.commit()

        held_out_video = repository.get_video_by_video_id(db, held_out_video_id)
        rows = load_dev_comments_only(db, [dev_video_id])

    assert len(rows) == 1
    assert rows[0].video_id != held_out_video.id
    assert all(r.video_id != held_out_video.id for r in rows)
