"""Phase 4 Stage 2 tests: Comment preparation, timestamp parsing, hashing, and embedding prep."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.database import repository
from app.models.database_models import (
    Base,
    Comment,
    CommentAnalysis,
    CommentTranscriptMatch,
    TranscriptSourceType,
)
from app.services.comment_alignment_service import (
    CommentAlignmentService,
    compute_comment_content_hash,
    load_video_comments_for_alignment,
    parse_comment_timestamps,
    prepare_comment_embeddings,
    prepare_comment_for_alignment,
    prepare_transcript_embeddings_for_alignment,
)
from app.services.embedding_service import EmbeddingService, get_shared_embedding_service
from app.services.topic_service import preprocess_segment_for_nlp
from app.services.youtube_service import CollectedComment, VideoMetadata


def _make_db(tmp_path: Path, name: str = "stage2_align.db"):
    engine = create_engine(
        f"sqlite:///{(tmp_path / name).as_posix()}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    return engine, SessionLocal


class _FakeEncodedBatch(dict):
    def to(self, _device):
        return self


class _FakeMiniLMModel:
    def __init__(
        self,
        hidden_size: int = 384,
        *,
        fail_on_call: int | None = None,
        produce_nan: bool = False,
        produce_zero: bool = False,
        bad_shape: bool = False,
    ) -> None:
        self.config = SimpleNamespace(hidden_size=hidden_size, _commit_hash=None)
        self._hidden_size = hidden_size
        self._fail_on_call = fail_on_call
        self._produce_nan = produce_nan
        self._produce_zero = produce_zero
        self._bad_shape = bad_shape
        self.calls = 0

    def to(self, _device):
        return self

    def eval(self):
        return self

    def __call__(self, input_ids=None, attention_mask=None, **_kwargs):
        self.calls += 1
        if self._fail_on_call is not None and self.calls == self._fail_on_call:
            raise RuntimeError("Simulated MiniLM inference error")
        bsz, seq_len = input_ids.shape
        dim = self._hidden_size - 1 if self._bad_shape else self._hidden_size
        hidden = torch.zeros((bsz, seq_len, dim), dtype=torch.float32)
        if not self._produce_zero:
            for i in range(bsz):
                seed = float((int(input_ids[i, 0].item()) % 29) + 1)
                for j in range(dim):
                    hidden[i, :, j] = seed + 0.01 * ((j + i) % 17)
        if self._produce_nan:
            hidden[0, 0, 0] = float("nan")
        return SimpleNamespace(last_hidden_state=hidden)


class _FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(
        self,
        texts: list[str],
        *,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    ):
        self.calls.append({"texts": list(texts), "count": len(texts), "max_length": max_length})
        seq_len = 6
        ids = torch.zeros((len(texts), seq_len), dtype=torch.long)
        mask = torch.zeros((len(texts), seq_len), dtype=torch.long)
        for i, txt in enumerate(texts):
            words = txt.split() or ["x"]
            n_tok = min(seq_len, max(1, len(words)))
            for t in range(n_tok):
                ids[i, t] = (sum(ord(ch) for ch in txt) + (t * 7)) % 200 + 1
                mask[i, t] = 1
        return _FakeEncodedBatch({"input_ids": ids, "attention_mask": mask})


def _make_fake_embedding_service(
    *,
    batch_size: int = 32,
    revision: str = "a" * 40,
    model_obj: _FakeMiniLMModel | None = None,
    counter: dict | None = None,
) -> tuple[EmbeddingService, _FakeTokenizer, _FakeMiniLMModel]:
    tok = _FakeTokenizer()
    mdl = model_obj or _FakeMiniLMModel(hidden_size=384)

    def _loader():
        if counter is not None:
            counter["loads"] = counter.get("loads", 0) + 1
        return tok, mdl, revision

    svc = EmbeddingService(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_revision=revision,
        expected_dim=384,
        max_seq_length=256,
        batch_size=batch_size,
        force_cpu=True,
        loader_override=_loader,
    )
    return svc, tok, mdl


def _seed_video_comments_and_transcript(
    db,
    *,
    vid: str = "aln11111111",
    segments: list[tuple[float | None, float | None, str]] | None = None,
    timestamp_available: bool = True,
    comment_specs: list[dict] | None = None,
):
    meta = VideoMetadata(
        video_id=vid,
        title=f"Podcast {vid}",
        channel_title="PodChannel",
        channel_id=f"ch_{vid}",
        description="desc",
        published_at=datetime.now(timezone.utc),
        thumbnail_url=None,
        view_count=500,
        like_count=50,
        comment_count=len(comment_specs or []),
        comments_disabled=False,
    )
    video = repository.get_or_create_video(db, meta, f"https://www.youtube.com/watch?v={vid}")

    segs = segments or [
        (0.0, 25.0, "Intro discussing AI safety and retrieval augmented generation."),
        (26.0, 55.0, "Deep dive into SQL indexing and distributed consensus."),
    ]
    transcript, seg_rows = repository.create_transcript_with_segments(
        db,
        video,
        source_type=(
            TranscriptSourceType.UPLOADED_SRT
            if timestamp_available
            else TranscriptSourceType.UPLOADED_TXT
        ),
        raw_content="\n".join(s[2] for s in segs),
        segments=[
            {
                "segment_index": idx,
                "start_seconds": s[0] if timestamp_available else None,
                "end_seconds": s[1] if timestamp_available else None,
                "text": s[2],
            }
            for idx, s in enumerate(segs)
        ],
        language="en",
        timestamp_available=timestamp_available,
    )

    comment_rows: list[Comment] = []
    for idx, spec in enumerate(comment_specs or []):
        c = Comment(
            video_id=video.id,
            youtube_comment_id=spec.get("yt_id", f"ytc_{vid}_{idx}"),
            parent_youtube_comment_id=spec.get("parent_id"),
            is_reply=bool(spec.get("is_reply", False)),
            author_display_name=spec.get("author", f"user_{idx}"),
            author_channel_id=f"uch_{idx}",
            original_text=spec["original_text"],
            processed_text=spec.get("processed_text", spec["original_text"]),
            like_count=spec.get("like_count", idx),
        )
        db.add(c)
        db.flush()
        if "is_spam" in spec or spec.get("with_analysis"):
            ca = CommentAnalysis(
                comment_id=c.id,
                is_spam=spec.get("is_spam"),
                spam_confidence=spec.get("spam_confidence"),
                spam_model_version="bert-tiny" if spec.get("is_spam") is not None else None,
                sentiment_label=spec.get("sentiment"),
                sentiment_confidence=0.9 if spec.get("sentiment") else None,
                sentiment_model_version="roberta" if spec.get("sentiment") else None,
            )
            db.add(ca)
        comment_rows.append(c)

    db.commit()
    return video, transcript, seg_rows, comment_rows


def _orm_comment(
    cid: int,
    original_text: str,
    processed_text: str | None = None,
    *,
    is_spam: bool | None = False,
    with_analysis: bool = True,
    is_reply: bool = False,
    parent_id: str | None = None,
) -> Comment:
    c = Comment(
        id=cid,
        video_id=1,
        youtube_comment_id=f"yt_{cid}",
        parent_youtube_comment_id=parent_id,
        is_reply=is_reply,
        original_text=original_text,
        processed_text=processed_text if processed_text is not None else "",
    )
    if with_analysis:
        c.analysis = CommentAnalysis(comment_id=cid, is_spam=is_spam)
    return c


# ---------------------------------------------------------------------------
# Stage 2 Configuration Tests
# ---------------------------------------------------------------------------


def test_stage2_alignment_configuration_defaults_overrides_and_validation(monkeypatch):
    s = Settings(_env_file=None)
    assert s.alignment_preprocessing_version == "prep-v1.0"
    assert s.alignment_filter_spam is True
    assert s.alignment_max_timestamp_hours == 24
    assert s.alignment_timestamp_duration_tolerance_seconds == pytest.approx(2.0)
    # Parent-reply augmentation remains deferred; Stage 3 matching defaults are validated separately
    assert not hasattr(s, "alignment_include_parent_reply_context")
    assert s.alignment_algorithm_version == "align-v1.0"
    assert s.alignment_min_similarity == pytest.approx(0.38)

    monkeypatch.setenv("ALIGNMENT_PREPROCESSING_VERSION", "prep-v1.1")
    monkeypatch.setenv("ALIGNMENT_FILTER_SPAM", "false")
    monkeypatch.setenv("ALIGNMENT_MAX_TIMESTAMP_HOURS", "12")
    monkeypatch.setenv("ALIGNMENT_TIMESTAMP_DURATION_TOLERANCE_SECONDS", "5.5")
    s_ov = Settings(_env_file=None)
    assert s_ov.alignment_preprocessing_version == "prep-v1.1"
    assert s_ov.alignment_filter_spam is False
    assert s_ov.alignment_max_timestamp_hours == 12
    assert s_ov.alignment_timestamp_duration_tolerance_seconds == pytest.approx(5.5)

    monkeypatch.setenv("ALIGNMENT_PREPROCESSING_VERSION", "   ")
    with pytest.raises(ValueError, match="alignment_preprocessing_version"):
        Settings(_env_file=None)

    monkeypatch.setenv("ALIGNMENT_PREPROCESSING_VERSION", "prep-v1.0")
    monkeypatch.setenv("ALIGNMENT_MAX_TIMESTAMP_HOURS", "0")
    with pytest.raises(ValueError, match="alignment_max_timestamp_hours"):
        Settings(_env_file=None)

    monkeypatch.setenv("ALIGNMENT_MAX_TIMESTAMP_HOURS", "24")
    monkeypatch.setenv("ALIGNMENT_TIMESTAMP_DURATION_TOLERANCE_SECONDS", "-1")
    with pytest.raises(ValueError, match="alignment_timestamp_duration_tolerance_seconds"):
        Settings(_env_file=None)


# ---------------------------------------------------------------------------
# Comment Preprocessing Scenarios (1 - 18)
# ---------------------------------------------------------------------------


def test_comment_preprocessing_eligibility_spam_short_terms_negation_and_metadata():
    # 1. Empty original & processed
    res_empty = prepare_comment_for_alignment(_orm_comment(1, "   ", "   "))
    assert not res_empty.semantic_eligible and not res_empty.timestamp_eligible
    assert res_empty.exclusion_reason == "empty"

    # 2. Missing/empty processed fallback cleans original_text without mutating ORM object
    c_fallback = _orm_comment(2, "Check AI &amp; ML   points!", processed_text="")
    res_fb = prepare_comment_for_alignment(c_fallback)
    assert res_fb.semantic_eligible is True
    assert res_fb.semantic_text == "Check AI & ML points!"
    assert c_fallback.processed_text == ""

    # 3. Whitespace & URL-only
    res_url = prepare_comment_for_alignment(
        _orm_comment(3, "https://spam.example.com/deal", "   ")
    )
    assert res_url.semantic_eligible is False
    assert res_url.exclusion_reason == "url_only"

    # 4. Mention-only vs mention + substantive text
    res_mention_only = prepare_comment_for_alignment(
        _orm_comment(4, "@HostName @Guest99", "@HostName @Guest99")
    )
    assert res_mention_only.semantic_eligible is False
    assert res_mention_only.exclusion_reason == "mention_only"

    res_mention_real = prepare_comment_for_alignment(
        _orm_comment(5, "@HostName What did you mean about RAG latency?", "@HostName What did you mean about RAG latency?")
    )
    assert res_mention_real.semantic_eligible is True
    assert res_mention_real.semantic_text == "What did you mean about RAG latency?"

    # 5. Emoji-only & punctuation-only
    res_emoji = prepare_comment_for_alignment(_orm_comment(6, "🔥🔥👏", "🔥🔥👏"))
    assert not res_emoji.semantic_eligible and res_emoji.exclusion_reason == "emoji_or_punctuation_only"
    res_punct = prepare_comment_for_alignment(_orm_comment(7, "??? !!! ...", "??? !!! ..."))
    assert not res_punct.semantic_eligible and res_punct.exclusion_reason == "emoji_or_punctuation_only"

    # 6. Confirmed spam excluded BEFORE timestamp eligibility (even with valid timestamp!)
    res_spam = prepare_comment_for_alignment(
        _orm_comment(8, "12:34 Check my crypto giveaway link!", is_spam=True),
        transcript_coverage_start=0.0,
        transcript_coverage_end=2000.0,
    )
    assert res_spam.spam_status == "spam"
    assert res_spam.semantic_eligible is False
    assert res_spam.timestamp_eligible is False
    assert res_spam.exclusion_reason == "confirmed_spam"

    # 7. Unknown spam classification preserved distinctly and stays eligible if valid
    res_unk_none = prepare_comment_for_alignment(
        _orm_comment(9, "12:34 Great breakdown of transformer memory.", with_analysis=False),
        transcript_coverage_start=0.0,
        transcript_coverage_end=2000.0,
    )
    assert res_unk_none.spam_status == "unknown"
    assert res_unk_none.semantic_eligible is True
    assert res_unk_none.timestamp_eligible is True
    res_unk_null = prepare_comment_for_alignment(
        _orm_comment(10, "Is distributed consensus slow?", is_spam=None, with_analysis=True)
    )
    assert res_unk_null.spam_status == "unknown"
    assert res_unk_null.semantic_eligible is True

    # 8. Generic praise & "First comment" rejected cleanly
    for gid, txt in enumerate(
        ["Great podcast!", "Amazing video", "First comment", "First!", "Thanks for sharing!", "Hello from Brazil"],
        start=20,
    ):
        g_res = prepare_comment_for_alignment(_orm_comment(gid, txt, txt))
        assert g_res.is_generic is True
        assert g_res.semantic_eligible is False
        assert g_res.exclusion_reason == "generic_noise"

    # 9. Meaningful short acronyms NEVER blanket-rejected under <4 chars rule
    for tid, acronym in enumerate(["AI", "ML", "API", "RAG", "SQL", "AWS", "AI?"], start=40):
        t_res = prepare_comment_for_alignment(_orm_comment(tid, acronym, acronym))
        assert t_res.is_generic is False
        assert t_res.semantic_eligible is True
        assert t_res.semantic_text == acronym

    # 10. Negation, questions, quotes, multilingual & generic-phrase + substantive content preserved
    complex_cases = [
        'Why did he say "attention is all you need" is not always true?',
        "I cannot accept that conclusion — never skip SQL explain plans.",
        "I disagree with his explanation of AI",
        "Great podcast! Why did they skip the RAG latency comparison?",
        "Excelente explicación sobre aprendizaje automático y latencia.",
        "素晴らしいポッドキャストでした。",
    ]
    for cid, txt in enumerate(complex_cases, start=60):
        c_res = prepare_comment_for_alignment(_orm_comment(cid, txt, txt))
        assert c_res.is_generic is False
        assert c_res.semantic_eligible is True
        assert c_res.semantic_text == txt

    # 11. Parent-reply metadata preserved without parent text injection; deictic reply marked generic
    reply_deictic = prepare_comment_for_alignment(
        _orm_comment(80, "I agree", "I agree", is_reply=True, parent_id="yt_parent_1")
    )
    assert reply_deictic.is_reply is True
    assert reply_deictic.parent_youtube_comment_id == "yt_parent_1"
    assert reply_deictic.semantic_eligible is False
    assert reply_deictic.is_generic is True

    reply_substantive = prepare_comment_for_alignment(
        _orm_comment(
            81,
            "@other_user Their explanation of vector quantization made complete sense.",
            "@other_user Their explanation of vector quantization made complete sense.",
            is_reply=True,
            parent_id="yt_parent_1",
        )
    )
    assert reply_substantive.is_reply is True
    assert reply_substantive.parent_youtube_comment_id == "yt_parent_1"
    assert reply_substantive.semantic_eligible is True
    assert "Their explanation of vector quantization made complete sense." == reply_substantive.semantic_text


# ---------------------------------------------------------------------------
# Timestamp Parser & Duration / Coverage Scenarios (19 - 35)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected_sec"),
    [
        ("00:00", 0.0),
        ("12:34", 754.0),
        ("90:15", 5415.0),
        ("120:30", 7230.0),
        ("1:02:15", 3735.0),
        ("2:00:00", 7200.0),
    ],
)
def test_timestamp_parser_valid_formats(raw: str, expected_sec: float):
    refs = parse_comment_timestamps(
        f"Check {raw} for the main argument!",
        timestamp_available=True,
        video_duration_seconds=10800.0,
        transcript_coverage_start=0.0,
        transcript_coverage_end=10800.0,
    )
    assert len(refs) == 1
    assert refs[0].raw_text == raw
    assert refs[0].seconds == pytest.approx(expected_sec)
    assert refs[0].syntax_valid is True
    assert refs[0].duration_valid is True
    assert refs[0].within_transcript_coverage is True
    assert refs[0].usable_for_alignment is True


def test_timestamp_parser_invalid_ambiguous_urls_duplicates_and_coverage_cases():
    # Invalid components & never slicing substrings from 4-part or identifier strings
    for bad_txt, exp_reason in [
        ("At 12:99", "invalid_seconds"),
        ("At 1:02:99", "invalid_seconds"),
        ("At 1:75:20", "invalid_minutes"),
        ("At -12:34", "negative_timestamp"),
        ("Broken 1:02:03:04", "too_many_components"),
        ("Broken 1:2:3:4:5", "too_many_components"),
        ("Short 1:5", "malformed_seconds"),
        ("Too big 99:00:00", "exceeds_max_timestamp_hours"),
    ]:
        refs = parse_comment_timestamps(bad_txt, transcript_coverage_start=0.0, transcript_coverage_end=5000.0)
        assert len(refs) == 1, f"Expected single token inspection for {bad_txt}"
        assert refs[0].syntax_valid is False
        assert refs[0].usable_for_alignment is False
        assert refs[0].rejection_reason == exp_reason

    # Embedded inside identifier or URL -> zero matches
    assert parse_comment_timestamps("id_12:34foo version v1:02:03 code 12:34.5") == []

    # YouTube comment formatting with trailing colon+space ("12:34: ...") still parses cleanly
    colon_refs = parse_comment_timestamps(
        "12:34: Great discussion on retrieval", transcript_coverage_start=0.0, transcript_coverage_end=5000.0
    )
    assert len(colon_refs) == 1 and colon_refs[0].seconds == pytest.approx(754.0)
    assert parse_comment_timestamps("Watch https://youtu.be/abc?t=12:34 or https://x.test/12:34") == []

    # Timestamp range with dash ("01:00-02:30") parses both positively
    range_refs = parse_comment_timestamps(
        "Debate segment 01:00-02:30", transcript_coverage_start=0.0, transcript_coverage_end=500.0
    )
    assert [r.seconds for r in range_refs] == [60.0, 150.0]

    # Multiple + deduplicated timestamps preserving order & stripping duplicates cleanly
    c_multi = _orm_comment(101, "Compare 05:10, 12:34, and 5:10 on consensus!")
    p_multi = prepare_comment_for_alignment(
        c_multi, transcript_coverage_start=0.0, transcript_coverage_end=2000.0
    )
    assert [r.seconds for r in p_multi.usable_timestamps] == [310.0, 754.0]
    assert "05:10" not in p_multi.semantic_text and "5:10" not in p_multi.semantic_text
    assert "consensus" in p_multi.semantic_text

    # Clock times & score/ratio contexts marked ambiguous cleanly; story phrasing stays valid
    clock_refs = parse_comment_timestamps(
        "I woke up at 12:30 PM yesterday", transcript_coverage_start=0.0, transcript_coverage_end=5000.0
    )
    assert len(clock_refs) == 1
    assert clock_refs[0].context_ambiguous is True
    assert clock_refs[0].usable_for_alignment is False
    assert clock_refs[0].rejection_reason == "clock_time_context"

    score_refs = parse_comment_timestamps(
        "Final score 24:17 in OT, ratio 16:10", transcript_coverage_start=0.0, transcript_coverage_end=5000.0
    )
    assert len(score_refs) == 2
    assert all(r.context_ambiguous and not r.usable_for_alignment for r in score_refs)
    assert all(r.rejection_reason == "score_or_ratio_context" for r in score_refs)

    story_refs = parse_comment_timestamps(
        "When he lost the debate at 12:34 it changed everything",
        transcript_coverage_start=0.0,
        transcript_coverage_end=5000.0,
    )
    assert len(story_refs) == 1 and story_refs[0].usable_for_alignment is True

    # Duration & coverage states:
    # A) Outside known video duration
    out_vid = parse_comment_timestamps(
        "45:00", video_duration_seconds=1800.0, transcript_coverage_start=0.0, transcript_coverage_end=1800.0
    )
    assert out_vid[0].duration_valid is False
    assert out_vid[0].duration_status == "outside_video_duration"
    assert not out_vid[0].usable_for_alignment

    # B) Inside video duration (3600s), outside partial transcript coverage (1800s)
    out_cov = parse_comment_timestamps(
        "45:00", video_duration_seconds=3600.0, transcript_coverage_start=0.0, transcript_coverage_end=1800.0
    )
    assert out_cov[0].duration_valid is True
    assert out_cov[0].within_transcript_coverage is False
    assert out_cov[0].duration_status == "outside_transcript_coverage"
    assert not out_cov[0].usable_for_alignment

    # C) Unknown video duration falls back honestly to transcript coverage
    unk_in = parse_comment_timestamps(
        "12:34", video_duration_seconds=None, transcript_coverage_start=0.0, transcript_coverage_end=2000.0
    )
    assert unk_in[0].duration_valid is None
    assert unk_in[0].within_transcript_coverage is True
    assert unk_in[0].duration_status == "within_transcript_coverage_duration_unknown"
    assert unk_in[0].usable_for_alignment is True

    unk_out = parse_comment_timestamps(
        "45:00", video_duration_seconds=None, transcript_coverage_start=0.0, transcript_coverage_end=2000.0
    )
    assert unk_out[0].duration_valid is None
    assert unk_out[0].within_transcript_coverage is False
    assert unk_out[0].duration_status == "outside_transcript_coverage"
    assert unk_out[0].usable_for_alignment is False

    # Untimestamped TXT transcript preserves diagnostic candidate but NEVER usable for alignment
    p_txt_ts_only = prepare_comment_for_alignment(
        _orm_comment(102, "12:34"),
        timestamp_available=False,
    )
    assert len(p_txt_ts_only.parsed_timestamps) == 1
    assert p_txt_ts_only.parsed_timestamps[0].syntax_valid is True
    assert p_txt_ts_only.parsed_timestamps[0].duration_status == "untimestamped_transcript"
    assert p_txt_ts_only.usable_timestamps == []
    assert p_txt_ts_only.timestamp_eligible is False
    assert p_txt_ts_only.semantic_eligible is False

    # Untimestamped TXT + substantive prose -> semantic stays eligible!
    p_txt_prose = prepare_comment_for_alignment(
        _orm_comment(103, "12:34 Great explanation of distributed raft quorums!"),
        timestamp_available=False,
    )
    assert p_txt_prose.timestamp_eligible is False
    assert p_txt_prose.semantic_eligible is True
    assert "Great explanation of distributed raft quorums!" == p_txt_prose.semantic_text

    # Timestamp-only comment on timed transcript -> positionally eligible, NO semantic encoding
    for cid, txt in [(104, "12:34"), (105, "12:34 😂")]:
        p_to = prepare_comment_for_alignment(
            _orm_comment(cid, txt),
            timestamp_available=True,
            transcript_coverage_start=0.0,
            transcript_coverage_end=2000.0,
        )
        assert p_to.timestamp_eligible is True
        assert p_to.semantic_eligible is False
        assert p_to.semantic_text == ""
        assert p_to.exclusion_reason is None


# ---------------------------------------------------------------------------
# Deterministic Comment Content Hashing (36 - 40)
# ---------------------------------------------------------------------------


def test_deterministic_comment_content_hash():
    base_args = dict(
        original_text="Hello AI",
        processed_text="Hello AI",
        spam_status="not_spam",
        is_reply=False,
        parent_youtube_comment_id=None,
        preprocessing_version="prep-v1.0",
        filter_spam=True,
    )
    h1 = compute_comment_content_hash(**base_args)
    h2 = compute_comment_content_hash(**base_args)
    assert h1 == h2 and len(h1) == 64

    # Edited comment invalidates hash
    h_edit = compute_comment_content_hash(**{**base_args, "original_text": "Hello ML"})
    assert h_edit != h1

    # Spam status change ("unknown" vs "not_spam" vs "spam") invalidates hash
    h_unk = compute_comment_content_hash(**{**base_args, "spam_status": "unknown"})
    h_spam = compute_comment_content_hash(**{**base_args, "spam_status": "spam"})
    assert len({h1, h_unk, h_spam}) == 3

    # None vs "" preserved unambiguously & delimiter collisions prevented via JSON
    h_none = compute_comment_content_hash(**{**base_args, "processed_text": None})
    h_blank = compute_comment_content_hash(**{**base_args, "processed_text": ""})
    assert h_none != h_blank

    h_sep1 = compute_comment_content_hash(
        **{**base_args, "original_text": "a|b", "processed_text": "c"}
    )
    h_sep2 = compute_comment_content_hash(
        **{**base_args, "original_text": "a", "processed_text": "b|c"}
    )
    assert h_sep1 != h_sep2

    # Preprocessing version changes hash; transcript duration does NOT
    h_ver = compute_comment_content_hash(**{**base_args, "preprocessing_version": "prep-v1.1"})
    assert h_ver != h1

    p_dur_a = prepare_comment_for_alignment(
        _orm_comment(50, "AI podcast notes", "AI podcast notes"),
        video_duration_seconds=600.0,
    )
    p_dur_b = prepare_comment_for_alignment(
        _orm_comment(50, "AI podcast notes", "AI podcast notes"),
        video_duration_seconds=3600.0,
    )
    assert p_dur_a.comment_content_hash == p_dur_b.comment_content_hash


# ---------------------------------------------------------------------------
# Comment & Transcript Embedding Preparation Scenarios (41 - 59)
# ---------------------------------------------------------------------------


def test_comment_embedding_preparation_mapping_batching_empty_and_failures():
    counts: dict = {}
    emb_svc, tok, mdl = _make_fake_embedding_service(batch_size=2, counter=counts)

    # Empty / all-excluded batch never triggers model loading
    excluded_only = [
        prepare_comment_for_alignment(_orm_comment(1, "🔥🔥"), timestamp_available=True),
        prepare_comment_for_alignment(
            _orm_comment(2, "12:34"),
            timestamp_available=True,
            transcript_coverage_start=0.0,
            transcript_coverage_end=2000.0,
        ),
        prepare_comment_for_alignment(_orm_comment(3, "Spam link", is_spam=True)),
    ]
    res_none = prepare_comment_embeddings(excluded_only, embedding_service=emb_svc)
    assert res_none.status == "no_eligible_comments"
    assert res_none.encoded_count == 0
    assert res_none.embeddings.shape == (0, 384)
    assert res_none.embeddings.dtype == np.float32
    assert counts.get("loads", 0) == 0

    # Mixed eligible, timestamp-only, generic, spam, and unknown spam
    mixed = [
        prepare_comment_for_alignment(_orm_comment(10, "Spam promo", is_spam=True)),
        prepare_comment_for_alignment(_orm_comment(11, "AI?")),
        prepare_comment_for_alignment(
            _orm_comment(12, "12:34 😂"),
            timestamp_available=True,
            transcript_coverage_start=0.0,
            transcript_coverage_end=2000.0,
        ),
        prepare_comment_for_alignment(_orm_comment(13, "SQL indexing benchmark discussion was deep")),
        prepare_comment_for_alignment(_orm_comment(14, "Great podcast!")),
        prepare_comment_for_alignment(
            _orm_comment(15, "Why reject distributed quorum consensus?", with_analysis=False)
        ),
    ]
    res = prepare_comment_embeddings(mixed, embedding_service=emb_svc)
    assert res.status == "completed"
    assert counts["loads"] == 1
    assert res.encoded_comment_ids == [11, 13, 15]
    assert res.eligible_count == 3 and res.encoded_count == 3 and res.excluded_count == 3
    assert res.unknown_spam_count == 1
    assert res.embeddings.shape == (3, 384)
    assert res.embeddings.dtype == np.float32
    assert np.isfinite(res.embeddings).all()
    # Batch size 2 across 3 eligible -> [2, 1] batches
    assert [c["count"] for c in tok.calls] == [2, 1]
    assert res.vector_for_comment_id(11) is not None
    assert res.vector_for_comment_id(12) is None  # timestamp-only has no fake vector!

    # Shared singleton reuse via get_shared_embedding_service
    s_a = get_shared_embedding_service(model_name="shared/test", model_revision="revA")
    s_b = get_shared_embedding_service(model_name="shared/test", model_revision="revA")
    assert s_a is s_b

    # Invalid vectors (NaN, zero norm, wrong shape) & inference failure preserve clean error mapping
    for bad_model_kwargs in (
        {"produce_nan": True},
        {"produce_zero": True},
        {"bad_shape": True},
        {"fail_on_call": 1},
    ):
        bad_svc, _, _ = _make_fake_embedding_service(
            model_obj=_FakeMiniLMModel(**bad_model_kwargs)
        )
        res_bad = prepare_comment_embeddings(mixed, embedding_service=bad_svc)
        assert res_bad.status == "failed"
        assert res_bad.encoded_comment_ids == []
        assert res_bad.failed_comment_ids == [11, 13, 15]
        assert res_bad.embeddings.shape == (0, 384)
        assert res_bad.error_message


def test_transcript_embedding_prep_cache_reuse_isolation_untimestamped_and_safety(
    tmp_path: Path, monkeypatch
):
    from app.services.summarization_service import TranscriptSummarizationService
    from app.services.topic_service import TopicExtractionService

    def _forbid(*_args, **_kwargs):
        raise AssertionError("Stage 2 preparation must never invoke topic extraction or Groq/summarization")

    monkeypatch.setattr(TopicExtractionService, "extract_topics_for_transcript", _forbid)
    monkeypatch.setattr(TranscriptSummarizationService, "summarize_transcript", _forbid)

    engine, SessionLocal = _make_db(tmp_path)
    counts: dict = {}
    emb_svc, _, mdl = _make_fake_embedding_service(batch_size=2, counter=counts)

    try:
        # Ensure Groq / topic services are never touched by guarding OpenAI if imported
        with SessionLocal() as db:
            # Timed v1 with 1 noise-only "[music]" segment + 2 substantive segments
            v1, t_v1, segs_v1, comments_v1 = _seed_video_comments_and_transcript(
                db,
                vid="trp11111111",
                segments=[
                    (0.0, 10.0, "[music]"),
                    (11.0, 35.0, "Host explains transformer attention and RAG retrieval."),
                    (36.0, 65.0, "Guest explains PostgreSQL index scans."),
                ],
                timestamp_available=True,
                comment_specs=[
                    {"original_text": "At 15s? No 00:20 loved the RAG part", "is_spam": False},
                    {"original_text": "Buy followers now!!!", "is_spam": True},
                    {"original_text": "00:45", "is_spam": False},
                ],
            )
            t_v1_id = t_v1.id
            orig_comment_snap = [(c.id, c.original_text, c.processed_text) for c in comments_v1]

            # Add v2 (untimestamped TXT) for the same video -> version isolation check
            t_v2, segs_v2 = repository.create_transcript_with_segments(
                db,
                v1,
                source_type=TranscriptSourceType.UPLOADED_TXT,
                raw_content="TXT segment A\nTXT segment B",
                segments=[
                    {"segment_index": 0, "start_seconds": None, "end_seconds": None, "text": "Plain text consensus discussion."},
                    {"segment_index": 1, "start_seconds": None, "end_seconds": None, "text": "Plain text SQL locking discussion."},
                ],
                timestamp_available=False,
            )
            t_v2_id = t_v2.id

            # Noise-only & empty transcripts
            meta_empty = VideoMetadata(
                video_id="emp22222222",
                title="Empty",
                channel_title="C",
                channel_id="c",
                description="",
                published_at=None,
                thumbnail_url=None,
                view_count=0,
                like_count=0,
                comment_count=0,
                comments_disabled=False,
            )
            v_emp = repository.get_or_create_video(
                db, meta_empty, "https://www.youtube.com/watch?v=emp22222222"
            )
            t_noise, _ = repository.create_transcript_with_segments(
                db,
                v_emp,
                source_type=TranscriptSourceType.UPLOADED_TXT,
                raw_content="[music]",
                segments=[{"segment_index": 0, "start_seconds": None, "end_seconds": None, "text": "[music]"}],
                timestamp_available=False,
            )
            db.commit()

            # 1) Initial run on timed v1 -> generates & caches 3 segment embeddings cleanly (using preprocess_segment_for_nlp)
            prep1 = prepare_transcript_embeddings_for_alignment(
                db, t_v1_id, embedding_service=emb_svc
            )
            db.commit()
            assert prep1.status == "newly_generated"
            assert prep1.total_segments == 3
            assert prep1.usable_segments == 2
            assert prep1.newly_embedded_count == 3 and prep1.cached_count == 0
            # "[music]" skipped cleanly in aligned matrix while keeping exact segment IDs for usable segments
            assert prep1.segment_ids == [segs_v1[1].id, segs_v1[2].id]
            assert prep1.segment_indices == [1, 2]
            assert prep1.embeddings.shape == (2, 384)
            assert prep1.timestamp_available is True
            assert prep1.coverage_start_seconds == pytest.approx(0.0)
            assert prep1.coverage_end_seconds == pytest.approx(65.0)
            calls_after_first = mdl.calls

            # Verify Phase 3 derived text preprocessing match (segment 1 cleaned == preprocess_segment_for_nlp)
            assert preprocess_segment_for_nlp(segs_v1[1].text) == segs_v1[1].text

            # 2) Repeated run on timed v1 -> 100% cache reuse, zero model calls!
            prep1_repeat = prepare_transcript_embeddings_for_alignment(
                db, t_v1_id, embedding_service=emb_svc
            )
            assert prep1_repeat.status == "reused_cached"
            assert prep1_repeat.cached_count == 3
            assert prep1_repeat.newly_embedded_count == 0
            assert mdl.calls == calls_after_first
            assert np.allclose(prep1_repeat.embeddings, prep1.embeddings)

            # 3) Untimestamped TXT v2 -> isolated segments, timestamps strictly None!
            prep2 = prepare_transcript_embeddings_for_alignment(
                db, t_v2_id, embedding_service=emb_svc
            )
            db.commit()
            assert prep2.transcript_id == t_v2_id
            assert prep2.transcript_version == 2
            assert prep2.timestamp_available is False
            assert prep2.segment_start_seconds == [None, None]
            assert prep2.segment_end_seconds == [None, None]
            assert prep2.coverage_start_seconds is None
            assert prep2.coverage_end_seconds is None

            # 4) Noise-only transcript -> unavailable without loading model or crashing
            calls_before_noise = mdl.calls
            prep_noise = prepare_transcript_embeddings_for_alignment(
                db, t_noise.id, embedding_service=emb_svc
            )
            assert prep_noise.status == "unavailable"
            assert prep_noise.embeddings.shape == (0, 384)
            assert mdl.calls == calls_before_noise

            # 5) End-to-end Stage 2 service coordinator respects explicit v1 selection & leaves comments/matches untouched
            svc = CommentAlignmentService(
                embedding_service=emb_svc,
                session_factory=SessionLocal,
            )
            inputs = svc.prepare_alignment_inputs(
                "trp11111111",
                db=db,
                transcript_id=t_v1_id,
                video_duration_seconds=120.0,
            )
            assert inputs.ready_for_matching is True
            assert inputs.transcript_id == t_v1_id
            assert inputs.transcript_version == 1
            assert inputs.comment_embeddings.encoded_comment_ids == [comments_v1[0].id]
            assert inputs.comment_embeddings.embedding_model_revision == inputs.transcript_embeddings.embedding_model_revision

            # Verify comments, comment_analyses & comment_transcript_matches untouched
            assert db.query(CommentTranscriptMatch).count() == 0
            reloaded = load_video_comments_for_alignment(db, v1.id)
            assert [(c.id, c.original_text, c.processed_text) for c in reloaded] == orig_comment_snap

            # 6) Partial batch failure never returns an incomplete transcript embedding matrix
            fail_svc, _, _ = _make_fake_embedding_service(
                batch_size=1,
                revision="b" * 40,
                model_obj=_FakeMiniLMModel(fail_on_call=2),
            )
            prep_fail = prepare_transcript_embeddings_for_alignment(
                db, t_v1_id, embedding_service=fail_svc
            )
            assert prep_fail.status == "failed"
            assert prep_fail.embeddings.shape == (0, 384)
            assert prep_fail.segment_ids == []
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# Stage 2 Final Safety & Lifecycle Audit Tests
# ---------------------------------------------------------------------------


def test_audit_unit_norm_validation_for_comments_and_cached_transcripts(tmp_path: Path, monkeypatch):
    engine, SessionLocal = _make_db(tmp_path, "stage2_audit_norm.db")
    emb_svc, _, _ = _make_fake_embedding_service(revision="c" * 40)

    try:
        with SessionLocal() as db:
            _, t_row, segs, comments = _seed_video_comments_and_transcript(
                db,
                vid="nrm11111111",
                segments=[
                    (0.0, 20.0, "Valid segment zero for unit norm check."),
                    (21.0, 40.0, "Valid segment one for unit norm check."),
                ],
                comment_specs=[
                    {"original_text": "Comment on AI safety architecture", "is_spam": False},
                    {"original_text": "Comment on distributed indexing", "is_spam": False},
                ],
            )
            t_id = t_row.id

            # 1) Non-unit comment vectors (norm=2.0, norm=0.5, overflowed float32) rejected cleanly
            prepared = [prepare_comment_for_alignment(c) for c in comments]
            for bad_vec in ([2.0, 0.0], [0.5, 0.0], [1e20, 0.0]):
                bad_mat = np.zeros((2, 384), dtype=np.float32)
                bad_mat[:, 0] = bad_vec[0]
                bad_mat[0, 0] = 1.0  # mixed valid row 0 + non-unit row 1
                bad_mat[1, 0] = bad_vec[0]
                monkeypatch.setattr(emb_svc, "encode_texts", lambda _texts, _m=bad_mat: _m)
                c_bad = prepare_comment_embeddings(prepared, embedding_service=emb_svc)
                assert c_bad.status == "failed"
                assert c_bad.encoded_comment_ids == []
                assert c_bad.failed_comment_ids == [comments[0].id, comments[1].id]
                assert c_bad.embeddings.shape == (0, 384)
                assert "unit-normalized" in (c_bad.error_message or "") or "overflow" in (c_bad.error_message or "")

            # 2) Corrupted non-unit cached transcript vector in SQLite rejected cleanly
            unit_vec = [0.0] * 384
            unit_vec[0] = 1.0
            non_unit_vec = [0.0] * 384
            non_unit_vec[0] = 2.0  # L2 norm = 2.0
            repository.upsert_transcript_segment_embeddings(
                db,
                t_id,
                model_name=emb_svc.model_name,
                model_revision="c" * 40,
                embedding_dim=384,
                items=[
                    {
                        "segment_id": segs[0].id,
                        "text_hash": __import__(
                            "app.services.embedding_service", fromlist=["compute_segment_text_hash"]
                        ).compute_segment_text_hash(preprocess_segment_for_nlp(segs[0].text)),
                        "vector": unit_vec,
                    },
                    {
                        "segment_id": segs[1].id,
                        "text_hash": __import__(
                            "app.services.embedding_service", fromlist=["compute_segment_text_hash"]
                        ).compute_segment_text_hash(preprocess_segment_for_nlp(segs[1].text)),
                        "vector": non_unit_vec,
                    },
                ],
            )
            db.commit()

            t_prep = prepare_transcript_embeddings_for_alignment(
                db, t_id, embedding_service=emb_svc
            )
            assert t_prep.status == "failed"
            assert t_prep.segment_ids == []
            assert t_prep.embeddings.shape == (0, 384)
            assert "unit-normalized" in (t_prep.error_message or "")
    finally:
        engine.dispose()


def test_audit_per_occurrence_timestamp_validation_and_unicode_boundaries():
    # Ambiguous first, valid second (must NOT suppress second 12:30!)
    txt1 = "I woke up at 12:30 PM, but the explanation at 12:30 was excellent."
    refs1 = parse_comment_timestamps(
        txt1, transcript_coverage_start=0.0, transcript_coverage_end=3600.0
    )
    assert len(refs1) == 2
    assert refs1[0].context_ambiguous is True and refs1[0].usable_for_alignment is False
    assert refs1[0].rejection_reason == "clock_time_context"
    assert txt1[refs1[0].source_start : refs1[0].source_end] == "12:30"
    assert refs1[1].context_ambiguous is False and refs1[1].usable_for_alignment is True
    assert refs1[1].seconds == pytest.approx(750.0)
    assert txt1[refs1[1].source_start : refs1[1].source_end] == "12:30"

    prep1 = prepare_comment_for_alignment(
        _orm_comment(301, txt1, txt1),
        transcript_coverage_start=0.0,
        transcript_coverage_end=3600.0,
    )
    assert [t.seconds for t in prep1.usable_timestamps] == [750.0]
    # Clock expression "12:30 PM" preserved while standalone second 12:30 stripped cleanly
    assert "12:30 PM" in prep1.semantic_text
    assert "was excellent" in prep1.semantic_text
    assert prep1.semantic_text.count("12:30") == 1

    # Valid first, ambiguous second
    txt2 = "12:30 was the best part. I went to bed at 12:30 AM."
    refs2 = parse_comment_timestamps(
        txt2, transcript_coverage_start=0.0, transcript_coverage_end=3600.0
    )
    assert len(refs2) == 2
    assert refs2[0].usable_for_alignment is True and refs2[0].seconds == pytest.approx(750.0)
    assert refs2[1].context_ambiguous is True and refs2[1].usable_for_alignment is False
    assert refs2[1].rejection_reason == "clock_time_context"

    # Malformed + negative + URL-embedded followed by valid + repeated valid + Unicode adjacent
    txt3 = "Bad 12:99, neg -12:34, https://x.test/t=12:34, real 12:34, again 12:34, 👍05:10ここ"
    refs3 = parse_comment_timestamps(
        txt3, transcript_coverage_start=0.0, transcript_coverage_end=3600.0
    )
    assert [(r.raw_text, r.syntax_valid, r.usable_for_alignment, r.seconds) for r in refs3] == [
        ("12:99", False, False, None),
        ("-12:34", False, False, None),
        ("12:34", True, True, 754.0),
        ("05:10", True, True, 310.0),
    ]
    for r in refs3:
        assert txt3[r.source_start : r.source_end] == r.raw_text


def test_audit_duration_coverage_and_segment_timing_safety(tmp_path: Path):
    # Invalid video_duration_seconds (NaN, inf, <=0, bool) safely treated as unknown
    for bad_dur in (float("nan"), float("inf"), -30.0, 0.0, True):
        refs = parse_comment_timestamps(
            "Check 45:00",
            timestamp_available=True,
            video_duration_seconds=bad_dur,  # type: ignore[arg-type]
            transcript_coverage_start=0.0,
            transcript_coverage_end=1800.0,
        )
        assert refs[0].duration_valid is None
        assert refs[0].usable_for_alignment is False
        assert refs[0].duration_status == "outside_transcript_coverage"

        p_bad = prepare_comment_for_alignment(
            _orm_comment(310, "Check 12:34 explanation", "Check 12:34 explanation"),
            timestamp_available=True,
            video_duration_seconds=bad_dur,  # type: ignore[arg-type]
            transcript_coverage_start=0.0,
            transcript_coverage_end=1800.0,
        )
        assert any("Ignoring invalid video_duration_seconds" in w for w in p_bad.warnings)
        assert p_bad.usable_timestamps[0].duration_valid is None

    # Invalid duration tolerance raises ValueError explicitly
    with pytest.raises(ValueError, match="duration_tolerance_seconds"):
        parse_comment_timestamps("12:34", duration_tolerance_seconds=float("nan"))
    with pytest.raises(ValueError, match="duration_tolerance_seconds"):
        parse_comment_timestamps("12:34", duration_tolerance_seconds=-1.0)

    # Boundary tolerance marked distinctly vs proven interior coverage
    tol_ref = parse_comment_timestamps(
        "16:41",
        timestamp_available=True,
        video_duration_seconds=1000.0,
        transcript_coverage_start=0.0,
        transcript_coverage_end=1000.0,
        duration_tolerance_seconds=2.0,
    )[0]
    assert tol_ref.usable_for_alignment is True
    assert tol_ref.boundary_tolerated is True
    assert tol_ref.duration_status == "within_boundary_tolerance"

    # Authoritative video_duration_seconds=1000 cannot be overridden by oversized coverage_end=1500
    over_cov = parse_comment_timestamps(
        "20:00",
        timestamp_available=True,
        video_duration_seconds=1000.0,
        transcript_coverage_start=0.0,
        transcript_coverage_end=1500.0,
        duration_tolerance_seconds=2.0,
    )[0]
    assert over_cov.duration_valid is False
    assert over_cov.usable_for_alignment is False
    assert over_cov.rejection_reason == "outside_video_duration"

    # Corrupted & partially missing segment timestamps sanitized cleanly without poisoning coverage
    engine, SessionLocal = _make_db(tmp_path, "stage2_audit_timing.db")
    emb_svc, _, _ = _make_fake_embedding_service()
    try:
        with SessionLocal() as db:
            meta = VideoMetadata(
                video_id="tmg11111111",
                title="Timing test",
                channel_title="C",
                channel_id="c",
                description="",
                published_at=None,
                thumbnail_url=None,
                view_count=0,
                like_count=0,
                comment_count=0,
                comments_disabled=False,
            )
            v = repository.get_or_create_video(db, meta, "https://www.youtube.com/watch?v=tmg11111111")
            from app.models.database_models import Transcript, TranscriptSegment, TranscriptStatus

            t = Transcript(
                video_id=v.id,
                version_number=1,
                source_type=TranscriptSourceType.UPLOADED_SRT,
                raw_content="x",
                timestamp_available=True,
                status=TranscriptStatus.AVAILABLE,
            )
            db.add(t)
            db.flush()
            # Segment 0 valid (10..30), Segment 1 missing timestamps (partially missing timing metadata)
            db.add_all(
                [
                    TranscriptSegment(transcript_id=t.id, segment_index=0, start_seconds=10.0, end_seconds=30.0, text="Valid timed segment."),
                    TranscriptSegment(transcript_id=t.id, segment_index=1, start_seconds=None, end_seconds=None, text="Missing timing segment."),
                ]
            )
            db.commit()

            prep_t = prepare_transcript_embeddings_for_alignment(db, t.id, embedding_service=emb_svc)
            db.commit()
            assert prep_t.coverage_start_seconds == pytest.approx(10.0)
            assert prep_t.coverage_end_seconds == pytest.approx(30.0)
            assert prep_t.segment_start_seconds == [10.0, None]
            assert prep_t.segment_end_seconds == [30.0, None]
            assert any("lack timing metadata" in w for w in prep_t.warnings)

            # Invalid/unordered/NaN segment timestamps safely sanitized without polluting coverage
            from app.services.comment_alignment_service import _extract_valid_segment_timings

            _, cs, ce, tw = _extract_valid_segment_timings(
                [
                    SimpleNamespace(id=1, start_seconds=5.0, end_seconds=25.0),
                    SimpleNamespace(id=2, start_seconds=-5.0, end_seconds=-1.0),
                    SimpleNamespace(id=3, start_seconds=50.0, end_seconds=10.0),
                    SimpleNamespace(id=4, start_seconds=float("nan"), end_seconds=40.0),
                ],
                timestamp_available=True,
            )
            assert cs == pytest.approx(5.0)
            assert ce == pytest.approx(25.0)
            assert any("invalid/unordered" in w for w in tw)
    finally:
        engine.dispose()


def test_audit_readiness_states_and_timestamp_only_independence(tmp_path: Path, monkeypatch):
    engine, SessionLocal = _make_db(tmp_path, "stage2_audit_ready.db")
    emb_svc, _, _ = _make_fake_embedding_service()

    try:
        with SessionLocal() as db:
            # 1) All excluded (spam + generic) -> readiness_status == "no_eligible_comments", both ready flags False!
            _seed_video_comments_and_transcript(
                db,
                vid="rdn11111111",
                comment_specs=[
                    {"original_text": "Promo spam link", "is_spam": True},
                    {"original_text": "Great podcast!", "is_spam": False},
                ],
            )
            # 2) Timestamp-only & generic+ts on timed transcript -> timestamp_ready=True, semantic_ready=False
            _seed_video_comments_and_transcript(
                db,
                vid="rdt11111111",
                comment_specs=[
                    {"original_text": "00:15", "is_spam": False},
                    {"original_text": "00:35 Great episode!", "is_spam": False},
                ],
            )
            # 3) Timestamp-only on untimestamped TXT -> NOT ready for either
            _seed_video_comments_and_transcript(
                db,
                vid="rdu11111111",
                timestamp_available=False,
                comment_specs=[{"original_text": "00:15", "is_spam": False}],
            )
            # 4) Mixed semantic + timestamp on timed transcript -> semantic_and_timestamp_ready
            _seed_video_comments_and_transcript(
                db,
                vid="rdb11111111",
                comment_specs=[
                    {"original_text": "Why did they skip RAG?", "is_spam": False},
                    {"original_text": "00:40", "is_spam": False},
                ],
            )
            # 5) Noise-only transcript -> transcript_embeddings_unavailable
            _seed_video_comments_and_transcript(
                db,
                vid="rde11111111",
                segments=[(0.0, 10.0, "[music]")],
                comment_specs=[{"original_text": "Deep semantic question", "is_spam": False}],
            )

        svc = CommentAlignmentService(embedding_service=emb_svc, session_factory=SessionLocal)

        r_none = svc.prepare_alignment_inputs("rdn11111111")
        assert r_none.ready_for_matching is False
        assert r_none.semantic_ready is False
        assert r_none.timestamp_ready is False
        assert r_none.readiness_status == "no_eligible_comments"

        r_ts = svc.prepare_alignment_inputs("rdt11111111")
        assert r_ts.ready_for_matching is False
        assert r_ts.semantic_ready is False
        assert r_ts.timestamp_ready is True
        assert r_ts.readiness_status == "timestamp_only_ready"
        assert r_ts.comment_embeddings.status == "no_eligible_comments"
        assert r_ts.comment_embeddings.timestamp_eligible_count == 2

        r_txt_ts = svc.prepare_alignment_inputs("rdu11111111")
        assert r_txt_ts.semantic_ready is False
        assert r_txt_ts.timestamp_ready is False
        assert r_txt_ts.readiness_status == "no_eligible_comments"

        r_both = svc.prepare_alignment_inputs("rdb11111111")
        assert r_both.ready_for_matching is True
        assert r_both.semantic_ready is True
        assert r_both.timestamp_ready is True
        assert r_both.readiness_status == "semantic_and_timestamp_ready"

        r_unavail = svc.prepare_alignment_inputs("rde11111111")
        assert r_unavail.semantic_ready is False
        assert r_unavail.timestamp_ready is False
        assert r_unavail.readiness_status == "transcript_embeddings_unavailable"

        # 6) Comment encoding failure (cached transcript reused -> call 1 fails comments)
        #    while valid timestamp candidate still exists -> timestamp_ready=True!
        bad_svc, _, _ = _make_fake_embedding_service(model_obj=_FakeMiniLMModel(fail_on_call=1))
        svc_partial_fail = CommentAlignmentService(embedding_service=bad_svc, session_factory=SessionLocal)
        r_cfail = svc_partial_fail.prepare_alignment_inputs("rdb11111111")
        assert r_cfail.comment_embeddings.status == "failed"
        assert r_cfail.semantic_ready is False
        assert r_cfail.ready_for_matching is False
        assert r_cfail.timestamp_ready is True
        assert r_cfail.readiness_status == "timestamp_only_ready"
    finally:
        engine.dispose()


def test_audit_dirty_caller_session_autoflush_cache_failure_and_owned_session(tmp_path: Path, monkeypatch):
    from app.models.database_models import Video
    from app.services.transcript_intelligence_service import DirtySessionError

    engine, SessionLocal = _make_db(tmp_path, "stage2_audit_sess.db")
    AutoflushSession = sessionmaker(bind=engine, autoflush=True, autocommit=False, future=True)
    emb_svc, _, _ = _make_fake_embedding_service()

    try:
        with SessionLocal() as db:
            v, t_row, _, _ = _seed_video_comments_and_transcript(
                db,
                vid="ses11111111",
                comment_specs=[{"original_text": "RAG latency discussion", "is_spam": False}],
            )
            t_id = t_row.id

        # 1) Dirty caller session (autoflush=True, unrelated pending insert/modify/delete) MUST raise DirtySessionError
        with AutoflushSession() as dirty_db:
            dirty_db.add(
                Video(
                    video_id="pending9999",
                    url="https://www.youtube.com/watch?v=pending9999",
                    title="Uncommitted Video",
                )
            )
            with pytest.raises(DirtySessionError):
                prepare_transcript_embeddings_for_alignment(
                    dirty_db, t_id, embedding_service=emb_svc
                )
            svc = CommentAlignmentService(embedding_service=emb_svc, session_factory=SessionLocal)
            with pytest.raises(DirtySessionError):
                svc.prepare_alignment_inputs("ses11111111", db=dirty_db)
            dirty_db.rollback()
            assert repository.get_video_by_video_id(dirty_db, "pending9999") is None

            # Also verify dirty update on an existing row raises without premature autoflush
            loaded = repository.get_video_by_video_id(dirty_db, "ses11111111")
            assert loaded is not None
            loaded.title = "Mutated Uncommitted Title"
            with pytest.raises(DirtySessionError):
                svc.prepare_alignment_inputs("ses11111111", db=dirty_db)
            dirty_db.rollback()
            assert repository.get_video_by_video_id(dirty_db, "ses11111111").title != "Mutated Uncommitted Title"

        # 2) Active caller SQLite transaction keeps both caller DML & cache writes uncommitted & rollback-safe
        with SessionLocal() as active_db:
            active_db.add(
                Video(
                    video_id="caller99999",
                    url="https://www.youtube.com/watch?v=caller99999",
                    title="Caller Uncommitted Video",
                )
            )
            active_db.flush()  # starts physical SQLite transaction while ORM dirty set is empty
            svc = CommentAlignmentService(embedding_service=emb_svc, session_factory=SessionLocal)
            res = svc.prepare_alignment_inputs("ses11111111", db=active_db)
            assert res.ready_for_matching is True

            with SessionLocal() as isolated_db:
                from app.models.database_models import TranscriptSegmentEmbedding

                assert isolated_db.query(Video).filter_by(video_id="caller99999").count() == 0
                assert isolated_db.query(TranscriptSegmentEmbedding).count() == 0

            active_db.rollback()

        with SessionLocal() as check_db:
            from app.models.database_models import TranscriptSegmentEmbedding

            assert check_db.query(Video).filter_by(video_id="caller99999").count() == 0
            assert check_db.query(TranscriptSegmentEmbedding).count() == 0

        # 3) Cache write SQLAlchemyError during owned-session execution rolls back cleanly without crash
        def _broken_upsert(*_a, **_kw):
            raise RuntimeError("Simulated DB flush constraint error")

        monkeypatch.setattr(repository, "upsert_transcript_segment_embeddings", _broken_upsert)
        svc_owned = CommentAlignmentService(embedding_service=emb_svc, session_factory=SessionLocal)
        res_err = svc_owned.prepare_alignment_inputs("ses11111111")
        assert res_err.transcript_embeddings.status == "failed"
        assert res_err.semantic_ready is False
        assert res_err.readiness_status == "transcript_embeddings_failed"
    finally:
        engine.dispose()


def test_audit_single_character_technical_and_unicode_comments():
    for cid, txt in enumerate(["C", "R", "C?", "C++", "C#", "神"], start=500):
        res = prepare_comment_for_alignment(_orm_comment(cid, txt, txt))
        assert res.semantic_eligible is True, f"Expected meaningful short token {txt!r} to stay eligible"
        assert res.is_generic is False

    for cid, noise in enumerate(["k", "a", "y"], start=520):
        res_noise = prepare_comment_for_alignment(_orm_comment(cid, noise, noise))
        assert res_noise.semantic_eligible is False
        assert res_noise.exclusion_reason == "too_short_non_informative"


def test_audit_sqlite_caller_transaction_ownership_commit_rollback_nested_and_readonly(
    tmp_path: Path, monkeypatch
):
    from sqlalchemy.exc import SQLAlchemyError
    from app.models.database_models import TranscriptSegmentEmbedding, Video

    engine, SessionLocal = _make_db(tmp_path, "stage2_tx_ownership.db")
    emb_svc, _, mdl = _make_fake_embedding_service()

    executed_sql: list[str] = []

    def _capture_sql(_conn, _cursor, statement, _params, _ctx, _executemany):
        executed_sql.append(statement.strip().upper())

    try:
        with SessionLocal() as setup_db:
            _, t_row, segs, comments = _seed_video_comments_and_transcript(
                setup_db,
                vid="txn11111111",
                comment_specs=[
                    {"original_text": "RAG latency discussion at 00:30", "is_spam": False}
                ],
            )
            t_id = t_row.id
            seg_ids = [s.id for s in segs]

        svc = CommentAlignmentService(embedding_service=emb_svc, session_factory=SessionLocal)

        # A) Fresh clean caller session + rollback -> newly generated cache rows MUST disappear!
        event.listen(engine, "before_cursor_execute", _capture_sql)
        try:
            with SessionLocal() as fresh_db:
                res_prep = svc.prepare_alignment_inputs("txn11111111", db=fresh_db)
                assert res_prep.ready_for_matching is True
                assert res_prep.transcript_embeddings.status == "newly_generated"
                assert res_prep.transcript_embeddings.segment_ids == seg_ids
                assert any(sql == "BEGIN" for sql in executed_sql)

                # Separate observer session sees 0 uncommitted cache rows while caller tx is open
                with SessionLocal() as obs_db:
                    assert obs_db.query(TranscriptSegmentEmbedding).count() == 0

                fresh_db.rollback()
        finally:
            event.remove(engine, "before_cursor_execute", _capture_sql)

        with SessionLocal() as obs_after_rb:
            assert obs_after_rb.query(TranscriptSegmentEmbedding).count() == 0

        # Also test direct prepare_transcript_embeddings_for_alignment on a fresh caller session + rollback
        with SessionLocal() as fresh_direct_db:
            t_direct = prepare_transcript_embeddings_for_alignment(
                fresh_direct_db, t_id, embedding_service=emb_svc
            )
            assert t_direct.status == "newly_generated"
            with SessionLocal() as obs_mid:
                assert obs_mid.query(TranscriptSegmentEmbedding).count() == 0
            fresh_direct_db.rollback()

        with SessionLocal() as obs_after_direct_rb:
            assert obs_after_direct_rb.query(TranscriptSegmentEmbedding).count() == 0

        # C) Existing enclosing physical transaction & nested savepoint -> NO redundant BEGIN, rollback-safe
        executed_sql.clear()
        event.listen(engine, "before_cursor_execute", _capture_sql)
        try:
            with SessionLocal() as outer_db:
                outer_db.add(Video(video_id="outer111111", url="https://youtu.be/outer111111"))
                outer_db.flush()  # starts physical SQLite tx
                executed_sql.clear()

                with outer_db.begin_nested() as sp:
                    t_sp = prepare_transcript_embeddings_for_alignment(
                        outer_db, t_id, embedding_service=emb_svc
                    )
                    assert t_sp.status == "newly_generated"
                    assert not any(sql == "BEGIN" for sql in executed_sql)
                    sp.rollback()

                outer_db.rollback()

            # Also test caller begin_nested() directly on a fresh session without prior DML
            with SessionLocal() as fresh_nested_db:
                executed_sql.clear()
                with fresh_nested_db.begin_nested() as sp_only:
                    t_sp2 = prepare_transcript_embeddings_for_alignment(
                        fresh_nested_db, t_id, embedding_service=emb_svc
                    )
                    assert t_sp2.status == "newly_generated"
                    assert not any(sql == "BEGIN" for sql in executed_sql)
                    sp_only.rollback()
                fresh_nested_db.rollback()
        finally:
            event.remove(engine, "before_cursor_execute", _capture_sql)

        with SessionLocal() as obs_after_nested:
            assert obs_after_nested.query(TranscriptSegmentEmbedding).count() == 0
            assert obs_after_nested.query(Video).filter_by(video_id="outer111111").count() == 0

        # B) Fresh clean caller session + explicit commit -> cache rows persist & reuse cleanly
        with SessionLocal() as commit_db:
            res_commit = svc.prepare_alignment_inputs("txn11111111", db=commit_db)
            assert res_commit.transcript_embeddings.status == "newly_generated"
            commit_db.commit()

        with SessionLocal() as obs_committed:
            assert obs_committed.query(TranscriptSegmentEmbedding).count() == 2

        # D) Read-only cache reuse on fresh caller session -> ZERO BEGIN / SAVEPOINT / INSERT / UPDATE
        calls_before_reuse = mdl.calls
        executed_sql.clear()
        event.listen(engine, "before_cursor_execute", _capture_sql)
        try:
            with SessionLocal() as ro_db:
                t_reused = prepare_transcript_embeddings_for_alignment(
                    ro_db, t_id, embedding_service=emb_svc
                )
                assert t_reused.status == "reused_cached"
                assert t_reused.cached_count == 2
                assert t_reused.newly_embedded_count == 0
                assert t_reused.segment_ids == seg_ids
                assert mdl.calls == calls_before_reuse
                assert not any(
                    sql.startswith(("BEGIN", "SAVEPOINT", "INSERT", "UPDATE", "DELETE"))
                    for sql in executed_sql
                )
                ro_db.rollback()
        finally:
            event.remove(engine, "before_cursor_execute", _capture_sql)

        # F & G) Internally owned persistence + caller-owned cache-write failure preserves rollback ownership
        with SessionLocal() as clear_db:
            clear_db.query(TranscriptSegmentEmbedding).delete()
            clear_db.commit()

        # F: Internally owned session (db=None) commits cleanly & closes session
        closed_flags: list[bool] = []
        raw_factory = SessionLocal

        def _tracked_factory():
            s = raw_factory()
            orig_close = s.close

            def _wrapped_close():
                closed_flags.append(True)
                orig_close()

            s.close = _wrapped_close  # type: ignore[method-assign]
            return s

        svc_owned = CommentAlignmentService(embedding_service=emb_svc, session_factory=_tracked_factory)
        res_owned = svc_owned.prepare_alignment_inputs("txn11111111")
        assert res_owned.transcript_embeddings.status == "newly_generated"
        assert closed_flags == [True]
        with SessionLocal() as obs_owned:
            assert obs_owned.query(TranscriptSegmentEmbedding).count() == 2

        # G: Caller-owned cache-write failure leaves caller rollback intact & reports failed status
        with SessionLocal() as clear_db2:
            clear_db2.query(TranscriptSegmentEmbedding).delete()
            clear_db2.commit()

        def _sql_fail_upsert(*_a, **_kw):
            raise SQLAlchemyError("Simulated SQLite constraint/flush failure")

        monkeypatch.setattr(repository, "upsert_transcript_segment_embeddings", _sql_fail_upsert)
        with SessionLocal() as fail_caller_db:
            fail_prep = svc.prepare_alignment_inputs("txn11111111", db=fail_caller_db)
            assert fail_prep.transcript_embeddings.status == "failed"
            assert fail_prep.semantic_ready is False
            assert fail_prep.ready_for_matching is False
            assert fail_prep.transcript_embeddings.segment_ids == []
            assert fail_prep.transcript_embeddings.error_message
            fail_caller_db.rollback()
    finally:
        engine.dispose()


def test_stage3_end_to_end_integration_readonly_topics_and_zero_persistence(tmp_path: Path):
    """Verify Stage 2 -> Stage 3 integration, 1-query read-only topic loading, zero extra
    embedding/LLM calls, transcript-embedding failure timestamp rescue, and zero DB writes.
    """
    from sqlalchemy.exc import SQLAlchemyError
    from app.models.database_models import (
        CommentTranscriptMatch,
        PodcastTopic,
        TopicSegmentLink,
    )
    from app.services.comment_alignment_service import load_transcript_topic_links

    engine, SessionLocal = _make_db(tmp_path, "stage3_integration.db")
    emb_svc, _, mdl = _make_fake_embedding_service()

    try:
        with SessionLocal() as setup_db:
            _, t_main, segs_main, _ = _seed_video_comments_and_transcript(
                setup_db,
                vid="int33333333",
                segments=[
                    (0.0, 20.0, "Deep dive into RAG vector retrieval"),
                    (20.0, 40.0, "Music break and sponsor transitions"),
                    (40.0, 60.0, "Whisper audio chunking pipeline"),
                    (60.0, 80.0, "Sponsor closing thank you notes"),
                ],
                comment_specs=[
                    {"original_text": "Loved the RAG retrieval latency discussion", "is_spam": False},
                    {"original_text": "00:45", "is_spam": False},
                    {"original_text": "Buy cheap watches spam link", "is_spam": True},
                ],
            )
            # Foreign transcript on another video whose topics must never cross over
            _, t_foreign, _, _ = _seed_video_comments_and_transcript(
                setup_db,
                vid="int99999999",
                segments=[(0.0, 20.0, "Unrelated foreign show")],
                comment_specs=[],
            )
            top_rag = PodcastTopic(
                transcript_id=t_main.id,
                topic_index=0,
                label="RAG Retrieval",
                keywords_json='["rag", "retrieval"]',
                segment_count=1,
            )
            top_whisp = PodcastTopic(
                transcript_id=t_main.id,
                topic_index=1,
                label="Whisper Pipeline",
                keywords_json='["whisper", "chunking"]',
                segment_count=1,
            )
            top_foreign = PodcastTopic(
                transcript_id=t_foreign.id,
                topic_index=0,
                label="Foreign Topic",
                keywords_json='["foreign"]',
                segment_count=1,
            )
            setup_db.add_all([top_rag, top_whisp, top_foreign])
            setup_db.flush()
            setup_db.add_all(
                [
                    TopicSegmentLink(topic_id=top_rag.id, segment_id=segs_main[0].id),
                    TopicSegmentLink(topic_id=top_whisp.id, segment_id=segs_main[2].id),
                ]
            )
            setup_db.commit()
            t_main_id = t_main.id
            seg0_id = segs_main[0].id
            seg2_id = segs_main[2].id
            top_rag_id = top_rag.id
            top_whisp_id = top_whisp.id

        svc = CommentAlignmentService.from_settings(
            Settings(_env_file=None),
            session_factory=SessionLocal,
        )
        # Replace model service with deterministic fake embedding service on coordinator
        svc = CommentAlignmentService(
            embedding_service=emb_svc,
            session_factory=SessionLocal,
            matching_config=svc.matching_config,
        )

        # Stage 2 preparation (encodes transcript + comments once cleanly)
        with SessionLocal() as caller_db:
            prep = svc.prepare_alignment_inputs(
                "int33333333",
                db=caller_db,
                video_duration_seconds=85.0,
            )
            caller_db.commit()

        assert prep.semantic_ready is True
        assert prep.timestamp_ready is True
        assert len(prep.transcript_embeddings.segment_timings) == 4
        assert prep.video_duration_seconds == pytest.approx(85.0)

        calls_before_matching = mdl.calls

        # Trace SQL statements during Stage 3 match_prepared_inputs to prove 1 read-only topic SELECT & 0 writes
        sql_statements: list[str] = []

        def _trace_sql(_conn, _cursor, statement, _params, _ctx, _executemany):
            sql_statements.append(statement.strip().upper())

        event.listen(engine, "before_cursor_execute", _trace_sql)
        try:
            with SessionLocal() as ro_db:
                result = svc.match_prepared_inputs(prep, db=ro_db)
                ro_db.rollback()
        finally:
            event.remove(engine, "before_cursor_execute", _trace_sql)

        # Zero extra model calls & zero DB writes (comment_transcript_matches untouched)
        assert mdl.calls == calls_before_matching
        select_topic_queries = [s for s in sql_statements if "TOPIC_SEGMENT_LINKS" in s]
        assert len(select_topic_queries) == 1
        assert not any(
            s.startswith(("INSERT", "UPDATE", "DELETE")) for s in sql_statements
        )

        with SessionLocal() as verify_db:
            assert verify_db.query(CommentTranscriptMatch).count() == 0

        assert result.total_comments == 3
        assert result.excluded_comments == 1
        assert result.matched_comments == 2
        assert result.semantic_match_count >= 1
        assert result.timestamp_match_count == 1
        assert result.timestamp_only_match_count == 1
        assert result.topic_attribution_status == "loaded"

        by_text = {it.comment_id: it for it in result.items}
        ts_only_item = [it for it in by_text.values() if it.outcome_status == "matched_timestamp_only"][0]
        assert ts_only_item.primary_match is not None
        assert ts_only_item.primary_match.segment_id == seg2_id
        assert ts_only_item.primary_match.topic_ids == [top_whisp_id]
        assert ts_only_item.primary_match.similarity_score is None

        # Also verify Stage 2 + Stage 3 timestamp rescue when transcript embedding fails!
        bad_emb_svc, _, _ = _make_fake_embedding_service(model_obj=_FakeMiniLMModel(fail_on_call=1))
        svc_fail_t = CommentAlignmentService(embedding_service=bad_emb_svc, session_factory=SessionLocal)
        # Clear cached embeddings first so transcript embedding tries model & fails on call 1
        with SessionLocal() as clear_db:
            from app.models.database_models import TranscriptSegmentEmbedding

            clear_db.query(TranscriptSegmentEmbedding).delete()
            clear_db.commit()

        prep_fail_t = svc_fail_t.prepare_alignment_inputs("int33333333", video_duration_seconds=85.0)
        assert prep_fail_t.transcript_embeddings.status == "failed"
        assert prep_fail_t.semantic_ready is False
        assert prep_fail_t.timestamp_ready is True
        assert len(prep_fail_t.transcript_embeddings.segment_timings) == 4

        res_rescue = svc_fail_t.match_prepared_inputs(prep_fail_t)
        assert res_rescue.status == "partial_timestamp_only"
        assert res_rescue.is_degraded is True
        assert res_rescue.semantic_status == "failed"
        assert res_rescue.matched_comments == 1
        assert res_rescue.failed_comments == 1  # semantic comment w/o timestamp reports failure honestly
        assert res_rescue.excluded_comments == 1
    finally:
        engine.dispose()


