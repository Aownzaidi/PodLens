import pytest

from app.core.exceptions import (
    InvalidTranscriptFormatError,
    InvalidTranscriptSelectionError,
)
from app.database import repository
from app.models.database_models import (
    TranscriptSelectionMode,
    TranscriptSourceType,
    TranscriptStatus,
)
from app.services.transcript_service import (
    ParsedCue,
    inspect_transcript_availability,
    merge_timed_cues,
    parse_srt,
    parse_transcript_bytes,
    parse_vtt,
    segment_provider_cues,
    upload_and_save_transcript,
)


def test_parse_valid_txt_preserves_raw_and_null_timestamps():
    raw = (
        "Welcome to the podcast episode. Today we discuss artificial intelligence.\n\n"
        "In part two we talk about robotics. Everything here has no timestamps."
    )
    parsed = parse_transcript_bytes(
        raw.encode("utf-8"),
        "episode.txt",
        max_segment_chars=80,
    )

    assert parsed.source_type == TranscriptSourceType.UPLOADED_TXT
    assert parsed.raw_content == raw
    assert parsed.timestamp_available is False
    assert parsed.language is None  # never invented
    assert len(parsed.segments) >= 2
    for idx, seg in enumerate(parsed.segments):
        assert seg["segment_index"] == idx
        assert seg["start_seconds"] is None
        assert seg["end_seconds"] is None
        assert seg["text"]


def test_parse_valid_srt_multiline_and_preserves_timestamps():
    srt_text = (
        "\ufeff1\r\n"
        "00:00:01,500 --> 00:00:04,250\r\n"
        "<i>Host:</i> Welcome back\r\n"
        "to the show!\r\n"
        "\r\n"
        "2\r\n"
        "00:00:10,000 --> 00:00:14,500\r\n"
        "Guest: Thank you for having me.\r\n"
    )
    cues = parse_srt(srt_text)
    assert len(cues) == 2
    assert cues[0].start_seconds == pytest.approx(1.5)
    assert cues[0].end_seconds == pytest.approx(4.25)
    assert cues[0].text == "Host: Welcome back to the show!"

    parsed = parse_transcript_bytes(
        srt_text.encode("utf-8"),
        "podcast.srt",
        language="en",
        max_segment_seconds=5.0,
    )
    assert parsed.source_type == TranscriptSourceType.UPLOADED_SRT
    assert parsed.raw_content == srt_text.lstrip("\ufeff")
    assert parsed.timestamp_available is True
    assert parsed.language == "en"
    assert len(parsed.segments) == 2
    assert parsed.segments[0]["start_seconds"] == pytest.approx(1.5)
    assert parsed.segments[0]["end_seconds"] == pytest.approx(4.25)
    assert parsed.segments[1]["start_seconds"] == pytest.approx(10.0)
    assert parsed.segments[1]["end_seconds"] == pytest.approx(14.5)


def test_parse_valid_vtt_with_headers_notes_cue_ids_and_settings():
    vtt_text = (
        "WEBVTT - Podcast Episode 1\n"
        "Kind: captions\n"
        "Language: en\n\n"
        "NOTE This is a WebVTT comment block to ignore.\n\n"
        "intro-cue\n"
        "00:02.000 --> 00:05.500 align:start position:0%\n"
        "<v Host>Hello everyone</v>\n"
        "and welcome!\n\n"
        "00:01:02.250 --> 00:01:08.000\n"
        "Let us jump into topic one.\n"
    )
    cues = parse_vtt(vtt_text)
    assert len(cues) == 2
    assert cues[0].start_seconds == pytest.approx(2.0)
    assert cues[0].end_seconds == pytest.approx(5.5)
    assert cues[0].text == "Hello everyone and welcome!"
    assert cues[1].start_seconds == pytest.approx(62.25)
    assert cues[1].end_seconds == pytest.approx(68.0)

    parsed = parse_transcript_bytes(
        vtt_text.encode("utf-8"), "captions.vtt", max_segment_seconds=30.0
    )
    assert parsed.source_type == TranscriptSourceType.UPLOADED_VTT
    assert parsed.timestamp_available is True
    assert len(parsed.segments) == 2


@pytest.mark.parametrize(
    "filename,payload",
    [
        ("transcript.pdf", b"%PDF-1.4 fake"),
        ("empty.txt", b"   \n\t  "),
        ("empty.srt", b""),
        ("binary.txt", b"hello\x00world"),
        ("malformed.srt", b"Just plain text without SRT timestamps"),
        ("bad_time.srt", b"1\n00:00:10,000 --> 00:00:05,000\nInverted\n"),
        ("missing_header.vtt", b"00:00:01.000 --> 00:00:04.000\nMissing header\n"),
        ("bad_cue.vtt", b"WEBVTT\n\nnot-a-timestamp\nhello\n"),
    ],
)
def test_reject_invalid_empty_or_malformed_transcripts(filename, payload):
    with pytest.raises(InvalidTranscriptFormatError):
        parse_transcript_bytes(payload, filename)


def test_reject_oversized_transcript():
    with pytest.raises(InvalidTranscriptFormatError, match="exceeds limit"):
        parse_transcript_bytes(b"word " * 100, "big.txt", max_bytes=50)


def test_versioning_failed_upload_protection_and_option_c_selection(db_session):
    vid = "tr123456789"
    # Upload v1 (TXT untimestamped)
    t1 = upload_and_save_transcript(
        db_session,
        vid,
        filename="v1.txt",
        raw_bytes=b"Version one plain text transcript.",
        language="en",
    )
    assert t1.version_number == 1
    assert t1.status == TranscriptStatus.AVAILABLE
    assert t1.timestamp_available is False

    # Upload v2 (SRT timestamped)
    srt_bytes = b"1\n00:00:00,000 --> 00:00:05,000\nVersion two subtitle.\n"
    t2 = upload_and_save_transcript(
        db_session, vid, filename="v2.srt", raw_bytes=srt_bytes
    )
    assert t2.version_number == 2
    state = inspect_transcript_availability(db_session, vid)
    assert state.has_transcript is True
    assert state.selection_mode == TranscriptSelectionMode.AUTOMATIC.value
    assert state.selected_transcript.id == t2.id

    # Upload malformed v3 -> raises, records FAILED v3, preserves v2 as selected!
    with pytest.raises(InvalidTranscriptFormatError):
        upload_and_save_transcript(
            db_session,
            vid,
            filename="v3_bad.srt",
            raw_bytes=b"not valid srt at all",
        )
    state_after_fail = inspect_transcript_availability(db_session, vid)
    assert state_after_fail.versions_count == 3
    assert state_after_fail.selected_transcript.id == t2.id

    # Manual selection to v1
    video = repository.get_video_by_video_id(db_session, vid)
    repository.set_transcript_preference_manual(db_session, video.id, t1.id)
    db_session.commit()

    # Upload v4 -> manual selection stays pinned to v1
    vtt_bytes = b"WEBVTT\n\n00:00:01.000 --> 00:00:04.000\nVersion four.\n"
    t4 = upload_and_save_transcript(
        db_session, vid, filename="v4.vtt", raw_bytes=vtt_bytes
    )
    assert t4.version_number == 4
    state_manual = inspect_transcript_availability(db_session, vid)
    assert state_manual.selection_mode == TranscriptSelectionMode.MANUAL.value
    assert state_manual.selected_transcript.id == t1.id
    assert state_manual.latest_transcript.id == t4.id

    # Switch back to automatic -> resolves t4
    repository.set_transcript_preference_automatic(db_session, video.id)
    db_session.commit()
    state_auto = inspect_transcript_availability(db_session, vid)
    assert state_auto.selection_mode == TranscriptSelectionMode.AUTOMATIC.value
    assert state_auto.selected_transcript.id == t4.id

    # Corrupt manual selection (mark t1 unavailable while manually selected)
    repository.set_transcript_preference_manual(db_session, video.id, t1.id)
    t1.status = TranscriptStatus.UNAVAILABLE
    db_session.commit()
    with pytest.raises(InvalidTranscriptSelectionError):
        repository.resolve_selected_transcript(db_session, video.id)
    state_broken = inspect_transcript_availability(db_session, vid)
    assert state_broken.has_transcript is False
    assert state_broken.selection_error is not None


def test_merge_timed_cues_handles_out_of_order_overlap_duplicates_and_pauses():
    cues = [
        ParsedCue(start_seconds=10.0, end_seconds=12.0, text="Second pause section."),
        ParsedCue(start_seconds=0.0, end_seconds=2.5, text="Intro line"),
        ParsedCue(start_seconds=2.0, end_seconds=4.0, text="Intro line"),  # duplicate overlapping rolling caption
        ParsedCue(start_seconds=3.8, end_seconds=6.0, text="continues seamlessly."),
        ParsedCue(start_seconds=20.0, end_seconds=25.0, text="After long pause."),
    ]
    merged = merge_timed_cues(cues, max_seconds=45.0, max_chars=500, max_gap_seconds=2.5)
    assert len(merged) == 3
    # Sorted chronologically: 0..6, 10..12, 20..25
    assert merged[0]["start_seconds"] == pytest.approx(0.0)
    assert merged[0]["end_seconds"] == pytest.approx(6.0)
    assert merged[0]["text"].count("Intro line") == 1
    assert "continues seamlessly." in merged[0]["text"]
    assert merged[1]["start_seconds"] == pytest.approx(10.0)
    assert merged[2]["start_seconds"] == pytest.approx(20.0)


def test_upload_sanitizes_path_traversal_filename(db_session):
    t = upload_and_save_transcript(
        db_session,
        "san12345678",
        filename="../../etc/evil.txt",
        raw_bytes=b"Safe text content.",
    )
    assert t.source_type == TranscriptSourceType.UPLOADED_TXT
    assert t.status == TranscriptStatus.AVAILABLE


@pytest.mark.parametrize(
    "bad_cue",
    [
        ParsedCue(start_seconds=-1.0, end_seconds=2.0, text="Negative start."),
        ParsedCue(start_seconds=1.0, end_seconds=-0.5, text="Negative end."),
        ParsedCue(start_seconds=5.0, end_seconds=2.0, text="End precedes start."),
        ParsedCue(start_seconds=float("nan"), end_seconds=2.0, text="NaN start."),
        ParsedCue(start_seconds=0.0, end_seconds=float("inf"), text="Inf end."),
        ParsedCue(start_seconds=None, end_seconds=2.0, text="Missing start."),
        ParsedCue(start_seconds=0.0, end_seconds=None, text="Missing end."),
    ],
)
def test_merge_timed_cues_rejects_invalid_timestamps_without_clamping(bad_cue):
    with pytest.raises(InvalidTranscriptFormatError):
        merge_timed_cues([bad_cue])


def test_merge_timed_cues_preserves_furthest_end_time_for_nested_overlaps():
    cues = [
        ParsedCue(start_seconds=0.0, end_seconds=10.0, text="Outer long cue."),
        ParsedCue(start_seconds=2.0, end_seconds=4.0, text="Nested short cue."),
    ]
    merged = merge_timed_cues(cues, max_seconds=45.0, max_chars=500, max_gap_seconds=2.5)
    assert len(merged) == 1
    assert merged[0]["start_seconds"] == pytest.approx(0.0)
    assert merged[0]["end_seconds"] == pytest.approx(10.0)


def test_segment_provider_cues_mixed_timestamps_preserves_reliable_and_nulls_missing():
    cues = [
        ParsedCue(start_seconds=0.0, end_seconds=2.5, text="First timed remark."),
        ParsedCue(start_seconds=None, end_seconds=None, text="Unaligned middle text."),
        ParsedCue(start_seconds=8.0, end_seconds=11.0, text="Second timed remark."),
    ]
    segments, ts_available = segment_provider_cues(cues)
    assert ts_available is True
    assert len(segments) == 3
    assert segments[0]["start_seconds"] == pytest.approx(0.0)
    assert segments[0]["end_seconds"] == pytest.approx(2.5)
    assert segments[1]["start_seconds"] is None
    assert segments[1]["end_seconds"] is None
    assert segments[2]["start_seconds"] == pytest.approx(8.0)
    assert segments[2]["end_seconds"] == pytest.approx(11.0)

    # All missing timestamps -> timestamp_available=False with NULL timestamps
    untimed_only, ts_none = segment_provider_cues(
        [ParsedCue(start_seconds=None, end_seconds=None, text="Only plain text.")]
    )
    assert ts_none is False
    assert untimed_only[0]["start_seconds"] is None
    assert untimed_only[0]["end_seconds"] is None

