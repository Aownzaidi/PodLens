"""Phase 1 page-load performance guards.

These lock in the three things the Phase 1 changes are supposed to achieve, so a
later refactor cannot quietly undo them:

1. **Query counts.** Each read endpoint issues no more SQL round-trips than it
   does today. Against the deployed Supabase instance every round-trip costs
   ~150-210 ms, so a regression here is measured in seconds, not microseconds.
2. **Identical responses.** Moving comment filtering, counting and paging from
   Python into SQL must not change a single byte of the response, including the
   LIKE-escaping edge cases.
3. **Per-user isolation.** The resolver that now loads the ``videos`` row once
   and reuses it for both the ownership check and transcript resolution must
   still return 404 for a video owned by somebody else.

The counts are upper bounds, not exact values: a change that *removes* queries
passes. Each bound is the measured count plus zero slack, so dropping a query
requires updating the number deliberately.
"""
from __future__ import annotations

import base64
import json
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from itsdangerous import TimestampSigner
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import get_settings
from app.database import repository
from app.database.connection import get_db
from app.main import app
from app.models.database_models import (
    AnalysisResult,
    AnalysisStatus,
    Base,
    Comment,
    CommentAnalysis,
    SentimentLabel,
    User,
    UserVideo,
    Video,
)
from app.services import report_service


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class _QueryCounter:
    """Count SQL statements on one engine, ignoring transaction control."""

    _IGNORED = ("BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "RELEASE", "PRAGMA")

    def __init__(self, engine):
        self.engine = engine
        self.statements: list[str] = []

        @event.listens_for(engine, "before_cursor_execute")
        def _before(conn, cursor, statement, params, context, executemany):
            if not statement.lstrip().upper().startswith(self._IGNORED):
                self.statements.append(statement)

        self._listener = _before

    def reset(self) -> None:
        self.statements.clear()

    def __len__(self) -> int:
        return len(self.statements)

    def table_counts(self) -> dict[str, int]:
        import re

        out: dict[str, int] = {}
        for s in self.statements:
            m = re.search(r"\bFROM\s+([A-Za-z_\"]+)", s, re.I)
            if m:
                t = m.group(1).strip('"')
                out[t] = out.get(t, 0) + 1
        return out


@pytest.fixture()
def env(monkeypatch):
    """In-memory app + a session factory sharing one engine, with a query counter."""
    monkeypatch.setattr("app.main.init_db", lambda: None)
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    SessionFactory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    def _override_get_db():
        db = SessionFactory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    counter = _QueryCounter(engine)
    with TestClient(app) as client:
        yield client, SessionFactory, counter
    app.dependency_overrides.clear()


def _sign_in(client: TestClient, user_id: int) -> None:
    payload = base64.b64encode(json.dumps({"user_id": user_id}).encode())
    client.cookies.set(
        "podlens_session",
        TimestampSigner(get_settings().resolved_secret_key()).sign(payload).decode(),
    )


def _seed_comments(SessionFactory, *, owner_id: int | None = None, n: int = 25):
    """A video with an analysis and a spread of spam/sentiment/search fixtures."""
    now = datetime.now(timezone.utc)
    with SessionFactory() as db:
        video = Video(
            video_id="PerfVid0001",
            url="https://www.youtube.com/watch?v=PerfVid0001",
            title="Perf Episode",
            channel_title="Perf Channel",
            collected_at=now,
        )
        db.add(video)
        db.flush()

        important: list[int] = []
        for i in range(n):
            # Deliberate awkward text: a literal % and _ so LIKE escaping is exercised.
            text = {
                0: "Loved this 100% great episode",
                1: "buy_now cheap followers",
                2: "This was a neutral take",
            }.get(i % 3, f"Ordinary comment number {i}")
            c = Comment(
                video_id=video.id,
                youtube_comment_id=f"yc{i}",
                original_text=text,
                processed_text=text.lower(),
                author_display_name=f"Author {i}",
                like_count=i,
                published_at=now,
                collected_at=now,
            )
            db.add(c)
            db.flush()
            is_spam = (i % 3) == 1
            label = None if is_spam else (
                SentimentLabel.POSITIVE if (i % 3) == 0 else SentimentLabel.NEUTRAL
            )
            db.add(
                CommentAnalysis(
                    comment_id=c.id,
                    is_spam=is_spam,
                    spam_confidence=0.9,
                    sentiment_label=label,
                    sentiment_confidence=None if label is None else 0.8,
                    is_important=(i < 3),
                    importance_score=float(n - i),
                )
            )
            if i < 3:
                important.append(int(c.id))

        analysis = AnalysisResult(
            video_id=video.id,
            user_id=owner_id,
            status=AnalysisStatus.COMPLETED,
            total_comments_collected=n,
            total_comments_analyzed=n,
            spam_count=len([i for i in range(n) if i % 3 == 1]),
            spam_percentage=0.0,
            positive_count=1,
            negative_count=0,
            neutral_count=1,
            important_comment_ids=json.dumps(important),
            created_at=now,
            completed_at=now,
        )
        db.add(analysis)
        db.flush()
        if owner_id is not None:
            db.add(UserVideo(user_id=owner_id, video_id=video.id, created_at=now))
        db.commit()
        return int(analysis.id), int(video.id), video.video_id


def _make_user(SessionFactory, email: str) -> int:
    with SessionFactory() as db:
        u = User(email=email, name=email, is_approved=True, is_admin=False, failed_attempts=0)
        db.add(u)
        db.commit()
        db.refresh(u)
        return int(u.id)


# ---------------------------------------------------------------------------
# 1. Query counts
# ---------------------------------------------------------------------------

# Measured after the Phase 1 duplicate-query fix. The remaining duplicate reads
# of videos/comments/transcript_segments live inside run reconstruction and the
# currentness check, which Phase 1 deliberately does not touch.
MAX_QUERIES = {
    # analysis_results (access check, reused) + one page query carrying its own
    # total via count(*) OVER (). A second COUNT appears only on an empty page.
    "comments_page": 2,
    # analysis_results + important comments fetched by id
    "dashboard": 2,
    "report": 2,
    # videos + comment counts + latest analysis per video
    "history": 3,
}


@pytest.mark.parametrize("name", sorted(MAX_QUERIES))
def test_read_endpoints_stay_within_their_query_budget(env, name):
    client, SessionFactory, counter = env
    analysis_id, _video_pk, _vid = _seed_comments(SessionFactory)

    paths = {
        "comments_page": f"/api/analysis/{analysis_id}/comments?page=1&page_size=10",
        "dashboard": f"/api/analysis/{analysis_id}/dashboard",
        "report": f"/api/analysis/{analysis_id}/report",
        "history": "/api/history",
    }
    path = paths[name]

    client.get(path)  # warm any lazy imports
    counter.reset()
    response = client.get(path)

    assert response.status_code == 200, response.text
    assert len(counter) <= MAX_QUERIES[name], (
        f"{name} issued {len(counter)} queries (budget {MAX_QUERIES[name]}). "
        f"Per table: {counter.table_counts()}. Every extra query is a full "
        f"round-trip to Supabase in production.\n"
        + "\n".join(counter.statements)
    )


def test_comments_page_does_not_scale_its_query_count_with_page_size(env):
    """The SQL path issues the same number of queries for 1 row as for 100."""
    client, SessionFactory, counter = env
    analysis_id, _, _ = _seed_comments(SessionFactory, n=40)

    client.get(f"/api/analysis/{analysis_id}/comments?page=1&page_size=1")
    counter.reset()
    client.get(f"/api/analysis/{analysis_id}/comments?page=1&page_size=1")
    small = len(counter)

    counter.reset()
    client.get(f"/api/analysis/{analysis_id}/comments?page=1&page_size=100")
    large = len(counter)

    assert small == large, f"query count varied with page size: {small} vs {large}"


def test_dashboard_does_not_load_every_comment_for_the_video(env):
    """The dashboard renders 3 important comments; it must not SELECT all 40."""
    client, SessionFactory, counter = env
    analysis_id, _, _ = _seed_comments(SessionFactory, n=40)

    client.get(f"/api/analysis/{analysis_id}/dashboard")
    counter.reset()
    response = client.get(f"/api/analysis/{analysis_id}/dashboard")

    assert response.status_code == 200
    assert len(response.json()["important_comments"]) == 3
    comment_queries = [s for s in counter.statements if "FROM comments" in s]
    assert comment_queries, "expected the important comments to be fetched"
    # A pure COUNT over comments names the table but selects no comment column,
    # so it transfers one number however many comments the video has. The rule
    # this test exists for is about queries that actually load comment *rows*:
    # those are the ones that must name their ids. `original_text` is in every
    # such query (the dashboard reads it) and in no count.
    row_queries = [s for s in comment_queries if "comments.original_text" in s]
    assert row_queries, "expected the important comments to be fetched"
    for sql in row_queries:
        assert "IN (" in sql.replace("in (", "IN ("), (
            "the dashboard should fetch important comments by id, not scan the "
            f"whole video's comments:\n{sql}"
        )


# ---------------------------------------------------------------------------
# 2. Identical responses: SQL filtering == the previous in-Python filtering
# ---------------------------------------------------------------------------

FILTERS = [
    {},
    {"spam": "spam"},
    {"spam": "not_spam"},
    {"sentiment": "positive"},
    {"sentiment": "neutral"},
    {"sentiment": "negative"},
    {"search": "Loved"},
    {"search": "loved"},            # case-insensitive, as `in text.lower()` was
    {"search": "100%"},             # literal %, must not act as a wildcard
    {"search": "buy_now"},          # literal _, must not match "buyXnow"
    {"search": "   Loved   "},      # stripped before matching
    {"search": "no such substring"},
    {"spam": "not_spam", "sentiment": "positive", "search": "Loved"},
]


@pytest.mark.parametrize("params", FILTERS, ids=lambda p: json.dumps(p, sort_keys=True))
def test_sql_comment_filtering_matches_the_python_implementation(env, params):
    """`get_comments_page` must select exactly what `filter_comments` selected."""
    client, SessionFactory, _ = env
    analysis_id, video_pk, _ = _seed_comments(SessionFactory, n=40)

    with SessionFactory() as db:
        every = repository.get_comments_for_video(db, video_pk)
        expected = report_service.filter_comments(
            every,
            spam_filter=params.get("spam"),
            sentiment_filter=params.get("sentiment"),
            search=params.get("search"),
        )
        expected_ids = sorted(c.id for c in expected)

        rows, total = repository.get_comments_page(
            db,
            video_pk,
            spam_filter=params.get("spam"),
            sentiment_filter=params.get("sentiment"),
            search=params.get("search"),
            limit=1000,
            offset=0,
        )

    assert total == len(expected_ids), (
        f"total mismatch for {params}: SQL {total} vs Python {len(expected_ids)}"
    )
    assert sorted(r.id for r in rows) == expected_ids, f"row mismatch for {params}"


@pytest.mark.parametrize("params", FILTERS, ids=lambda p: json.dumps(p, sort_keys=True))
def test_comments_endpoint_response_shape_is_unchanged(env, params):
    client, SessionFactory, _ = env
    analysis_id, video_pk, _ = _seed_comments(SessionFactory, n=40)

    query = {"page": 1, "page_size": 100, **params}
    response = client.get(f"/api/analysis/{analysis_id}/comments", params=query)
    assert response.status_code == 200, response.text
    body = response.json()

    assert set(body) == {"items", "total", "page", "page_size"}
    assert body["page"] == 1 and body["page_size"] == 100

    with SessionFactory() as db:
        every = repository.get_comments_for_video(db, video_pk)
        expected = report_service.filter_comments(
            every,
            spam_filter=params.get("spam"),
            sentiment_filter=params.get("sentiment"),
            search=params.get("search"),
        )
    assert body["total"] == len(expected)
    assert [i["id"] for i in body["items"]] == sorted(c.id for c in expected)

    if body["items"]:
        assert set(body["items"][0]) == {
            "id", "original_text", "author_display_name", "like_count",
            "published_at", "is_spam", "is_other_language", "spam_confidence",
            "sentiment_label", "sentiment_confidence", "is_important",
            "importance_score",
        }


def test_comment_paging_is_stable_and_non_overlapping(env):
    """Walking pages must cover every row exactly once (explicit ORDER BY)."""
    client, SessionFactory, _ = env
    analysis_id, _, _ = _seed_comments(SessionFactory, n=40)

    seen: list[int] = []
    for page in (1, 2, 3, 4, 5):
        body = client.get(
            f"/api/analysis/{analysis_id}/comments?page={page}&page_size=10"
        ).json()
        seen.extend(i["id"] for i in body["items"])
        total = body["total"]

    assert len(seen) == total == 40
    assert len(set(seen)) == 40, "pages overlapped: unstable ordering"
    assert seen == sorted(seen), "pages were not returned in a stable order"


def test_offset_beyond_total_returns_empty_page_with_real_total(env):
    client, SessionFactory, _ = env
    analysis_id, _, _ = _seed_comments(SessionFactory, n=12)

    body = client.get(f"/api/analysis/{analysis_id}/comments?page=99&page_size=10").json()
    assert body["items"] == []
    assert body["total"] == 12


# ---------------------------------------------------------------------------
# 3. Per-user isolation survives the shared video/transcript resolver
# ---------------------------------------------------------------------------


@pytest.mark.real_auth
def test_other_users_video_is_404_on_alignment_and_timeline(env):
    """The single-SELECT resolver must keep returning 404 for someone else's video."""
    client, SessionFactory, _ = env
    owner = _make_user(SessionFactory, "owner@podlens.local")
    intruder = _make_user(SessionFactory, "intruder@podlens.local")
    _analysis_id, _video_pk, vid = _seed_comments(SessionFactory, owner_id=owner)

    _sign_in(client, intruder)
    for path in (
        f"/api/videos/{vid}/comment-alignment",
        f"/api/videos/{vid}/comment-alignment/matches?limit=10&offset=0",
        f"/api/videos/{vid}/sentiment-timeline",
    ):
        r = client.get(path)
        assert r.status_code == 404, (
            f"{path} leaked another user's video (HTTP {r.status_code}): {r.text}"
        )


@pytest.mark.real_auth
def test_another_users_analysed_video_is_not_in_my_videos(env):
    """My videos is per user: a Discover summary is shared, an analysis is not.

    The direct-link half of this is
    `test_other_users_video_is_404_on_alignment_and_timeline` above.
    """
    client, SessionFactory, _ = env
    owner = _make_user(SessionFactory, "listowner@podlens.local")
    intruder = _make_user(SessionFactory, "listintruder@podlens.local")
    _analysis_id, _video_pk, vid = _seed_comments(SessionFactory, owner_id=owner)

    _sign_in(client, owner)
    mine = client.get("/api/history")
    assert mine.status_code == 200
    assert [item["video_id"] for item in mine.json()] == [vid]

    client.cookies.clear()
    _sign_in(client, intruder)
    theirs = client.get("/api/history")
    assert theirs.status_code == 200
    assert theirs.json() == [], "another user's analysed video showed up in My videos"


@pytest.mark.real_auth
def test_owner_is_not_locked_out_of_their_own_video(env):
    """The same resolver must not reject the legitimate owner."""
    client, SessionFactory, _ = env
    owner = _make_user(SessionFactory, "owner2@podlens.local")
    _analysis_id, _video_pk, vid = _seed_comments(SessionFactory, owner_id=owner)

    _sign_in(client, owner)
    r = client.get(f"/api/videos/{vid}/comment-alignment")
    # No transcript is seeded, so the owner legitimately gets "no available
    # transcript". The point of this test is that they do NOT get the ownership
    # rejection ("Video '<id>' not found.") that the intruder gets, and never a 403.
    assert r.status_code in (200, 404), r.text
    if r.status_code == 404:
        detail = r.json()["detail"]
        assert detail != f"Video '{vid}' not found.", (
            "the owner was rejected by the ownership check on their own video"
        )
        assert "transcript" in detail.lower(), detail


@pytest.mark.real_auth
def test_signed_out_user_is_rejected_before_any_data_query(env):
    client, SessionFactory, counter = env
    owner = _make_user(SessionFactory, "owner3@podlens.local")
    _analysis_id, _video_pk, vid = _seed_comments(SessionFactory, owner_id=owner)

    client.cookies.clear()
    counter.reset()
    r = client.get(f"/api/videos/{vid}/comment-alignment")

    assert r.status_code == 401, r.text
    assert not any("FROM videos" in s for s in counter.statements), (
        "a signed-out request should not reach the videos table"
    )


def test_the_counts_carried_on_the_analysis_query_match_their_own_filters(env):
    """The dashboard's and report's two counts ride along as scalar subqueries.

    They must still be live and equal to exactly what their filter lists, so they
    are checked against the comments endpoint's own totals for the same filters.
    """
    from app.models.database_models import OTHER_LANGUAGE_MARKER

    client, SessionFactory, counter = env
    analysis_id, video_pk, _ = _seed_comments(SessionFactory, n=40)

    # Turn a few kept comments into other-language ones, so neither count is zero
    # and the two filters really have to disagree about them.
    with SessionFactory() as db:
        kept = [
            c
            for c in repository.get_comments_for_video(db, video_pk)
            if c.analysis and c.analysis.is_spam is False
        ]
        for c in kept[:4]:
            c.analysis.sentiment_model_version = OTHER_LANGUAGE_MARKER
        db.commit()

    listed = {}
    for spam_filter in ("other_language", "not_spam"):
        body = client.get(
            f"/api/analysis/{analysis_id}/comments",
            params={"page": 1, "page_size": 1, "spam": spam_filter},
        ).json()
        listed[spam_filter] = body["total"]

    assert listed["other_language"] == 4
    assert listed["not_spam"] > 0

    for path in (f"/api/analysis/{analysis_id}/dashboard", f"/api/analysis/{analysis_id}/report"):
        body = client.get(path).json()
        assert body["other_language_count"] == listed["other_language"], path
        assert body["not_spam_count"] == listed["not_spam"], path

    # And they stay live: relabel one more comment, with no re-analysis.
    with SessionFactory() as db:
        one = next(
            c
            for c in repository.get_comments_for_video(db, video_pk)
            if c.analysis
            and c.analysis.is_spam is False
            and c.analysis.sentiment_model_version != OTHER_LANGUAGE_MARKER
        )
        one.analysis.sentiment_model_version = OTHER_LANGUAGE_MARKER
        db.commit()

    body = client.get(f"/api/analysis/{analysis_id}/dashboard").json()
    assert body["other_language_count"] == 5
    assert body["not_spam_count"] == listed["not_spam"] - 1
