"""Phase 2 page-load performance guards.

Covers the four behaviours Phase 2 introduces that a later change could silently
undo:

1. ``limit``/``page_size`` accept 500, so a typical run and comment set arrive in
   one request instead of several.
2. ``include_currentness=false`` skips the currentness check and reports null --
   never a guessed "current_verified".
3. Sharing already-loaded rows between run reconstruction and the currentness
   check (``RequestRowCache``) leaves the overview and matches responses byte-for
   -byte identical.
4. Per-user isolation is unaffected by all of the above.

Reuses the alignment API fixtures, which build a file-backed SQLite database in
tmp_path. Nothing here can reach Supabase: tests/conftest.py pins DATABASE_URL to
sqlite:///:memory: before the first app import, and these fixtures override
get_db with their own SQLite engine.
"""
from __future__ import annotations

import base64
import json
import time

import pytest
from itsdangerous import TimestampSigner

from app.config import get_settings
from app.models.database_models import User, UserVideo, Video

from tests.test_comment_alignment_api import (  # noqa: F401 - fixtures by import
    _VID,
    _seed_video,
    api_env,
)


def _sign_in(client, user_id: int) -> None:
    """Replace the session cookie. Clearing first matters: setting a second
    podlens_session without clearing leaves both on the jar and the server reads
    the earlier one, so a switch of account would silently not take effect."""
    client.cookies.clear()
    payload = base64.b64encode(json.dumps({"user_id": int(user_id)}).encode())
    client.cookies.set(
        "podlens_session",
        TimestampSigner(get_settings().resolved_secret_key()).sign(payload).decode(),
    )


def _make_owner_and_intruder(SessionFactory, tag: str):
    """Two approved accounts; the first owns _VID. Returns (owner_id, intruder_id)."""
    with SessionFactory() as db:
        owner = User(email=f"own_{tag}@podlens.local", name="own", is_approved=True,
                     is_admin=False, failed_attempts=0)
        intruder = User(email=f"int_{tag}@podlens.local", name="int", is_approved=True,
                        is_admin=False, failed_attempts=0)
        db.add_all([owner, intruder])
        db.commit()
        db.refresh(owner)
        db.refresh(intruder)
        video_pk = int(db.query(Video).filter(Video.video_id == _VID).one().id)
        db.add(UserVideo(user_id=int(owner.id), video_id=video_pk))
        db.commit()
        return int(owner.id), int(intruder.id)


#: lifecycle_status values that mean the run is still going. Kept in step with
#: PodLensAlignment.IN_FLIGHT_STATUSES in frontend/js/alignment.js.
_IN_FLIGHT = {"queued", "running", "cancellation_requested", "accepted", "active", "pending"}


def _run_alignment(client, video_id=_VID, timeout_seconds=20.0):
    """Produce one *completed* alignment run, then return its overview.

    POST /process returns 202 as soon as the job is accepted, so reading the
    overview straight afterwards can catch a run that is still being written --
    which showed up as an intermittent failure of the matches assertions under
    full-suite ordering. Poll the status endpoint until the run is terminal.
    """
    started = client.post(f"/api/videos/{video_id}/comment-alignment/process", json={})
    assert started.status_code in (200, 202), started.text

    deadline = time.monotonic() + timeout_seconds
    last = None
    while time.monotonic() < deadline:
        status = client.get(f"/api/videos/{video_id}/comment-alignment/status")
        assert status.status_code == 200, status.text
        last = status.json().get("lifecycle_status")
        if last not in _IN_FLIGHT:
            break
        time.sleep(0.05)
    else:  # pragma: no cover - only on a genuinely stuck worker
        raise AssertionError(
            f"alignment for {video_id} did not finish within {timeout_seconds}s "
            f"(last lifecycle_status={last!r})"
        )

    overview = client.get(f"/api/videos/{video_id}/comment-alignment")
    assert overview.status_code == 200, overview.text
    return overview.json()


# ---------------------------------------------------------------------------
# 1. limit / page_size accept 500
# ---------------------------------------------------------------------------


def test_matches_limit_accepts_500_and_rejects_501(api_env):
    client, SessionFactory, _, _ = api_env
    _seed_video(SessionFactory)
    _run_alignment(client)

    ok = client.get(f"/api/videos/{_VID}/comment-alignment/matches", params={"limit": 500})
    assert ok.status_code == 200, ok.text
    assert ok.json()["limit"] == 500

    too_big = client.get(
        f"/api/videos/{_VID}/comment-alignment/matches", params={"limit": 501}
    )
    assert too_big.status_code == 422


def test_matches_default_limit_is_unchanged(api_env):
    """Raising the ceiling must not change what an unparameterised call returns."""
    client, SessionFactory, _, _ = api_env
    _seed_video(SessionFactory)
    _run_alignment(client)

    resp = client.get(f"/api/videos/{_VID}/comment-alignment/matches")
    assert resp.status_code == 200, resp.text
    assert resp.json()["limit"] == 50


def test_one_request_returns_every_decision_at_limit_500(api_env):
    client, SessionFactory, _, _ = api_env
    _seed_video(SessionFactory, num_comments=4)
    _run_alignment(client)

    body = client.get(
        f"/api/videos/{_VID}/comment-alignment/matches",
        params={"limit": 500, "offset": 0},
    ).json()
    assert len(body["items"]) == body["total"], "a 500-row page should not need a second request"


# ---------------------------------------------------------------------------
# 2. include_currentness=false
# ---------------------------------------------------------------------------


def test_include_currentness_false_returns_null_not_current_verified(api_env):
    client, SessionFactory, _, _ = api_env
    _seed_video(SessionFactory)
    _run_alignment(client)

    body = client.get(
        f"/api/videos/{_VID}/comment-alignment/matches",
        params={"include_currentness": "false"},
    ).json()

    assert body["currentness_status"] is None, (
        "an un-run check must be reported as null, never as a status value"
    )
    assert body["currentness_status"] != "current_verified"


def test_include_currentness_defaults_to_true(api_env):
    client, SessionFactory, _, _ = api_env
    _seed_video(SessionFactory)
    _run_alignment(client)

    default = client.get(f"/api/videos/{_VID}/comment-alignment/matches").json()
    explicit = client.get(
        f"/api/videos/{_VID}/comment-alignment/matches",
        params={"include_currentness": "true"},
    ).json()

    assert default["currentness_status"] is not None
    assert default["currentness_status"] == explicit["currentness_status"]


def test_include_currentness_false_changes_nothing_but_the_status(api_env):
    """Skipping the check must not alter the rows, the run, or the total."""
    client, SessionFactory, _, _ = api_env
    _seed_video(SessionFactory)
    _run_alignment(client)

    params = {"limit": 500, "offset": 0, "sort_by": "similarity", "sort_order": "desc"}
    with_check = client.get(
        f"/api/videos/{_VID}/comment-alignment/matches", params=params
    ).json()
    without = client.get(
        f"/api/videos/{_VID}/comment-alignment/matches",
        params={**params, "include_currentness": "false"},
    ).json()

    assert without.pop("currentness_status") is None
    with_check.pop("currentness_status")
    assert without == with_check


@pytest.mark.real_auth
def test_include_currentness_false_still_enforces_ownership(api_env):
    """The cheap path must not become a way around the access check."""
    client, SessionFactory, _, _ = api_env
    _seed_video(SessionFactory)
    owner_id, intruder_id = _make_owner_and_intruder(SessionFactory, "cheap")

    _sign_in(client, owner_id)
    _run_alignment(client)
    owner_ok = client.get(
        f"/api/videos/{_VID}/comment-alignment/matches",
        params={"include_currentness": "false"},
    )
    assert owner_ok.status_code == 200, owner_ok.text

    _sign_in(client, intruder_id)
    r = client.get(
        f"/api/videos/{_VID}/comment-alignment/matches",
        params={"include_currentness": "false"},
    )
    assert r.status_code == 404, f"leaked another user's video: {r.status_code} {r.text}"
    client.cookies.clear()


# ---------------------------------------------------------------------------
# 3. Shared row loading leaves responses identical
# ---------------------------------------------------------------------------


def _strip_volatile(body: dict) -> dict:
    body = dict(body)
    body.pop("generated_at", None)
    return body


def test_overview_and_matches_match_an_unshared_reference_run(api_env, monkeypatch):
    """The shared row cache must not change a single field.

    The reference is the same request with ``RequestRowCache`` disabled, i.e.
    every reader loading its own rows as it did before Phase 2 item 3. Both must
    agree exactly.
    """
    client, SessionFactory, _, _ = api_env
    _seed_video(SessionFactory)
    _run_alignment(client)

    overview_shared = _strip_volatile(
        client.get(f"/api/videos/{_VID}/comment-alignment").json()
    )
    matches_shared = _strip_volatile(
        client.get(
            f"/api/videos/{_VID}/comment-alignment/matches", params={"limit": 500}
        ).json()
    )
    timeline_shared = _strip_volatile(
        client.get(f"/api/videos/{_VID}/sentiment-timeline").json()
    )

    # Disable sharing: every call site then falls back to loading its own rows.
    import app.api.comment_alignment as ca_api
    import app.api.sentiment_timeline as st_api

    monkeypatch.setattr(ca_api, "RequestRowCache", lambda *a, **k: None)
    monkeypatch.setattr(
        "app.database.alignment_repository.RequestRowCache", lambda *a, **k: None
    )
    monkeypatch.setattr(st_api, "RequestRowCache", lambda *a, **k: None, raising=False)

    overview_unshared = _strip_volatile(
        client.get(f"/api/videos/{_VID}/comment-alignment").json()
    )
    matches_unshared = _strip_volatile(
        client.get(
            f"/api/videos/{_VID}/comment-alignment/matches", params={"limit": 500}
        ).json()
    )
    timeline_unshared = _strip_volatile(
        client.get(f"/api/videos/{_VID}/sentiment-timeline").json()
    )

    assert overview_shared == overview_unshared, "overview changed when rows were shared"
    assert matches_shared == matches_unshared, "matches changed when rows were shared"
    assert timeline_shared == timeline_unshared, "timeline changed when rows were shared"


def test_repeated_reads_are_stable(api_env):
    """Two identical reads in a row must agree (the cache is per-request only)."""
    client, SessionFactory, _, _ = api_env
    _seed_video(SessionFactory)
    _run_alignment(client)

    first = _strip_volatile(client.get(f"/api/videos/{_VID}/comment-alignment").json())
    second = _strip_volatile(client.get(f"/api/videos/{_VID}/comment-alignment").json())
    assert first == second


# ---------------------------------------------------------------------------
# 4. Cross-user isolation
# ---------------------------------------------------------------------------


@pytest.mark.real_auth
@pytest.mark.parametrize(
    "suffix",
    [
        "/comment-alignment",
        "/comment-alignment/matches?limit=500",
        "/comment-alignment/matches?limit=500&include_currentness=false",
        "/sentiment-timeline",
    ],
)
def test_other_users_video_is_404_across_phase2_paths(api_env, suffix):
    client, SessionFactory, _, _ = api_env
    _seed_video(SessionFactory)
    owner_id, intruder_id = _make_owner_and_intruder(
        SessionFactory, f"iso{abs(hash(suffix)) % 9999}"
    )

    # Build a completed run as the owner first: without one these endpoints 404
    # for everyone, which would make the assertion pass for the wrong reason.
    _sign_in(client, owner_id)
    _run_alignment(client)
    owner_view = client.get(f"/api/videos/{_VID}{suffix}")
    assert owner_view.status_code == 200, f"owner blocked from own video: {owner_view.text}"

    _sign_in(client, intruder_id)
    r = client.get(f"/api/videos/{_VID}{suffix}")
    assert r.status_code == 404, f"{suffix} leaked another user's video: {r.status_code}"
    client.cookies.clear()


# ---------------------------------------------------------------------------
# A run larger than the old 100-row cap arrives whole
# ---------------------------------------------------------------------------


def test_a_run_over_one_hundred_decisions_is_returned_whole(api_env):
    """Regression: get_alignment_decisions_page capped at 100 while the route
    accepted 500, so a 197-decision run reported "56 of 100 comments"."""
    client, SessionFactory, _, _ = api_env
    _seed_video(SessionFactory, num_comments=140)
    overview = _run_alignment(client)

    body = client.get(
        f"/api/videos/{_VID}/comment-alignment/matches",
        params={"limit": 500, "offset": 0, "include_currentness": "false"},
    ).json()

    assert body["total"] > 100, f"seed produced only {body['total']} decisions"
    assert len(body["items"]) == body["total"], (
        f"a 500-row page returned {len(body['items'])} of {body['total']} decisions"
    )

    # ...and the rows add up to exactly what the status strip above them reports.
    # decision_status carries the match KIND, so every matched_* value counts as
    # matched, exactly as the strip's own tally does.
    counted = {"matched": 0, "unmatched": 0, "excluded": 0, "failed": 0, "other": 0}
    for item in body["items"]:
        status = item["decision_status"]
        if status.startswith("matched_"):
            counted["matched"] += 1
        elif status in counted:
            counted[status] += 1
        else:
            counted["other"] += 1
    assert counted["matched"] == overview["matched_comments"]
    assert counted["unmatched"] == overview["unmatched_comments"]
    assert counted["excluded"] == overview["excluded_comments"]
    assert counted["failed"] == overview["failed_comments"]
    assert body["total"] == sum(counted.values())


def test_the_repository_page_cap_matches_the_endpoint_ceiling(api_env):
    """The two used to drift: the route said 500, the SQL said 100."""
    from app.database.alignment_repository import MAX_DECISIONS_PAGE_SIZE

    client, _, _, _ = api_env
    schema = client.get("/openapi.json").json()
    params = schema["paths"]["/api/videos/{video_id}/comment-alignment/matches"]["get"][
        "parameters"
    ]
    limit = next(p for p in params if p["name"] == "limit")
    assert limit["schema"]["maximum"] == MAX_DECISIONS_PAGE_SIZE
