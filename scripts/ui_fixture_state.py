"""Put the UI test fixture into a specific currentness state for manual checks.

Replaces the long sqlite one-liners the F3 checklist used. It edits ONLY the
disposable UI fixture built by scripts/make_ui_test_db.py, and refuses to touch
podlens.db or anything inside the repository -- the whole point of the fixture is
that manual testing never writes to the live database.

Usage (stop uvicorn first; SQLite WAL makes concurrent edits a bad idea):

    .\\.venv\\Scripts\\python.exe -m scripts.ui_fixture_state --list
    .\\.venv\\Scripts\\python.exe -m scripts.ui_fixture_state --stale rKpltaOMFdc
    .\\.venv\\Scripts\\python.exe -m scripts.ui_fixture_state --unavailable RR2bORcvzKs

--stale        edits one comment's text, so the run's source-comment fingerprint
               no longer matches. The overview then reports currentness "stale"
               with reason "source_comments_or_spam_changed".
--unavailable  deletes every alignment run for the video, with its decisions and
               segment matches. The overview then reports "unavailable" with
               reason "no_alignment_run", and no run_id.

Both are one-way. Rebuild the fixture afterwards:

    .\\.venv\\Scripts\\python.exe -m scripts.make_ui_test_db --force
"""
from __future__ import annotations

import argparse
import sqlite3
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_DB = REPO_ROOT / "podlens.db"
DEFAULT_FIXTURE = Path(tempfile.gettempdir()) / "podlens_ui_test" / "podlens_ui_test.db"

# Appended to a comment's text by --stale, so the edit is identifiable and the
# command is idempotent rather than appending again on every run.
MARKER = " [edited by ui_fixture_state]"


def guard_path(path: Path) -> Path:
    """Refuse anything that is not a disposable fixture outside the repository."""
    resolved = path.resolve()
    if resolved == LIVE_DB.resolve():
        raise SystemExit("REFUSED: that is podlens.db. This script never writes to the live database.")
    if resolved.name == "podlens.db":
        raise SystemExit(f"REFUSED: {resolved} is named podlens.db.")
    if resolved == REPO_ROOT or REPO_ROOT in resolved.parents:
        raise SystemExit(
            f"REFUSED: {resolved} is inside the repository. The UI fixture lives outside it."
        )
    if not resolved.exists():
        raise SystemExit(
            f"Fixture not found at {resolved}.\n"
            "Build it first: .\\.venv\\Scripts\\python.exe -m scripts.make_ui_test_db"
        )
    return resolved


def connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def video_pk(conn: sqlite3.Connection, video_id: str) -> int:
    row = conn.execute("SELECT id FROM videos WHERE video_id = ?", (video_id,)).fetchone()
    if row is None:
        known = [r["video_id"] for r in conn.execute("SELECT video_id FROM videos ORDER BY id")]
        raise SystemExit(f"No video '{video_id}' in the fixture. Available: {known}")
    return int(row["id"])


def list_state(conn: sqlite3.Connection) -> int:
    rows = conn.execute(
        """
        SELECT v.video_id,
               (SELECT COUNT(*) FROM comments c WHERE c.video_id = v.id) AS comments,
               (SELECT COUNT(*) FROM transcripts t WHERE t.video_id = v.id) AS transcripts,
               (SELECT COUNT(*)
                  FROM comment_alignment_runs r
                  JOIN transcripts t2 ON t2.id = r.transcript_id
                 WHERE t2.video_id = v.id AND r.status != 'pending') AS runs
          FROM videos v
         ORDER BY v.id
        """
    ).fetchall()
    print(f"{'video_id':<14}{'comments':>9}{'transcripts':>13}{'runs':>6}")
    for row in rows:
        print(
            f"{row['video_id']:<14}{row['comments']:>9}{row['transcripts']:>13}{row['runs']:>6}"
        )
    return 0


def make_stale(conn: sqlite3.Connection, video_id: str) -> int:
    pk = video_pk(conn, video_id)
    row = conn.execute(
        "SELECT id, original_text FROM comments WHERE video_id = ? ORDER BY id LIMIT 1", (pk,)
    ).fetchone()
    if row is None:
        raise SystemExit(f"'{video_id}' has no comments to edit.")
    if str(row["original_text"] or "").endswith(MARKER):
        print(f"'{video_id}' is already marked stale (comment {row['id']}).")
        return 0
    conn.execute(
        "UPDATE comments SET original_text = original_text || ?, "
        "processed_text = COALESCE(processed_text, '') || ? WHERE id = ?",
        (MARKER, MARKER, row["id"]),
    )
    conn.commit()
    print(
        f"Edited comment {row['id']} of '{video_id}'.\n"
        "Expect currentness 'stale', reason 'source_comments_or_spam_changed'."
    )
    return 0


def make_unavailable(conn: sqlite3.Connection, video_id: str) -> int:
    pk = video_pk(conn, video_id)
    transcript_ids = [
        int(r["id"]) for r in conn.execute("SELECT id FROM transcripts WHERE video_id = ?", (pk,))
    ]
    if not transcript_ids:
        raise SystemExit(f"'{video_id}' has no transcripts, so it has no alignment runs.")
    placeholders = ",".join("?" * len(transcript_ids))

    run_ids = [
        int(r["id"])
        for r in conn.execute(
            f"SELECT id FROM comment_alignment_runs WHERE transcript_id IN ({placeholders})",
            transcript_ids,
        )
    ]
    if not run_ids:
        print(f"'{video_id}' already has no alignment runs.")
        return 0

    run_placeholders = ",".join("?" * len(run_ids))
    # Children first: the fixture is created with foreign keys, and this keeps the
    # delete correct even where SQLite is not enforcing them.
    matches = conn.execute(
        f"DELETE FROM comment_alignment_segment_matches WHERE decision_id IN "
        f"(SELECT id FROM comment_alignment_decisions "
        f" WHERE alignment_run_id IN ({run_placeholders}))",
        run_ids,
    ).rowcount
    decisions = conn.execute(
        f"DELETE FROM comment_alignment_decisions WHERE alignment_run_id IN ({run_placeholders})",
        run_ids,
    ).rowcount
    runs = conn.execute(
        f"DELETE FROM comment_alignment_runs WHERE id IN ({run_placeholders})", run_ids
    ).rowcount
    conn.commit()
    print(
        f"Deleted {runs} run(s), {decisions} decision(s), {matches} segment match(es) "
        f"for '{video_id}'.\n"
        "Expect currentness 'unavailable', reason 'no_alignment_run', and no accounting panel."
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Put the disposable UI test fixture into a given currentness state.",
    )
    parser.add_argument(
        "--db", type=Path, default=DEFAULT_FIXTURE, help="Fixture path (never podlens.db)."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="Show what the fixture contains.")
    group.add_argument("--stale", metavar="VIDEO_ID", help="Make this video's run stale.")
    group.add_argument(
        "--unavailable", metavar="VIDEO_ID", help="Remove this video's alignment runs."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    path = guard_path(args.db)
    print(f"Fixture: {path}")
    conn = connect(path)
    try:
        if args.list:
            return list_state(conn)
        if args.stale:
            return make_stale(conn, args.stale)
        return make_unavailable(conn, args.unavailable)
    finally:
        conn.close()


if __name__ == "__main__":  # pragma: no cover
    # SystemExit("message") raised by the guards prints to stderr and exits 1.
    raise SystemExit(main())
