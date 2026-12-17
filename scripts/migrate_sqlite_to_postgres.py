r"""Migrate PodLens data from read-only SQLite (podlens.db) to PostgreSQL (Supabase).

Safety guarantees:
- Opens source SQLite strictly in read-only URI mode (``file:...?mode=ro``).
- Never prints, logs, or exposes database URLs, usernames, or passwords.
- Refuses to write into non-empty target tables unless ``--truncate`` is explicitly passed.
- Runs inside a single PostgreSQL transaction so any error rolls back cleanly.
- Resets all PostgreSQL SERIAL/identity sequences after preserving explicit IDs.

Usage:
    .\.venv\Scripts\python.exe -m scripts.migrate_sqlite_to_postgres --dry-run
    .\.venv\Scripts\python.exe -m scripts.migrate_sqlite_to_postgres
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from sqlalchemy import Boolean, DateTime, Enum, Float, Integer, LargeBinary, Table, create_engine, inspect, text

from app.config import normalize_database_url
from app.models.database_models import Base

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SQLITE_PATH = REPO_ROOT / "podlens.db"
EXPECTED_ALEMBIC_HEAD = "9c70c69300a4"


def _file_fingerprint(path: Path) -> tuple[int, str]:
    data = path.read_bytes()
    return len(data), hashlib.sha256(data).hexdigest()


def _resolve_target_postgres_url(explicit_url: str | None) -> str:
    if explicit_url and explicit_url.strip():
        return normalize_database_url(explicit_url)
    env_url = (os.environ.get("TEST_POSTGRES_URL") or "").strip()
    if env_url:
        return normalize_database_url(env_url)
    file_vals = dotenv_values(REPO_ROOT / ".env")
    file_url = (file_vals.get("TEST_POSTGRES_URL") or "").strip()
    if file_url:
        return normalize_database_url(file_url)
    raise RuntimeError(
        "Target PostgreSQL URL not provided. Pass --target-url or set TEST_POSTGRES_URL in .env."
    )


def _as_utc_datetime(raw: Any) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.replace(tzinfo=timezone.utc) if raw.tzinfo is None else raw.astimezone(timezone.utc)
    s = str(raw).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _as_enum_value(col_type: Enum, raw: Any) -> Any:
    if raw is None:
        return None
    enum_cls = getattr(col_type, "enum_class", None)
    if enum_cls is None:
        return str(raw)
    if isinstance(raw, enum_cls):
        return raw
    text_val = str(raw).strip()
    try:
        return enum_cls(text_val)
    except ValueError:
        pass
    try:
        return enum_cls[text_val]
    except KeyError:
        pass
    lowered = text_val.lower()
    for member in enum_cls:
        if str(member.value).lower() == lowered or member.name.lower() == lowered:
            return member
    raise ValueError(f"Unsupported enum value {raw!r} for {enum_cls.__name__}.")


def _convert_row_for_table(table: Table, raw_row: sqlite3.Row) -> dict[str, Any]:
    converted: dict[str, Any] = {}
    for col in table.columns:
        val = raw_row[col.name]
        col_type = col.type
        if val is None:
            converted[col.name] = None
        elif isinstance(col_type, Boolean):
            converted[col.name] = bool(val)
        elif isinstance(col_type, DateTime):
            converted[col.name] = _as_utc_datetime(val)
        elif isinstance(col_type, Enum):
            converted[col.name] = _as_enum_value(col_type, val)
        elif isinstance(col_type, LargeBinary):
            converted[col.name] = bytes(val)
        elif isinstance(col_type, Integer):
            converted[col.name] = int(val)
        elif isinstance(col_type, Float):
            converted[col.name] = float(val)
        else:
            converted[col.name] = val
    return converted


def _order_rows_for_self_fk(table: Table, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    """Ensure self-referential FK rows insert parent IDs before dependents; defer cycles if any."""
    self_fk_cols = [
        fk.parent.name
        for fk in table.foreign_keys
        if fk.column.table.name == table.name
    ]
    if not self_fk_cols or "id" not in table.c or len(rows) <= 1:
        return rows, {}

    by_id = {int(r["id"]): r for r in rows}
    ordered: list[dict[str, Any]] = []
    inserted: set[int] = set()
    remaining = list(sorted(rows, key=lambda r: int(r["id"])))

    while remaining:
        progressed = False
        next_remaining: list[dict[str, Any]] = []
        for row in remaining:
            ready = all(
                row[col] is None or int(row[col]) in inserted or int(row[col]) not in by_id
                for col in self_fk_cols
            )
            if ready:
                ordered.append(row)
                inserted.add(int(row["id"]))
                progressed = True
            else:
                next_remaining.append(row)
        if not progressed:
            # Break any residual cycle by nulling self-FKs at insert and restoring via UPDATE
            deferred_updates: dict[int, dict[str, Any]] = {}
            for row in next_remaining:
                row_copy = dict(row)
                deferred_updates[int(row["id"])] = {c: row[c] for c in self_fk_cols if row[c] is not None}
                for c in self_fk_cols:
                    row_copy[c] = None
                ordered.append(row_copy)
            return ordered, deferred_updates
        remaining = next_remaining

    return ordered, {}


def _read_sqlite_table_rows(conn: sqlite3.Connection, table: Table) -> list[dict[str, Any]]:
    pk_cols = [c.name for c in table.primary_key.columns]
    order_clause = (
        " ORDER BY " + ", ".join(f'"{c}" ASC' for c in pk_cols)
        if pk_cols
        else ""
    )
    col_list = ", ".join(f'"{c.name}"' for c in table.columns)
    sql = f'SELECT {col_list} FROM "{table.name}"{order_clause}'
    raw_rows = conn.execute(sql).fetchall()
    converted = [_convert_row_for_table(table, row) for row in raw_rows]
    return converted


def _chunked(items: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def run_migration(
    *,
    sqlite_path: Path,
    target_url: str,
    dry_run: bool = False,
    truncate: bool = False,
    batch_size: int = 250,
    expected_alembic_rev: str | None = EXPECTED_ALEMBIC_HEAD,
) -> dict[str, Any]:
    if not sqlite_path.exists():
        raise FileNotFoundError(f"Source SQLite database not found: {sqlite_path}")

    size_before, sha_before = _file_fingerprint(sqlite_path)
    print(f"Source SQLite fingerprint: {size_before} bytes, SHA-256={sha_before}")

    ro_uri = f"file:{sqlite_path.resolve().as_posix()}?mode=ro"
    sqlite_conn = sqlite3.connect(ro_uri, uri=True)
    sqlite_conn.row_factory = sqlite3.Row

    pg_engine = create_engine(target_url, future=True)
    try:
        if pg_engine.dialect.name != "postgresql":
            raise RuntimeError(
                f"Expected PostgreSQL target dialect, got {pg_engine.dialect.name!r}."
            )

        sorted_tables = list(Base.metadata.sorted_tables)
        if len(sorted_tables) != 21:
            raise RuntimeError(f"Expected 21 metadata tables, found {len(sorted_tables)}.")

        # 1. Read & convert all source rows strictly read-only in FK order
        sqlite_tables = {
            r[0]
            for r in sqlite_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        missing_src = [t.name for t in sorted_tables if t.name not in sqlite_tables]
        if missing_src:
            raise RuntimeError(f"Source SQLite missing tables: {missing_src}")

        source_data: dict[str, list[dict[str, Any]]] = {}
        deferred_self_fks: dict[str, dict[int, dict[str, Any]]] = {}
        for table in sorted_tables:
            rows = _read_sqlite_table_rows(sqlite_conn, table)
            ordered_rows, deferred = _order_rows_for_self_fk(table, rows)
            source_data[table.name] = ordered_rows
            if deferred:
                deferred_self_fks[table.name] = deferred

        # 2. Check target schema, Alembic revision, and current row counts
        pg_insp = inspect(pg_engine)
        pg_table_names = set(pg_insp.get_table_names(schema="public"))
        missing_pg = [t.name for t in sorted_tables if t.name not in pg_table_names]
        if missing_pg:
            raise RuntimeError(f"Target PostgreSQL missing tables (run alembic upgrade head): {missing_pg}")

        with pg_engine.connect() as conn:
            alembic_rev = None
            if "alembic_version" in pg_table_names:
                alembic_rev = conn.execute(
                    text('SELECT version_num FROM "alembic_version"')
                ).scalar()
            if expected_alembic_rev and alembic_rev != expected_alembic_rev:
                raise RuntimeError(
                    f"Target Alembic revision {alembic_rev!r} != expected {expected_alembic_rev!r}."
                )

            existing_counts = {
                t.name: int(conn.execute(text(f'SELECT COUNT(*) FROM "{t.name}"')).scalar() or 0)
                for t in sorted_tables
            }

        non_empty = {name: cnt for name, cnt in existing_counts.items() if cnt > 0}
        if non_empty and not truncate:
            raise RuntimeError(
                "Target PostgreSQL tables are not empty (pass --truncate to clear before migration): "
                f"{non_empty}"
            )

        print(f"\nTarget PostgreSQL alembic_version={alembic_rev!r}, mode={'DRY-RUN' if dry_run else 'LIVE'}")
        print(f"{'Order':>5}  {'Table':<36} {'SQLite':>8} {'PG_Before':>10}")
        print("-" * 64)
        for idx, table in enumerate(sorted_tables, start=1):
            print(
                f"{idx:>5}  {table.name:<36} "
                f"{len(source_data[table.name]):>8} {existing_counts[table.name]:>10}"
            )

        if dry_run:
            size_after, sha_after = _file_fingerprint(sqlite_path)
            assert (size_before, sha_before) == (size_after, sha_after)
            return {
                "dry_run": True,
                "alembic_version": alembic_rev,
                "source_counts": {t.name: len(source_data[t.name]) for t in sorted_tables},
                "target_counts_before": existing_counts,
                "target_counts_after": existing_counts,
                "sequences": {},
                "sqlite_fingerprint_unchanged": True,
            }

        # 3. Execute atomic PostgreSQL migration transaction
        sequences: dict[str, dict[str, Any]] = {}
        with pg_engine.begin() as pg_conn:
            pg_conn.execute(text("SET TIME ZONE 'UTC'"))

            if truncate and non_empty:
                rev_names = ", ".join(f'"{t.name}"' for t in reversed(sorted_tables))
                pg_conn.execute(text(f"TRUNCATE TABLE {rev_names} RESTART IDENTITY CASCADE"))

            for table in sorted_tables:
                rows = source_data[table.name]
                if not rows:
                    continue
                for batch in _chunked(rows, max(1, int(batch_size))):
                    pg_conn.execute(table.insert(), batch)

                deferred = deferred_self_fks.get(table.name)
                if deferred:
                    for row_id, cols in deferred.items():
                        pg_conn.execute(
                            table.update().where(table.c.id == row_id).values(**cols)
                        )

            # 4. Reset SERIAL/identity sequences for every table with an 'id' PK sequence
            for table in sorted_tables:
                pk_cols = list(table.primary_key.columns)
                if len(pk_cols) != 1 or pk_cols[0].name != "id":
                    continue
                seq_name = pg_conn.execute(
                    text("SELECT pg_get_serial_sequence(:tbl, 'id')"),
                    {"tbl": f"public.{table.name}"},
                ).scalar()
                if not seq_name:
                    continue
                stats_row = pg_conn.execute(
                    text(f'SELECT COALESCE(MAX(id), 1), (MAX(id) IS NOT NULL) FROM "{table.name}"')
                ).first()
                max_val = int(stats_row[0])
                is_called = bool(stats_row[1])
                pg_conn.execute(
                    text("SELECT setval(:seq, :val, :called)"),
                    {"seq": seq_name, "val": max_val, "called": is_called},
                )
                sequences[table.name] = {
                    "sequence": seq_name,
                    "setval": max_val,
                    "is_called": is_called,
                }

        # 5. Post-commit count verification
        with pg_engine.connect() as conn:
            target_after = {
                t.name: int(conn.execute(text(f'SELECT COUNT(*) FROM "{t.name}"')).scalar() or 0)
                for t in sorted_tables
            }

        mismatches = {
            t.name: (len(source_data[t.name]), target_after[t.name])
            for t in sorted_tables
            if len(source_data[t.name]) != target_after[t.name]
        }
        if mismatches:
            raise RuntimeError(f"Post-migration count mismatch: {mismatches}")

        size_after, sha_after = _file_fingerprint(sqlite_path)
        if (size_before, sha_before) != (size_after, sha_after):
            raise RuntimeError("Source SQLite file fingerprint changed unexpectedly!")

        print("\nSequence resets (setval):")
        for tbl_name, seq_info in sequences.items():
            print(
                f"  {tbl_name:<36} {seq_info['sequence']} -> "
                f"val={seq_info['setval']}, is_called={seq_info['is_called']}"
            )

        print("\nMigration committed and verified. All 21 table counts match 100%.")
        return {
            "dry_run": False,
            "alembic_version": alembic_rev,
            "source_counts": {t.name: len(source_data[t.name]) for t in sorted_tables},
            "target_counts_after": target_after,
            "sequences": sequences,
            "sqlite_fingerprint_unchanged": True,
        }
    finally:
        sqlite_conn.close()
        pg_engine.dispose()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Migrate PodLens SQLite data (read-only) to Supabase PostgreSQL."
    )
    parser.add_argument(
        "--sqlite-path",
        type=Path,
        default=DEFAULT_SQLITE_PATH,
        help="Path to source SQLite database (opened read-only; defaults to podlens.db).",
    )
    parser.add_argument(
        "--target-url",
        default=None,
        help="Optional target PostgreSQL URL (defaults to TEST_POSTGRES_URL in env/.env).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate source data, conversion, and target schema without writing.",
    )
    parser.add_argument(
        "--truncate",
        action="store_true",
        help="Explicitly truncate non-empty target tables before inserting.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=250,
        help="Insert batch size (default: 250).",
    )
    args = parser.parse_args(argv)

    target_url = _resolve_target_postgres_url(args.target_url)
    run_migration(
        sqlite_path=args.sqlite_path,
        target_url=target_url,
        dry_run=args.dry_run,
        truncate=args.truncate,
        batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
