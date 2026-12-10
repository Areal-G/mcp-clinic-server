"""Connection pool and migrations."""

from __future__ import annotations

import hashlib
import logging
from importlib import resources

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

log = logging.getLogger(__name__)

Conn = AsyncConnection[dict[str, object]]


async def _configure(conn: AsyncConnection[dict[str, object]]) -> None:
    await register_vector_async(conn)
    # The session's zone only affects how Postgres prints and parses times; the code always works in UTC.
    await conn.execute("SET TIME ZONE 'UTC'")
    await conn.commit()


def create_pool(url: str, *, min_size: int = 1, max_size: int = 10) -> AsyncConnectionPool[Conn]:
    """A pool whose connections return rows as dicts and know the vector type. Open it with `await pool.open()`."""
    return AsyncConnectionPool(
        url,
        min_size=min_size,
        max_size=max_size,
        open=False,
        kwargs={"row_factory": dict_row, "autocommit": False},
        configure=_configure,
        name="clinic",
    )


def _migration_files() -> list[tuple[str, str]]:
    folder = resources.files("clinic_mcp") / "migrations"
    files = sorted(entry.name for entry in folder.iterdir() if entry.name.endswith(".sql"))
    return [(name, (folder / name).read_text(encoding="utf-8")) for name in files]


async def migrate(url: str) -> list[str]:
    """Apply the migrations not applied yet, each in its own transaction. Returns the names applied.

    A migration that changed after it was applied is an error: add a new one instead.
    """
    applied: list[str] = []
    async with await AsyncConnection.connect(url, autocommit=False) as conn:
        # One migrator at a time, even when two containers start together. A session lock (not a transaction
        # lock) is held across every migration's own commit, and released when the connection closes.
        await conn.execute("SELECT pg_advisory_lock(hashtext('clinic_mcp.migrate'))")
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            " name text PRIMARY KEY, checksum text NOT NULL, applied_at timestamptz NOT NULL DEFAULT now())"
        )
        cur = await conn.execute("SELECT name, checksum FROM schema_migrations")
        done = {row[0]: row[1] for row in await cur.fetchall()}
        await conn.commit()
        for name, sql in _migration_files():
            checksum = hashlib.sha256(sql.encode()).hexdigest()
            if name in done:
                if done[name] != checksum:
                    raise RuntimeError(f"Migration {name} changed after it was applied. Add a new migration instead.")
                continue
            try:
                await conn.execute(sql.encode())
                await conn.execute("INSERT INTO schema_migrations (name, checksum) VALUES (%s, %s)", (name, checksum))
                await conn.commit()
            except Exception as error:
                await conn.rollback()
                raise RuntimeError(f"Migration {name} failed: {error}") from error
            applied.append(name)
            log.info("Applied migration %s", name)
    return applied
