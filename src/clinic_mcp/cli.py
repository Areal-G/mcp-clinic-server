"""Command line: `clinic-mcp <command>`.

Owner commands (schema, data, keys) use OWNER_DATABASE_URL; the server itself uses DATABASE_URL (clinic_app).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import logging
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from psycopg import AsyncConnection, sql
from psycopg.rows import dict_row

from clinic_mcp import auth, knowledge
from clinic_mcp.db import migrate
from clinic_mcp.embeddings import Embedder
from clinic_mcp.seed import is_seeded, seed

log = logging.getLogger("clinic_mcp")


def _owner_url(args: argparse.Namespace) -> str:
    url = args.database_url or os.environ.get("OWNER_DATABASE_URL")
    if not url:
        sys.exit("Set OWNER_DATABASE_URL (the database owner, not clinic_app) or pass --database-url.")
    return str(url)


async def _owner(args: argparse.Namespace) -> AsyncConnection[dict[str, object]]:
    from pgvector.psycopg import register_vector_async

    conn = await AsyncConnection.connect(_owner_url(args), row_factory=dict_row)
    await register_vector_async(conn)
    return conn


def _embedder() -> Embedder:
    from clinic_mcp.embeddings import FastEmbedder

    return FastEmbedder(
        os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"), os.environ.get("EMBEDDING_CACHE_DIR") or None
    )


async def cmd_migrate(args: argparse.Namespace) -> None:
    applied = await migrate(_owner_url(args))
    print(f"Applied: {', '.join(applied)}" if applied else "Schema is up to date.")


async def cmd_ingest(args: argparse.Namespace) -> None:
    async with await _owner(args) as conn, conn.transaction():
        report = await knowledge.ingest(conn, Path(args.folder), _embedder())
    print(
        f"Documents: {len(report.added)} added, {len(report.updated)} updated, {len(report.unchanged)} unchanged, "
        f"{len(report.removed)} removed."
    )
    for item in report.quarantined:
        print(f"Quarantined (reads like instructions to an AI, never shown to the model): {item}")


async def cmd_seed(args: argparse.Namespace) -> None:
    async with await _owner(args) as conn, conn.transaction():
        if args.if_empty and await is_seeded(conn):
            print("Demo data already present.")
            return
        counts = await seed(conn)
    print("Seeded: " + ", ".join(f"{name} {count}" for name, count in counts.items()))


async def _store_key(
    conn: AsyncConnection[dict[str, object]], key_id: str, digest: bytes, name: str, scopes: list[str], days: int | None
) -> bool:
    """Add a key, or update the name and scopes of a live one with the same secret. Returns False, changing
    nothing, when the key was revoked or the id belongs to another secret: a revoked key never comes back, even
    when deployment re-runs register-key on every start."""
    expires = datetime.now(UTC) + timedelta(days=days) if days else None
    cur = await conn.execute(
        """INSERT INTO api_keys (id, name, secret_sha256, scopes, expires_at) VALUES (%s, %s, %s, %s, %s)
           ON CONFLICT (id) DO UPDATE SET name = excluded.name, scopes = excluded.scopes
            WHERE api_keys.revoked_at IS NULL AND api_keys.secret_sha256 = excluded.secret_sha256""",
        (key_id, name, digest, scopes, expires),
    )
    return cur.rowcount == 1


async def cmd_create_key(args: argparse.Namespace) -> None:
    scopes = auth.parse_scopes(args.scopes)
    new = auth.generate_key()
    async with await _owner(args) as conn, conn.transaction():
        if not await _store_key(conn, new.key_id, new.secret_sha256, args.name, list(scopes), args.expires_days):
            sys.exit("A key with that id already exists; run create-key again.")
    print(f"Created key {new.key_id} ({args.name}) with scopes: {' '.join(scopes)}")
    print("Store it now; it is not shown again:")
    print(new.key)


async def cmd_register_key(args: argparse.Namespace) -> None:
    """Store the hash of a key generated elsewhere (scripts/init-env.sh), read from an environment variable."""
    raw = os.environ.get(args.from_env, "")
    match = auth.KEY_PATTERN.match(raw)
    if not match:
        sys.exit(f"{args.from_env} is not set to a key of the form hfc_<10 chars>_<43 chars>.")
    scopes = auth.parse_scopes(args.scopes)
    async with await _owner(args) as conn, conn.transaction():
        stored = await _store_key(
            conn, match["id"], hashlib.sha256(match["secret"].encode()).digest(), args.name, list(scopes), None
        )
    if not stored:
        sys.exit(
            f"Key {match['id']} was revoked (or its id is taken by another key), so it was not registered. "
            f"Put a new key in {args.from_env} (delete the line and run scripts/init-env.sh)."
        )
    print(f"Registered key {match['id']} ({args.name}): {' '.join(scopes)}")


async def cmd_revoke_key(args: argparse.Namespace) -> None:
    async with await _owner(args) as conn, conn.transaction():
        cur = await conn.execute(
            "UPDATE api_keys SET revoked_at = now() WHERE id = %s AND revoked_at IS NULL", (args.key_id,)
        )
    print("Revoked." if cur.rowcount else "No active key with that id.")


async def cmd_app_role(args: argparse.Namespace) -> None:
    """Let clinic_app sign in, with the password in APP_DB_PASSWORD."""
    password = os.environ.get("APP_DB_PASSWORD")
    if not password:
        sys.exit("Set APP_DB_PASSWORD.")
    async with await _owner(args) as conn, conn.transaction():
        await conn.execute(sql.SQL("ALTER ROLE clinic_app WITH LOGIN PASSWORD {}").format(sql.Literal(password)))
    print("clinic_app can sign in.")


def cmd_serve(_: argparse.Namespace) -> None:
    from clinic_mcp.main import serve

    serve()


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="clinic-mcp", description=__doc__)
    parser.add_argument("--database-url", help="Owner database URL (default: OWNER_DATABASE_URL).")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="Apply database migrations.").set_defaults(run=cmd_migrate)
    ingest = commands.add_parser("ingest", help="Load the Markdown documents into the knowledge base.")
    ingest.add_argument("--folder", default="knowledge")
    ingest.set_defaults(run=cmd_ingest)
    seeding = commands.add_parser("seed", help="Insert demo providers, patients and appointments.")
    seeding.add_argument("--if-empty", action="store_true")
    seeding.set_defaults(run=cmd_seed)
    create = commands.add_parser("create-key", help="Create an API key and print it once.")
    create.add_argument("--name", required=True)
    create.add_argument("--scopes", nargs="+", required=True, choices=auth.ALL_SCOPES)
    create.add_argument("--expires-days", type=int)
    create.set_defaults(run=cmd_create_key)
    register = commands.add_parser("register-key", help="Store the hash of a key held in an environment variable.")
    register.add_argument("--from-env", required=True)
    register.add_argument("--name", required=True)
    register.add_argument("--scopes", nargs="+", required=True, choices=auth.ALL_SCOPES)
    register.set_defaults(run=cmd_register_key)
    revoke = commands.add_parser("revoke-key", help="Revoke an API key by id.")
    revoke.add_argument("key_id")
    revoke.set_defaults(run=cmd_revoke_key)
    commands.add_parser("app-role", help="Let clinic_app sign in (APP_DB_PASSWORD).").set_defaults(run=cmd_app_role)
    commands.add_parser("serve", help="Run the server (TRANSPORT=http or stdio).").set_defaults(run=cmd_serve)

    args = parser.parse_args(argv)
    result = args.run(args)
    if asyncio.iscoroutine(result):
        asyncio.run(result)


if __name__ == "__main__":
    main()
