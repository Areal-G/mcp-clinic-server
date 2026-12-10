"""Integration harness: each test module gets its own fresh database (migrated, documents ingested, demo data
seeded), the server running as clinic_app, and API keys with different scopes.

Needs TEST_DATABASE_URL: a Postgres with pgvector where the user may create databases and roles. The embedding
model is downloaded once into EMBEDDING_CACHE_DIR.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import pytest
from mcp import Client
from mcp.client.session import ClientRequestContext
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.types import CallToolResult, ElicitRequestParams, ElicitResult
from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection, sql
from psycopg.rows import dict_row

from clinic_mcp import knowledge, seed
from clinic_mcp.auth import Principal, access_token_for, generate_key
from clinic_mcp.config import CLINIC_TZ, Settings
from clinic_mcp.db import create_pool, migrate
from clinic_mcp.embeddings import FastEmbedder
from clinic_mcp.identity import AttemptHasher, PatientReferences
from clinic_mcp.server import ClinicServer, Deps, RateLimiter, create_server

ADMIN_URL = os.environ.get("TEST_DATABASE_URL")
if not ADMIN_URL:
    pytest.skip("TEST_DATABASE_URL is not set (see README: Running the tests).", allow_module_level=True)

KNOWLEDGE = Path(__file__).resolve().parents[2] / "knowledge"
SECRET = "integration-signing-secret-5f1c9e7a3b2d4c6e"
APP_PASSWORD = "clinic-app-test-password"

KEY_SCOPES = {
    "assistant": ["docs:read", "schedule:read", "appointments:write", "handoff:write"],
    "staff": ["docs:read", "schedule:read", "appointments:write", "appointments:override", "handoff:write"],
    "docs_only": ["docs:read"],
    "revoked": ["docs:read"],
    "expired": ["docs:read"],
}

Answer = Literal["accept", "say_no", "decline", "cancel"]


def _with_db(url: str, database: str, user: str | None = None, password: str | None = None) -> str:
    parts = urlsplit(url)
    netloc = parts.netloc
    if user:
        host = netloc.rsplit("@", 1)[-1]
        netloc = f"{user}:{password}@{host}"
    return urlunsplit((parts.scheme, netloc, f"/{database}", parts.query, ""))


@dataclass
class ToolFailure:
    code: str
    message: str
    text: str


@dataclass
class Session:
    client: Client
    asked: list[str]

    async def call(self, tool: str, **arguments: Any) -> dict[str, Any]:
        result = await self.client.call_tool(tool, arguments)
        if result.is_error:
            raise AssertionError(f"{tool} failed: {_text(result)}")
        assert result.structured_content is not None
        return dict(result.structured_content)

    async def fail(self, tool: str, **arguments: Any) -> ToolFailure:
        result = await self.client.call_tool(tool, arguments)
        assert result.is_error, f"{tool} was expected to fail but returned {result.structured_content}"
        text = _text(result)
        match = re.search(r"\[(\w+)\] (.*)", text)
        assert match, text
        return ToolFailure(match[1], match[2], text)

    async def verify(self, name: str, born: str, last4: str) -> str:
        return str(
            (await self.call("verify_patient", full_name=name, date_of_birth=born, phone_last4=last4))["patient_ref"]
        )


def _text(result: CallToolResult) -> str:
    return "\n".join(getattr(block, "text", "") for block in result.content)


@dataclass
class Clinic:
    deps: Deps
    server: ClinicServer
    owner_url: str
    app_url: str
    keys: dict[str, str]
    principals: dict[str, Principal]
    today: date
    fixed: list[tuple[str, date, str]] = field(default_factory=lambda: list(seed.FIXED_PATIENTS))

    @asynccontextmanager
    async def connect(self, key: str = "assistant", answer: Answer | None = "accept") -> AsyncIterator[Session]:
        """An in-memory MCP client acting as one of the keys. `answer` is what the patient says in confirmation
        dialogs; None means the client cannot show dialogs at all."""
        asked: list[str] = []

        async def on_elicit(context: ClientRequestContext, params: ElicitRequestParams) -> ElicitResult:
            asked.append(params.message)
            if answer == "accept":
                return ElicitResult(action="accept", content={"confirm": True})
            if answer == "say_no":
                return ElicitResult(action="accept", content={"confirm": False})
            return ElicitResult(action=answer)

        token = auth_context_var.set(AuthenticatedUser(access_token_for(self.principals[key])))
        try:
            async with Client(
                self.server, raise_exceptions=True, elicitation_callback=on_elicit if answer else None
            ) as client:
                yield Session(client, asked)
        finally:
            auth_context_var.reset(token)

    async def query(self, statement: str, *params: Any) -> list[dict[str, Any]]:
        """Run SQL as the database owner (for setting up and checking, never through the server)."""
        async with await AsyncConnection.connect(self.owner_url, row_factory=dict_row, autocommit=True) as conn:
            cur = await conn.execute(statement, params or None)
            return await cur.fetchall() if cur.description else []

    async def patients(self, count: int, *, established: bool | None = None) -> list[tuple[str, str, str]]:
        """Generated patients (name, birth date, last four) with no upcoming appointments."""
        rows = await self.query(
            """SELECT p.full_name, p.date_of_birth::text AS born, right(p.phone, 4) AS last4 FROM patients p
                WHERE p.id > %s
                  AND NOT EXISTS (SELECT 1 FROM appointments a WHERE a.patient_id = p.id AND upper(a.during) > now()
                                     AND a.status IN ('held', 'booked'))
                  AND (%s::bool IS NULL OR %s = EXISTS (SELECT 1 FROM appointments a WHERE a.patient_id = p.id
                                                          AND a.status = 'booked'))
                  AND (SELECT count(*) FROM patients q WHERE q.name_key = p.name_key
                         AND q.date_of_birth = p.date_of_birth) = 1
                ORDER BY p.id LIMIT %s""",
            len(seed.FIXED_PATIENTS),
            established,
            established,
            count,
        )
        assert len(rows) == count, "not enough free demo patients"
        return [(r["full_name"], r["born"], r["last4"]) for r in rows]

    async def open_slot(
        self, session: Session, *, visit_type: str = "follow_up", provider_id: int | None = None, days_ahead: int = 3
    ) -> dict[str, Any]:
        start = self.today + timedelta(days=days_ahead)
        found = await session.call(
            "find_available_slots",
            visit_type=visit_type,
            date_from=start.isoformat(),
            date_to=(start + timedelta(days=10)).isoformat(),
            provider_id=provider_id,
            limit=50,
        )
        assert found["slots"], "no open slot found"
        return dict(found["slots"][len(found["slots"]) // 2])

    async def audit(self, tool: str) -> list[dict[str, Any]]:
        return await self.query("SELECT * FROM audit_log WHERE tool = %s ORDER BY id", tool)


@pytest.fixture(scope="session")
def embedder() -> FastEmbedder:
    return FastEmbedder("BAAI/bge-small-en-v1.5", os.environ.get("EMBEDDING_CACHE_DIR") or None)


async def _create_keys(conn: AsyncConnection[dict[str, Any]]) -> tuple[dict[str, str], dict[str, Principal]]:
    keys: dict[str, str] = {}
    principals: dict[str, Principal] = {}
    for name, scopes in KEY_SCOPES.items():
        new = generate_key()
        await conn.execute(
            """INSERT INTO api_keys (id, name, secret_sha256, scopes, expires_at, revoked_at)
               VALUES (%s, %s, %s, %s, CASE WHEN %s THEN now() - interval '1 day' END, CASE WHEN %s THEN now() END)""",
            (new.key_id, name, new.secret_sha256, scopes, name == "expired", name == "revoked"),
        )
        keys[name] = new.key
        principals[name] = Principal(new.key_id, name, frozenset(scopes))
        assert hashlib.sha256(new.key.split("_", 2)[2].encode()).digest() == new.secret_sha256
    return keys, principals


@pytest.fixture(scope="module")
async def clinic(embedder: FastEmbedder) -> AsyncIterator[Clinic]:
    assert ADMIN_URL
    database = f"clinic_test_{uuid4().hex[:12]}"
    async with await AsyncConnection.connect(ADMIN_URL, autocommit=True) as admin:
        await admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))
    owner_url = _with_db(ADMIN_URL, database)
    try:
        await migrate(owner_url)
        today = datetime.now(CLINIC_TZ).date()
        async with await AsyncConnection.connect(owner_url, row_factory=dict_row) as conn:
            await register_vector_async(conn)
            async with conn.transaction():
                await knowledge.ingest(conn, KNOWLEDGE, embedder)
                await seed.seed(conn, today=today)
                await conn.execute(
                    sql.SQL("ALTER ROLE clinic_app WITH LOGIN PASSWORD {}").format(sql.Literal(APP_PASSWORD))
                )
                keys, principals = await _create_keys(conn)
        app_url = _with_db(ADMIN_URL, database, "clinic_app", APP_PASSWORD)
        settings = Settings(database_url=app_url, signing_secret=SECRET, _env_file=None)
        pool = create_pool(app_url, max_size=20)
        await pool.open(wait=True)
        deps = Deps(
            settings=settings,
            pool=pool,
            embedder=embedder,
            references=PatientReferences(SECRET, 900),
            attempts=AttemptHasher(SECRET),
            limiter=RateLimiter(100_000),
        )
        try:
            yield Clinic(deps, create_server(deps), owner_url, app_url, keys, principals, today)
        finally:
            await pool.close()
    finally:
        async with await AsyncConnection.connect(ADMIN_URL, autocommit=True) as admin:
            await admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(database)))
