"""API keys: `hfc_<id>_<secret>`, stored as SHA-256 of the secret, checked on every request.

Who calls this server is a piece of software acting for the clinic (an AI front-desk assistant, a staff tool), not a
person signing in, so it authenticates with a scoped API key rather than OAuth. Each key carries the scopes it may
use; tools the key cannot use are not listed for it. The patient is identified separately, per conversation, by
`verify_patient`.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, cast, get_args

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from psycopg_pool import AsyncConnectionPool
from starlette.authentication import AuthCredentials, AuthenticationBackend, BaseUser
from starlette.requests import HTTPConnection

from clinic_mcp.db import Conn

Scope = Literal["docs:read", "schedule:read", "appointments:write", "appointments:override", "handoff:write"]
ALL_SCOPES: tuple[Scope, ...] = get_args(Scope)

KEY_PATTERN = re.compile(r"^hfc_(?P<id>[a-z0-9]{10})_(?P<secret>[A-Za-z0-9_-]{43})$")
_ID_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"
# Compared against when the key id is unknown, so a miss costs the same as a wrong secret.
_DUMMY_HASH = hashlib.sha256(b"no such key").digest()


@dataclass(frozen=True, slots=True)
class Principal:
    key_id: str
    name: str
    scopes: frozenset[str]

    def can(self, scope: Scope) -> bool:
        return scope in self.scopes


@dataclass(frozen=True, slots=True)
class NewKey:
    key: str
    """The full key. Shown once; only its hash is stored."""
    key_id: str
    secret_sha256: bytes


def generate_key() -> NewKey:
    key_id = "".join(secrets.choice(_ID_ALPHABET) for _ in range(10))
    secret = secrets.token_urlsafe(32)
    return NewKey(f"hfc_{key_id}_{secret}", key_id, hashlib.sha256(secret.encode()).digest())


def parse_scopes(values: list[str]) -> list[Scope]:
    unknown = sorted(set(values) - set(ALL_SCOPES))
    if unknown:
        raise ValueError(f"Unknown scope(s): {', '.join(unknown)}. Known: {', '.join(ALL_SCOPES)}.")
    return [scope for scope in ALL_SCOPES if scope in values]


async def verify_key(pool: AsyncConnectionPool[Conn], raw: str, *, now: datetime | None = None) -> Principal | None:
    """The key's principal, or None when the key is malformed, unknown, wrong, revoked or expired."""
    match = KEY_PATTERN.match(raw)
    if match is None:
        return None
    presented = hashlib.sha256(match["secret"].encode()).digest()
    async with pool.connection() as conn:
        cur = await conn.execute(
            "SELECT name, secret_sha256, scopes, expires_at, revoked_at FROM api_keys WHERE id = %s", (match["id"],)
        )
        row = await cur.fetchone()
    stored = bytes(cast("bytes", row["secret_sha256"])) if row else _DUMMY_HASH
    if not hmac.compare_digest(presented, stored) or row is None:
        return None
    moment = now or datetime.now(UTC)
    expires_at = row["expires_at"]
    if row["revoked_at"] is not None or (isinstance(expires_at, datetime) and expires_at <= moment):
        return None
    return Principal(match["id"], str(row["name"]), frozenset(cast("list[Scope]", row["scopes"])))


def access_token_for(principal: Principal) -> AccessToken:
    """The SDK's view of the caller. The SDK binds request state (confirmations) to client_id + subject, so a
    confirmation started under one key cannot be finished under another."""
    return AccessToken(
        token=f"key:{principal.key_id}",  # never the secret
        client_id=principal.key_id,
        subject=principal.key_id,
        scopes=sorted(principal.scopes),
        claims={"name": principal.name},
    )


def current_principal() -> Principal | None:
    token = get_access_token()
    if token is None:
        return None
    name = str((token.claims or {}).get("name", token.client_id))
    return Principal(token.client_id, name, frozenset(token.scopes))


class ApiKeyBackend(AuthenticationBackend):
    """Starlette authentication: `Authorization: Bearer hfc_...`. A request without a valid key is anonymous, and
    the MCP route refuses anonymous requests with 401."""

    def __init__(self, pool: AsyncConnectionPool[Conn]) -> None:
        self._pool = pool

    async def authenticate(self, conn: HTTPConnection) -> tuple[AuthCredentials, BaseUser] | None:
        header = conn.headers.get("authorization", "")
        scheme, _, value = header.partition(" ")
        if scheme.lower() != "bearer" or not value:
            return None
        principal = await verify_key(self._pool, value.strip())
        if principal is None:
            return None
        return AuthCredentials(sorted(principal.scopes)), AuthenticatedUser(access_token_for(principal))
