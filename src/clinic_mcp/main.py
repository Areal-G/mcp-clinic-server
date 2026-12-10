"""Process entry points: HTTP (uvicorn) or stdio."""

from __future__ import annotations

import logging
import sys

import anyio
import uvicorn
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from starlette.applications import Starlette

from clinic_mcp.auth import access_token_for, verify_key
from clinic_mcp.config import Settings
from clinic_mcp.db import create_pool
from clinic_mcp.embeddings import FastEmbedder
from clinic_mcp.http import build_app
from clinic_mcp.identity import AttemptHasher, PatientReferences
from clinic_mcp.server import Deps, RateLimiter, create_server

log = logging.getLogger("clinic_mcp")


def make_deps(settings: Settings) -> Deps:
    return Deps(
        settings=settings,
        pool=create_pool(settings.database_url.get_secret_value()),
        embedder=FastEmbedder(settings.embedding_model, settings.embedding_cache_dir),
        references=PatientReferences(
            settings.signing_secret.get_secret_value(), int(settings.verification_ttl.total_seconds())
        ),
        attempts=AttemptHasher(settings.signing_secret.get_secret_value()),
        limiter=RateLimiter(settings.calls_per_minute),
    )


def create_app() -> Starlette:
    """For `uvicorn --factory clinic_mcp.main:create_app`."""
    return build_app(make_deps(Settings()))


async def run_stdio(settings: Settings) -> None:
    """stdio: one local client, acting as the API key in API_KEY (stdio has no headers to carry one)."""
    deps = make_deps(settings)
    await deps.pool.open(wait=True, timeout=30)
    try:
        if settings.api_key is None:
            sys.exit("stdio needs API_KEY: the key this local process acts as.")
        principal = await verify_key(deps.pool, settings.api_key.get_secret_value())
        if principal is None:
            sys.exit("API_KEY is not a valid, active key.")
        auth_context_var.set(AuthenticatedUser(access_token_for(principal)))
        log.info("stdio server acting as key %s (%s)", principal.key_id, principal.name)
        await create_server(deps).run_stdio_async()
    finally:
        await deps.pool.close()


def serve() -> None:
    settings = Settings()
    logging.getLogger().setLevel(settings.log_level)
    if settings.transport == "stdio":
        anyio.run(run_stdio, settings)
        return
    uvicorn.run(
        build_app(make_deps(settings)),
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        proxy_headers=False,
        server_header=False,
    )
