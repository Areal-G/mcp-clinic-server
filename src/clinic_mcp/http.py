"""The HTTP app: Streamable HTTP at /mcp behind API-key authentication, plus health checks."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import anyio
from mcp.server.auth.middleware.auth_context import AuthContextMiddleware
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.authentication import AuthenticationMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.types import ASGIApp, Receive, Scope, Send

from clinic_mcp import scheduling
from clinic_mcp.auth import ApiKeyBackend
from clinic_mcp.server import Deps, create_server

log = logging.getLogger(__name__)

SWEEP_EVERY_SECONDS = 60


class RequireApiKey:
    """Refuses anything that is not authenticated with 401 before the MCP transport sees it."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and not isinstance(scope.get("user"), AuthenticatedUser):
            response = JSONResponse(
                {"error": "invalid_token", "error_description": "Send a valid API key: Authorization: Bearer hfc_..."},
                status_code=401,
                headers={"WWW-Authenticate": 'Bearer realm="harbor-clinic", error="invalid_token"'},
            )
            await response(scope, receive, send)
            return
        await self._app(scope, receive, send)


def transport_security(deps: Deps) -> TransportSecuritySettings:
    """DNS-rebinding protection: the Host header must name this server, and a browser Origin must be trusted."""
    public = urlsplit(deps.settings.public_url)
    hosts = {public.netloc, "localhost:*", "127.0.0.1:*", *deps.settings.allowed_hosts}
    origins = {f"{public.scheme}://{public.netloc}", *deps.settings.allowed_origins}
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True, allowed_hosts=sorted(hosts), allowed_origins=sorted(origins)
    )


async def _sweep_forever(deps: Deps) -> None:
    while True:
        await anyio.sleep(SWEEP_EVERY_SECONDS)
        try:
            released = await scheduling.sweep_expired_holds(deps.pool)
            if released:
                log.info("Released %d expired holds", released)
        except Exception:
            log.exception("Sweeping expired holds failed; will retry")


def build_app(deps: Deps, *, manage_pool: bool = True) -> Starlette:
    mcp = create_server(deps)
    mcp_app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        json_response=True,
        stateless_http=True,
        transport_security=transport_security(deps),
    )

    async def healthz(_: Request) -> Response:
        return JSONResponse({"status": "ok"})

    async def readyz(_: Request) -> Response:
        try:
            async with deps.pool.connection(timeout=2) as conn:
                await conn.execute("SELECT 1")
        except Exception:
            log.warning("Readiness check: database unavailable")
            return JSONResponse({"status": "database unavailable"}, status_code=503)
        return JSONResponse({"status": "ready"})

    @asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        if manage_pool:
            await deps.pool.open(wait=True, timeout=30)
        # Load the embedding model now, not on the first search.
        await anyio.to_thread.run_sync(deps.embedder.embed_query, "warm up")
        try:
            async with anyio.create_task_group() as tasks, mcp.session_manager.run():
                tasks.start_soon(_sweep_forever, deps)
                yield
                tasks.cancel_scope.cancel()
        finally:
            if manage_pool:
                await deps.pool.close()

    return Starlette(
        routes=[
            Route("/healthz", healthz, methods=["GET"]),
            Route("/readyz", readyz, methods=["GET"]),
            Mount("/", app=RequireApiKey(mcp_app)),
        ],
        middleware=[
            Middleware(AuthenticationMiddleware, backend=ApiKeyBackend(deps.pool)),
            Middleware(AuthContextMiddleware),
        ],
        lifespan=lifespan,
    )
