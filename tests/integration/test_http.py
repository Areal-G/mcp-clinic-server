"""The real HTTP stack: uvicorn, API-key authentication, DNS-rebinding protection, Streamable HTTP."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import replace

import anyio
import httpx2
import pytest
import uvicorn
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from clinic_mcp.config import Settings
from clinic_mcp.http import build_app

from .conftest import Clinic

pytestmark = pytest.mark.anyio

INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
}
HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


@pytest.fixture(scope="module")
async def base_url(clinic: Clinic) -> AsyncIterator[str]:
    settings = Settings(
        database_url=clinic.app_url,
        signing_secret=clinic.deps.settings.signing_secret,
        public_url="http://127.0.0.1:8000",
        _env_file=None,
    )
    app = build_app(replace(clinic.deps, settings=settings), manage_pool=False)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="on"))
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(server.serve)
        with anyio.fail_after(30):
            while not server.started:  # noqa: ASYNC110 - uvicorn offers no "started" event to wait on
                await anyio.sleep(0.05)
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}"
        server.should_exit = True


async def test_health_endpoints_need_no_key(base_url: str) -> None:
    async with httpx2.AsyncClient(base_url=base_url) as http:
        assert (await http.get("/healthz")).json() == {"status": "ok"}
        assert (await http.get("/readyz")).json() == {"status": "ready"}


@pytest.mark.parametrize("authorization", [None, "Bearer nope", "Basic abc", "Bearer {revoked}", "Bearer {expired}"])
async def test_mcp_refuses_requests_without_a_valid_key(
    clinic: Clinic, base_url: str, authorization: str | None
) -> None:
    headers = dict(HEADERS)
    if authorization:
        headers["Authorization"] = authorization.format(**clinic.keys)
    async with httpx2.AsyncClient(base_url=base_url) as http:
        response = await http.post("/mcp", json=INIT, headers=headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"].startswith("Bearer")
    assert response.json()["error"] == "invalid_token"


async def test_a_foreign_host_header_is_rejected(clinic: Clinic, base_url: str) -> None:
    headers = HEADERS | {"Authorization": f"Bearer {clinic.keys['assistant']}", "Host": "evil.example"}
    async with httpx2.AsyncClient(base_url=base_url) as http:
        response = await http.post("/mcp", json=INIT, headers=headers)
    assert response.status_code == 421


async def test_a_browser_origin_that_is_not_trusted_is_rejected(clinic: Clinic, base_url: str) -> None:
    headers = HEADERS | {"Authorization": f"Bearer {clinic.keys['assistant']}", "Origin": "https://evil.example"}
    async with httpx2.AsyncClient(base_url=base_url) as http:
        response = await http.post("/mcp", json=INIT, headers=headers)
    assert response.status_code == 403


async def test_a_real_client_searches_and_books_over_http(clinic: Clinic, base_url: str) -> None:
    ((name, born, last4),) = await clinic.patients(1, established=True)
    headers = {"Authorization": f"Bearer {clinic.keys['assistant']}"}
    async with (
        httpx2.AsyncClient(headers=headers, timeout=30) as http,
        Client(streamable_http_client(f"{base_url}/mcp", http_client=http)) as client,
    ):
        tools = [t.name for t in (await client.list_tools()).tools]
        found = await client.call_tool("search_clinic_info", {"query": "where do I park"})
        verified = await client.call_tool(
            "verify_patient", {"full_name": name, "date_of_birth": born, "phone_last4": last4}
        )
        assert verified.structured_content is not None
        held = await client.call_tool(
            "book_appointment",
            {
                "patient_ref": verified.structured_content["patient_ref"],
                **{k: v for k, v in (await _slot(client, clinic)).items() if k in {"provider_id", "start"}},
                "visit_type": "follow_up",
                "reason": "Over HTTP",
            },
        )
    assert "book_appointment" in tools
    assert found.structured_content is not None
    assert found.structured_content["passages"][0]["citation"].startswith("kb://hours-and-locations#parking")
    # This client has no dialog support, so the booking is held for confirmation.
    assert held.structured_content is not None
    assert held.structured_content["status"] == "held"


async def _slot(client: Client, clinic: Clinic) -> dict[str, object]:
    from datetime import timedelta

    result = await client.call_tool(
        "find_available_slots",
        {
            "visit_type": "follow_up",
            "date_from": (clinic.today + timedelta(days=3)).isoformat(),
            "date_to": (clinic.today + timedelta(days=9)).isoformat(),
        },
    )
    assert result.structured_content is not None
    return dict(result.structured_content["slots"][-1])
