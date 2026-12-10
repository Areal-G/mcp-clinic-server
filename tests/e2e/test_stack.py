"""End to end against the Docker stack (docker compose up): a real MCP client over HTTP, with the demo API keys.

Needs E2E_MCP_URL, E2E_API_KEY and E2E_STAFF_KEY (see .github/workflows/ci.yml).
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx2
import pytest
from mcp import Client
from mcp.client.session import ClientRequestContext
from mcp.client.streamable_http import streamable_http_client
from mcp.types import ElicitRequestParams, ElicitResult

URL = os.environ.get("E2E_MCP_URL")
if not URL:
    pytest.skip("E2E_MCP_URL is not set: these tests run against the Docker stack.", allow_module_level=True)

pytestmark = [pytest.mark.anyio, pytest.mark.e2e]
JORDAN = {"full_name": "Jordan Avery Blake", "date_of_birth": "1985-04-12", "phone_last4": "0142"}


@asynccontextmanager
async def connect(key_env: str, *, dialogs: bool) -> AsyncIterator[Client]:
    asked: list[str] = []

    async def say_yes(context: ClientRequestContext, params: ElicitRequestParams) -> ElicitResult:
        asked.append(params.message)
        return ElicitResult(action="accept", content={"confirm": True})

    headers = {"Authorization": f"Bearer {os.environ[key_env]}"}
    async with (
        httpx2.AsyncClient(headers=headers, timeout=60) as http,
        Client(
            streamable_http_client(str(URL), http_client=http), elicitation_callback=say_yes if dialogs else None
        ) as client,
    ):
        yield client


async def call(client: Client, tool: str, **arguments: Any) -> dict[str, Any]:
    result = await client.call_tool(tool, arguments)
    text = "".join(getattr(block, "text", "") for block in result.content)
    assert not result.is_error, text
    assert result.structured_content is not None
    return dict(result.structured_content)


async def test_patient_journey_over_http() -> None:
    today = datetime.now(ZoneInfo("America/New_York")).date()
    async with connect("E2E_API_KEY", dialogs=True) as client:
        answer = await call(client, "search_clinic_info", query="What is the late cancellation fee?")
        assert answer["passages"][0]["citation"] == "kb://appointments-and-cancellations#cancellation-policy"

        ref = (await call(client, "verify_patient", **JORDAN))["patient_ref"]
        for existing in (await call(client, "list_patient_appointments", patient_ref=ref))["appointments"]:
            await call(client, "cancel_appointment", patient_ref=ref, appointment_id=existing["id"], reason="reset")

        slots = await call(
            client,
            "find_available_slots",
            visit_type="annual_physical",
            date_from=(today + timedelta(days=5)).isoformat(),
            date_to=(today + timedelta(days=15)).isoformat(),
        )
        slot = slots["slots"][0]
        booked = await call(
            client,
            "book_appointment",
            patient_ref=ref,
            provider_id=slot["provider_id"],
            visit_type="annual_physical",
            start=slot["start"],
            reason="Yearly check-up",
        )
        assert booked["status"] == "booked"
        listed = await call(client, "list_patient_appointments", patient_ref=ref)
        assert [a["id"] for a in listed["appointments"]] == [booked["appointment"]["id"]]
        cancelled = await call(
            client, "cancel_appointment", patient_ref=ref, appointment_id=booked["appointment"]["id"], reason="Moved"
        )
        assert cancelled["status"] == "cancelled"


async def test_a_client_without_dialogs_holds_then_confirms() -> None:
    today = datetime.now(ZoneInfo("America/New_York")).date()
    async with connect("E2E_STAFF_KEY", dialogs=False) as client:
        ref = (await call(client, "verify_patient", **JORDAN))["patient_ref"]
        slot = (
            await call(
                client,
                "find_available_slots",
                visit_type="sick_visit",
                date_from=(today + timedelta(days=16)).isoformat(),
                date_to=(today + timedelta(days=20)).isoformat(),
            )
        )["slots"][-1]
        held = await call(
            client,
            "book_appointment",
            patient_ref=ref,
            provider_id=slot["provider_id"],
            visit_type="sick_visit",
            start=slot["start"],
            reason="Cough",
        )
        assert held["status"] == "held"
        confirmed = await call(client, "confirm_appointment", patient_ref=ref, appointment_id=held["appointment"]["id"])
        assert confirmed["status"] == "booked"
    async with connect("E2E_STAFF_KEY", dialogs=True) as client:
        ref = (await call(client, "verify_patient", **JORDAN))["patient_ref"]
        done = await call(
            client, "cancel_appointment", patient_ref=ref, appointment_id=held["appointment"]["id"], reason="e2e"
        )
        assert done["status"] == "cancelled"


async def test_anonymous_requests_get_401() -> None:
    async with httpx2.AsyncClient(timeout=10) as http:
        response = await http.post(str(URL), json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert response.status_code == 401
