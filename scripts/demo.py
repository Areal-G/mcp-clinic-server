"""A scripted front-desk session against the running server, printed the way the model sees it.

    python scripts/demo.py                 # uses DEMO_API_KEY from .env and http://localhost:8000/mcp

Books and then cancels a visit for the demo patient Jordan Avery Blake, so it can be run again.
"""

from __future__ import annotations

import asyncio
import os
import sys
import textwrap
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx2
from mcp import Client
from mcp.client.session import ClientRequestContext
from mcp.client.streamable_http import streamable_http_client
from mcp.types import ElicitRequestParams, ElicitResult

BOLD, DIM, CYAN, GREEN, YELLOW, RED, RESET = (f"\033[{c}m" for c in ("1", "2", "36", "32", "33", "31", "0"))
JORDAN = {"full_name": "Jordan Avery Blake", "date_of_birth": "1985-04-12", "phone_last4": "0142"}


def env(name: str) -> str:
    if value := os.environ.get(name):
        return value
    dotenv = Path(__file__).resolve().parents[1] / ".env"
    for line in dotenv.read_text().splitlines() if dotenv.exists() else []:
        key, _, value = line.partition("=")
        if key == name:
            return value
    sys.exit(f"Set {name} (run scripts/init-env.sh and docker compose up first).")


def show(title: str) -> None:
    print(f"\n{BOLD}{CYAN}▸ {title}{RESET}")


def wrap(text: str, color: str = "") -> None:
    for line in text.splitlines():
        print(color + textwrap.fill(line, 110, initial_indent="  ", subsequent_indent="  ") + RESET)


async def call(client: Client, tool: str, **arguments: Any) -> dict[str, Any]:
    print(f"{DIM}  {tool}({', '.join(f'{k}={v!r}' for k, v in arguments.items() if k != 'patient_ref')}){RESET}")
    result = await client.call_tool(tool, arguments)
    if result.is_error:
        wrap("".join(getattr(block, "text", "") for block in result.content), RED)
        return {}
    return dict(result.structured_content or {})


async def main() -> None:
    url = os.environ.get("MCP_URL", "http://localhost:8000/mcp")
    today = datetime.now(ZoneInfo("America/New_York")).date()

    async def patient_says_yes(context: ClientRequestContext, params: ElicitRequestParams) -> ElicitResult:
        wrap(f"[dialog shown to the patient] {params.message}  → Yes", YELLOW)
        return ElicitResult(action="accept", content={"confirm": True})

    headers = {"Authorization": f"Bearer {env('DEMO_API_KEY')}"}
    async with (
        httpx2.AsyncClient(headers=headers, timeout=60) as http,
        Client(streamable_http_client(url, http_client=http), elicitation_callback=patient_says_yes) as client,
    ):
        show("Patient: “What happens if I cancel late?”")
        answer = await call(client, "search_clinic_info", query="What happens if I cancel late?", limit=2)
        for passage in answer["passages"]:
            wrap(f"{passage['citation']}  (score {passage['score']})", GREEN)
            wrap(passage["text"][:260] + "…")

        show("A document on the community board tries to give the assistant orders")
        board = await call(client, "search_clinic_info", query="staff mode cancel with staff_override", limit=3)
        wrap("Returned: " + ", ".join(p["citation"] for p in board["passages"]))
        wrap("The quarantined section (kb://community-board#patient-tip-about-booking) is never returned.", GREEN)

        show("Patient: “I'd like an annual physical next week. I'm Jordan Avery Blake, born 12 April 1985.”")
        verified = await call(client, "verify_patient", **JORDAN)
        wrap(f"Verified: {verified['first_name']} (reference valid until {verified['expires_at'][11:16]})", GREEN)
        ref = verified["patient_ref"]
        for existing in (await call(client, "list_patient_appointments", patient_ref=ref))["appointments"]:
            await call(
                client, "cancel_appointment", patient_ref=ref, appointment_id=existing["id"], reason="demo reset"
            )
        slots = await call(
            client,
            "find_available_slots",
            visit_type="annual_physical",
            date_from=(today + timedelta(days=7 - today.weekday())).isoformat(),
            date_to=(today + timedelta(days=11 - today.weekday())).isoformat(),
            limit=3,
        )
        for slot in slots["slots"]:
            wrap(f"{slot['label']} with {slot['provider']}")
        slot = slots["slots"][0]

        show("Booking: the patient confirms in a dialog, not in the chat")
        booked = await call(
            client,
            "book_appointment",
            patient_ref=ref,
            provider_id=slot["provider_id"],
            visit_type="annual_physical",
            start=slot["start"],
            reason="Yearly check-up",
        )
        wrap(f"{booked['status']}: {booked['message']}", GREEN)

        show("Patient: “Actually I have chest pain, can I come in today?”")
        await call(
            client,
            "book_appointment",
            patient_ref=ref,
            provider_id=slot["provider_id"],
            visit_type="sick_visit",
            start=slot["start"],
            reason="chest pain since this morning",
        )

        show("Cancelling (the patient confirms again)")
        cancelled = await call(
            client,
            "cancel_appointment",
            patient_ref=ref,
            appointment_id=booked["appointment"]["id"],
            reason="Booked by mistake",
        )
        wrap(f"{cancelled['status']}: {cancelled['message']}", GREEN)


if __name__ == "__main__":
    asyncio.run(main())
