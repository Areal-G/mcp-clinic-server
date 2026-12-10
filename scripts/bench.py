"""Latency of read tools over HTTP against the running server: auth, rate limit, the query and the audit row.

The server allows CALLS_PER_MINUTE (120) per key, which a benchmark passes in seconds, so restart it with a higher
limit first, and back afterwards:

    CALLS_PER_MINUTE=100000 docker compose up -d clinic-mcp
    set -a; . ./.env; set +a; python scripts/bench.py [calls per tool, default 300]
    docker compose up -d clinic-mcp
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import time
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx2
from demo import JORDAN, env  # type: ignore[import-not-found]
from mcp import Client
from mcp.client.streamable_http import streamable_http_client


async def main(calls: int) -> None:
    url = "http://localhost:8000/mcp"
    today = datetime.now(ZoneInfo("America/New_York")).date()
    headers = {"Authorization": f"Bearer {env('DEMO_API_KEY')}"}
    async with (
        httpx2.AsyncClient(headers=headers, timeout=60) as http,
        Client(streamable_http_client(url, http_client=http)) as client,
    ):
        ref = (await client.call_tool("verify_patient", JORDAN)).structured_content["patient_ref"]  # type: ignore[index]
        cases: dict[str, dict[str, Any]] = {
            "search_clinic_info": {"query": "Do you take Aetna?"},
            "list_providers": {},
            "find_available_slots": {
                "visit_type": "follow_up",
                "date_from": (today + timedelta(days=1)).isoformat(),
                "date_to": (today + timedelta(days=7)).isoformat(),
            },
            "list_patient_appointments": {"patient_ref": ref},
        }
        print(f"{'tool':<28}{'p50':>9}{'p95':>9}{'p99':>9}   ({calls} sequential calls each, after 20 warm-up)")
        for tool, arguments in cases.items():
            for _ in range(20):
                await client.call_tool(tool, arguments)
            took: list[float] = []
            for _ in range(calls):
                started = time.perf_counter()
                result = await client.call_tool(tool, arguments)
                took.append((time.perf_counter() - started) * 1000)
                assert not result.is_error, result.content
            cuts = statistics.quantiles(took, n=100)
            print(f"{tool:<28}{cuts[49]:>7.1f}ms{cuts[94]:>7.1f}ms{cuts[98]:>7.1f}ms")


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 300))
