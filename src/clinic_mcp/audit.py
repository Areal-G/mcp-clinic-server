"""The audit log: a row for every tool call and every refused sign-in, written by the server and never changed.

What goes in is deliberately thin. Rows say who (API key), what (tool, outcome, error code), which records
(patient id, appointment id) and a few codes in `detail`. Names, birth dates, phone numbers and free text are left
out: the log is for answering "who touched this record, when, and what happened", and it should not become a second
copy of the patient record.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Literal
from uuid import UUID

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from clinic_mcp.db import Conn

log = logging.getLogger(__name__)

Outcome = Literal["ok", "error", "denied", "emergency", "locked"]

# An appointment id the caller typed may not exist (a probe, or a booking that rolled back). The row keeps it in
# detail instead of the foreign-key column, so the refusal is still recorded.
_INSERT = """
INSERT INTO audit_log (key_id, tool, outcome, error_code, patient_id, appointment_id, detail)
SELECT %(key)s, %(tool)s, %(outcome)s, %(code)s, %(patient)s, known.id,
       %(detail)s::jsonb || CASE WHEN known.id IS NULL AND %(appointment)s::uuid IS NOT NULL
                                 THEN jsonb_build_object('unknown_appointment_id', %(appointment)s::text)
                                 ELSE '{}'::jsonb END
  FROM (SELECT (SELECT id FROM appointments WHERE id = %(appointment)s::uuid) AS id) AS known"""


async def record(
    conn: AsyncConnection[dict[str, object]],
    *,
    key_id: str | None,
    tool: str,
    outcome: Outcome,
    error_code: str | None = None,
    patient_id: int | None = None,
    appointment_id: UUID | None = None,
    detail: Mapping[str, object] | None = None,
) -> None:
    """Write one row on the caller's connection (inside its transaction, when it has one)."""
    await conn.execute(
        _INSERT,
        {
            "key": key_id,
            "tool": tool,
            "outcome": outcome,
            "code": error_code,
            "patient": patient_id,
            "appointment": appointment_id,
            "detail": json.dumps(dict(detail or {}), default=str),
        },
    )


async def record_separately(pool: AsyncConnectionPool[Conn], **fields: object) -> None:
    """Write one row in its own transaction: for refusals and errors, whose work was rolled back. An audit write
    that fails is logged, not raised, so it cannot hide the error the caller needs to see."""
    try:
        async with pool.connection() as conn, conn.transaction():
            await record(conn, **fields)  # type: ignore[arg-type]
    except Exception:
        log.exception("Could not write an audit row for %s", fields.get("tool"))
