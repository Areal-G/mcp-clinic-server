"""Booking rules that are easy to get wrong: opening hours, time off, holidays, lead time and horizon, the
per-patient cap, releasing holds without a dialog, and refusals that happen before the tool body runs."""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

import pytest
from psycopg import AsyncConnection
from psycopg.rows import dict_row

from clinic_mcp import scheduling
from clinic_mcp.auth import KEY_PATTERN
from clinic_mcp.cli import _store_key
from clinic_mcp.config import CLINIC_TZ
from clinic_mcp.errors import ClinicError

from .conftest import Clinic

pytestmark = pytest.mark.anyio


def at(day: date, hour: int, minute: int = 0) -> str:
    return datetime.combine(day, time(hour, minute), CLINIC_TZ).isoformat()


async def booking_args(clinic: Clinic, ref: str, start: str, provider_id: int = 1) -> dict[str, Any]:
    return {
        "patient_ref": ref,
        "provider_id": provider_id,
        "visit_type": "follow_up",
        "start": start,
        "reason": "Check-up",
    }


async def follow_up_provider(clinic: Clinic, weekday: int) -> tuple[int, time]:
    """A provider who offers follow-ups and works on that ISO weekday, with the hour their day starts."""
    rows = await clinic.query(
        """SELECT h.provider_id, min(h.starts) AS starts FROM provider_hours h
             JOIN provider_visit_types v ON v.provider_id = h.provider_id AND v.visit_type = 'follow_up'
            WHERE h.weekday = %s GROUP BY 1 ORDER BY 1 LIMIT 1""",
        weekday,
    )
    assert rows, f"no follow-up provider works on weekday {weekday}"
    return int(rows[0]["provider_id"]), rows[0]["starts"]


async def test_times_outside_opening_hours_are_refused(clinic: Clinic) -> None:
    ((name, born, last4),) = await clinic.patients(1, established=True)
    day = clinic.today + timedelta(days=7)
    while day.isoweekday() > 5:
        day += timedelta(days=1)
    provider_id, _ = await follow_up_provider(clinic, day.isoweekday())
    async with clinic.connect() as session:
        ref = await session.verify(name, born, last4)
        night = await session.fail("book_appointment", **await booking_args(clinic, ref, at(day, 3), provider_id))
        off_grid = await session.fail(
            "book_appointment", **await booking_args(clinic, ref, at(day, 10, 7), provider_id)
        )
    assert night.code == "outside_hours"
    assert off_grid.code == "invalid_input"
    assert "quarter hour" in off_grid.message


async def test_a_providers_day_off_is_refused_and_not_offered(clinic: Clinic) -> None:
    rows = await clinic.query(
        """SELECT t.provider_id, t.day FROM provider_time_off t
             JOIN provider_visit_types v ON v.provider_id = t.provider_id AND v.visit_type = 'follow_up'
            WHERE t.day > current_date ORDER BY t.day LIMIT 1"""
    )
    assert rows, "the demo data has a day off for a follow-up provider"
    provider_id, day = int(rows[0]["provider_id"]), rows[0]["day"]
    _, opens = await follow_up_provider(clinic, day.isoweekday())
    ((name, born, last4),) = await clinic.patients(1, established=True)
    async with clinic.connect() as session:
        ref = await session.verify(name, born, last4)
        offered = await session.call(
            "find_available_slots",
            visit_type="follow_up",
            provider_id=provider_id,
            date_from=day.isoformat(),
            date_to=day.isoformat(),
        )
        refused = await session.fail(
            "book_appointment", **await booking_args(clinic, ref, at(day, opens.hour + 1), provider_id)
        )
    assert offered["slots"] == []
    assert refused.code == "outside_hours"


async def test_too_soon_and_too_far_ahead_are_refused(clinic: Clinic) -> None:
    ((name, born, last4),) = await clinic.patients(1, established=True)
    now = datetime.now(UTC)
    soon = (now + timedelta(minutes=30)).astimezone(CLINIC_TZ)
    soon = soon.replace(minute=soon.minute - soon.minute % 15, second=0, microsecond=0)
    async with clinic.connect() as session:
        ref = await session.verify(name, born, last4)
        too_soon = await session.fail("book_appointment", **await booking_args(clinic, ref, soon.isoformat()))
        too_far = await session.fail(
            "book_appointment", **await booking_args(clinic, ref, at(clinic.today + timedelta(days=90), 10))
        )
    assert too_soon.code == "invalid_input"
    assert "too soon" in too_soon.message
    assert too_far.code == "invalid_input"
    assert "days ahead" in too_far.message


async def test_holiday_closures_are_not_bookable(clinic: Clinic) -> None:
    """Thanksgiving (always a Thursday) is closed; the Thursday a week before is an ordinary day."""
    year = clinic.today.year + 1
    thanksgiving = scheduling._nth_weekday(year, 11, 3, 4)
    provider_id, opens = await follow_up_provider(clinic, 4)
    patient = await clinic.query(
        """SELECT patient_id FROM appointments a WHERE status = 'booked' AND lower(during) < now()
              AND NOT EXISTS (SELECT 1 FROM appointments b WHERE b.patient_id = a.patient_id AND upper(b.during) > now()
                                AND b.status IN ('held', 'booked'))
            LIMIT 1"""
    )
    patient_id = int(patient[0]["patient_id"])
    now = datetime.combine(thanksgiving - timedelta(days=10), time(9), CLINIC_TZ)

    async def plan(day: date) -> scheduling.BookingPlan:
        start = datetime.combine(day, time(opens.hour + 1), CLINIC_TZ)
        return await scheduling.plan_booking(
            clinic.deps.pool,
            provider_id=provider_id,
            visit_type="follow_up",
            start=start,
            patient_id=patient_id,
            rules=clinic.deps.rules,
            now=now,
        )

    assert (await plan(thanksgiving - timedelta(days=7))).provider_id == provider_id
    with pytest.raises(ClinicError) as caught:
        await plan(thanksgiving)
    assert caught.value.code == "outside_hours"


async def test_a_patient_can_hold_only_a_few_upcoming_visits(clinic: Clinic) -> None:
    ((name, born, last4),) = await clinic.patients(1, established=True)
    async with clinic.connect(answer=None) as session:
        ref = await session.verify(name, born, last4)
        # One slot a day, on different days, so they never overlap for the patient.
        slots: list[dict[str, Any]] = []
        day = clinic.today + timedelta(days=3)
        while len(slots) <= scheduling.MAX_UPCOMING_PER_PATIENT:
            found = await session.call(
                "find_available_slots", visit_type="follow_up", date_from=day.isoformat(), date_to=day.isoformat()
            )
            slots.extend(found["slots"][:1])
            day += timedelta(days=1)
        assert len(slots) == scheduling.MAX_UPCOMING_PER_PATIENT + 1
        for slot in slots[:-1]:
            held = await session.call(
                "book_appointment", **await booking_args(clinic, ref, slot["start"], slot["provider_id"])
            )
            assert held["status"] == "held"
        refused = await session.fail(
            "book_appointment", **await booking_args(clinic, ref, slots[-1]["start"], slots[-1]["provider_id"])
        )
    assert refused.code == "too_many_appointments"


async def test_a_client_without_dialogs_can_release_its_own_hold(clinic: Clinic) -> None:
    ((name, born, last4),) = await clinic.patients(1, established=True)
    async with clinic.connect(answer=None) as session:
        ref = await session.verify(name, born, last4)
        slot = await clinic.open_slot(session, days_ahead=6)
        held = await session.call(
            "book_appointment", **await booking_args(clinic, ref, slot["start"], slot["provider_id"])
        )
        released = await session.call(
            "cancel_appointment", patient_ref=ref, appointment_id=held["appointment"]["id"], reason="Changed my mind"
        )
        listed = await session.call("list_patient_appointments", patient_ref=ref)
    assert released["status"] == "cancelled"
    assert released["message"] == "Hold released."
    assert held["appointment"]["id"] not in [a["id"] for a in listed["appointments"]]
    audit = (await clinic.audit("cancel_appointment"))[-1]
    assert audit["detail"]["path"] == "hold_released"


async def test_an_unknown_appointment_id_is_still_audited(clinic: Clinic) -> None:
    ((name, born, last4),) = await clinic.patients(1, established=True)
    missing = str(uuid.uuid4())
    async with clinic.connect() as session:
        ref = await session.verify(name, born, last4)
        failure = await session.fail("cancel_appointment", patient_ref=ref, appointment_id=missing, reason="Not needed")
    assert failure.code == "invalid_input"
    assert "no upcoming appointment" in failure.message
    audit = (await clinic.audit("cancel_appointment"))[-1]
    assert audit["outcome"] == "error"
    assert audit["appointment_id"] is None
    assert audit["detail"]["unknown_appointment_id"] == missing


async def test_refusals_in_resolvers_respect_the_rate_limit_and_are_audited(
    clinic: Clinic, monkeypatch: pytest.MonkeyPatch
) -> None:
    ((name, born, last4),) = await clinic.patients(1, established=True)
    async with clinic.connect() as session:
        ref = await session.verify(name, born, last4)
        slot = await clinic.open_slot(session)
        monkeypatch.setattr(clinic.deps.limiter, "exhausted", lambda key_id: True)
        refused = await session.fail(
            "book_appointment", **await booking_args(clinic, ref, slot["start"], slot["provider_id"])
        )
    assert refused.code == "rate_limited"
    assert len(session.asked) == 0  # nobody was asked to confirm a call that was going to be refused
    audit = (await clinic.audit("book_appointment"))[-1]
    assert audit["error_code"] == "rate_limited"


async def test_register_key_never_brings_back_a_revoked_key(clinic: Clinic) -> None:
    match = KEY_PATTERN.match(clinic.keys["revoked"])
    assert match
    digest = hashlib.sha256(match["secret"].encode()).digest()
    async with await AsyncConnection.connect(clinic.owner_url, row_factory=dict_row) as conn:
        assert not await _store_key(conn, match["id"], digest, "revived?", ["docs:read"], None)
        # Another secret under a live key's id is refused too: an id is never re-pointed.
        live = KEY_PATTERN.match(clinic.keys["assistant"])
        assert live
        assert not await _store_key(conn, live["id"], b"\0" * 32, "hijack?", ["docs:read"], None)
        await conn.commit()
    rows = await clinic.query("SELECT name, revoked_at FROM api_keys WHERE id = %s", match["id"])
    assert rows[0]["revoked_at"] is not None
    assert rows[0]["name"] != "revived?"
