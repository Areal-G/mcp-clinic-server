from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import anyio
import pytest

from .conftest import Clinic

pytestmark = pytest.mark.anyio

JORDAN = ("Jordan Avery Blake", "1985-04-12", "0142")


async def test_verified_patient_books_after_saying_yes(clinic: Clinic) -> None:
    ((name, born, last4),) = await clinic.patients(1, established=True)
    async with clinic.connect(answer="accept") as session:
        ref = await session.verify(name, born, last4)
        slot = await clinic.open_slot(session)
        result = await session.call(
            "book_appointment",
            patient_ref=ref,
            provider_id=slot["provider_id"],
            visit_type="follow_up",
            start=slot["start"],
            reason="Blood pressure check",
        )
        listed = await session.call("list_patient_appointments", patient_ref=ref)
    assert result["status"] == "booked"
    assert len(session.asked) == 1
    assert session.asked[0].startswith("Book this visit? ")
    assert slot["label"] in session.asked[0]
    assert [a["id"] for a in listed["appointments"]] == [result["appointment"]["id"]]
    row = (
        await clinic.query(
            "SELECT status, booked_via, reason FROM appointments WHERE id = %s", result["appointment"]["id"]
        )
    )[0]
    assert row == {"status": "booked", "booked_via": "confirmed_in_dialog", "reason": "Blood pressure check"}


@pytest.mark.parametrize("answer", ["say_no", "decline", "cancel"])
async def test_nothing_is_booked_unless_the_patient_says_yes(clinic: Clinic, answer: Any) -> None:
    ((name, born, last4),) = await clinic.patients(1, established=True)
    async with clinic.connect(answer=answer) as session:
        ref = await session.verify(name, born, last4)
        slot = await clinic.open_slot(session, days_ahead=4)
        result = await session.call(
            "book_appointment",
            patient_ref=ref,
            provider_id=slot["provider_id"],
            visit_type="follow_up",
            start=slot["start"],
            reason="Check-up",
        )
        listed = await session.call("list_patient_appointments", patient_ref=ref)
    assert result["status"] == "not_booked"
    assert len(session.asked) == 1
    assert listed["appointments"] == []
    audit = (await clinic.audit("book_appointment"))[-1]
    assert audit["outcome"] == "ok"
    assert audit["appointment_id"] is None
    assert (
        audit["detail"]["patient_answer"] == {"say_no": "said_no", "decline": "declined", "cancel": "cancelled"}[answer]
    )


async def test_without_dialogs_the_slot_is_held_then_confirmed(clinic: Clinic) -> None:
    ((name, born, last4),) = await clinic.patients(1, established=True)
    async with clinic.connect(answer=None) as session:
        ref = await session.verify(name, born, last4)
        slot = await clinic.open_slot(session, days_ahead=5)
        held = await session.call(
            "book_appointment",
            patient_ref=ref,
            provider_id=slot["provider_id"],
            visit_type="follow_up",
            start=slot["start"],
            reason="Thyroid results",
        )
        # Nobody else can take a held slot.
        same_day = await session.call(
            "find_available_slots",
            visit_type="follow_up",
            provider_id=slot["provider_id"],
            date_from=slot["start"][:10],
            date_to=slot["start"][:10],
            limit=50,
        )
        confirmed = await session.call("confirm_appointment", patient_ref=ref, appointment_id=held["appointment"]["id"])
        repeat = await session.call("confirm_appointment", patient_ref=ref, appointment_id=held["appointment"]["id"])
    assert held["status"] == "held"
    assert held["appointment"]["hold_expires_at"] is not None
    assert "confirm_appointment" in held["message"]
    assert slot["start"] not in [s["start"] for s in same_day["slots"]]
    assert confirmed["status"] == "booked"
    assert repeat["status"] == "booked"  # confirming twice is harmless
    row = (await clinic.query("SELECT status, booked_via FROM appointments WHERE id = %s", held["appointment"]["id"]))[
        0
    ]
    assert row == {"status": "booked", "booked_via": "hold_confirmed"}


async def test_an_expired_hold_cannot_be_confirmed_and_frees_the_slot(clinic: Clinic) -> None:
    ((name, born, last4),) = await clinic.patients(1, established=True)
    async with clinic.connect(answer=None) as session:
        ref = await session.verify(name, born, last4)
        slot = await clinic.open_slot(session, days_ahead=6)
        held = await session.call(
            "book_appointment",
            patient_ref=ref,
            provider_id=slot["provider_id"],
            visit_type="follow_up",
            start=slot["start"],
            reason="Results",
        )
        await clinic.query(
            "UPDATE appointments SET hold_expires_at = now() - interval '1 second' WHERE id = %s",
            held["appointment"]["id"],
        )
        failure = await session.fail("confirm_appointment", patient_ref=ref, appointment_id=held["appointment"]["id"])
        ((other_name, other_born, other_last4),) = await clinic.patients(1, established=True)
        other = await session.verify(other_name, other_born, other_last4)
        taken = await session.call(
            "book_appointment",
            patient_ref=other,
            provider_id=slot["provider_id"],
            visit_type="follow_up",
            start=slot["start"],
            reason="Results",
        )
    assert failure.code == "hold_expired"
    assert taken["status"] == "held"
    statuses = await clinic.query("SELECT status FROM appointments WHERE id = %s", held["appointment"]["id"])
    assert statuses == [{"status": "expired"}]


async def test_twenty_patients_racing_for_one_slot_get_exactly_one_booking(clinic: Clinic) -> None:
    people = await clinic.patients(20, established=True)
    async with clinic.connect() as session:
        slot = await clinic.open_slot(session, days_ahead=8)
    outcomes: list[str] = []

    async def attempt(person: tuple[str, str, str]) -> None:
        async with clinic.connect(answer="accept") as racer:
            ref = await racer.verify(*person)
            result = await racer.client.call_tool(
                "book_appointment",
                {
                    "patient_ref": ref,
                    "provider_id": slot["provider_id"],
                    "visit_type": "follow_up",
                    "start": slot["start"],
                    "reason": "Race",
                },
            )
            text = "".join(getattr(block, "text", "") for block in result.content)
            outcomes.append("booked" if not result.is_error else text.split("]")[0].split("[")[-1])

    async with anyio.create_task_group() as tasks:
        for person in people:
            tasks.start_soon(attempt, person)

    assert sorted(outcomes) == ["booked"] + ["slot_unavailable"] * 19
    live = await clinic.query(
        "SELECT count(*) AS n FROM appointments WHERE provider_id = %s AND lower(during) = %s AND status = 'booked'",
        slot["provider_id"],
        datetime.fromisoformat(slot["start"]),
    )
    assert live == [{"n": 1}]


async def test_a_patient_cannot_be_in_two_places_at_once(clinic: Clinic) -> None:
    ((name, born, last4),) = await clinic.patients(1, established=True)
    async with clinic.connect() as session:
        ref = await session.verify(name, born, last4)
        found = await session.call(
            "find_available_slots",
            visit_type="sick_visit",
            date_from=(clinic.today + timedelta(days=9)).isoformat(),
            date_to=(clinic.today + timedelta(days=13)).isoformat(),
            limit=50,
        )
        by_time: dict[str, list[dict[str, Any]]] = {}
        for slot in found["slots"]:
            by_time.setdefault(slot["start"], []).append(slot)
        first, second = next(group for group in by_time.values() if len(group) >= 2)[:2]
        await session.call(
            "book_appointment",
            patient_ref=ref,
            provider_id=first["provider_id"],
            visit_type="sick_visit",
            start=first["start"],
            reason="Sore throat",
        )
        clash = await session.fail(
            "book_appointment",
            patient_ref=ref,
            provider_id=second["provider_id"],
            visit_type="sick_visit",
            start=second["start"],
            reason="Sore throat",
        )
    assert clash.code == "slot_unavailable"
    assert "already has" in clash.message


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"start_shift": timedelta(minutes=7)}, "invalid_input"),
        ({"visit_type": "new_patient"}, "invalid_input"),
        ({"start": "2020-01-06T09:00:00-05:00"}, "invalid_input"),
        ({"provider_id": 999}, "not_found"),
        ({"reason": "crushing chest pain since an hour"}, "emergency"),
    ],
)
async def test_bad_bookings_are_refused_before_anyone_is_asked(
    clinic: Clinic, change: dict[str, Any], code: str
) -> None:
    ((name, born, last4),) = await clinic.patients(1, established=True)
    async with clinic.connect(answer="accept") as session:
        ref = await session.verify(name, born, last4)
        slot = await clinic.open_slot(session, days_ahead=10)
        start = datetime.fromisoformat(slot["start"]) + change.pop("start_shift", timedelta())
        arguments = {
            "patient_ref": ref,
            "provider_id": slot["provider_id"],
            "visit_type": "follow_up",
            "start": start.isoformat(),
            "reason": "Check",
        } | change
        failure = await session.fail("book_appointment", **arguments)
    assert failure.code == code
    assert session.asked == []
    if code == "emergency":
        assert "911" in failure.text


async def test_new_patient_visits_are_only_for_new_patients(clinic: Clinic) -> None:
    ((name, born, last4),) = await clinic.patients(1, established=False)
    async with clinic.connect() as session:
        ref = await session.verify(name, born, last4)
        slot = await clinic.open_slot(session, visit_type="new_patient", days_ahead=3)
        booked = await session.call(
            "book_appointment",
            patient_ref=ref,
            provider_id=slot["provider_id"],
            visit_type="new_patient",
            start=slot["start"],
            reason="First visit",
        )
    assert booked["status"] == "booked"


async def test_a_full_panel_does_not_take_new_patients(clinic: Clinic) -> None:
    ((name, born, last4),) = await clinic.patients(1, established=False)
    chen = (await clinic.query("SELECT id FROM providers WHERE full_name = 'Mei Chen'"))[0]["id"]
    async with clinic.connect() as session:
        ref = await session.verify(name, born, last4)
        slot = await clinic.open_slot(session, visit_type="sick_visit", provider_id=chen, days_ahead=3)
        refused = await session.fail(
            "book_appointment",
            patient_ref=ref,
            provider_id=chen,
            visit_type="sick_visit",
            start=slot["start"],
            reason="Ear pain",
        )
    assert refused.code == "invalid_input"
    assert "not accepting new patients" in refused.message


async def test_cancelling_needs_a_yes_and_frees_the_slot(clinic: Clinic) -> None:
    ((name, born, last4),) = await clinic.patients(1, established=True)
    async with clinic.connect(answer="accept") as session:
        ref = await session.verify(name, born, last4)
        slot = await clinic.open_slot(session, days_ahead=11)
        booked = await session.call(
            "book_appointment",
            patient_ref=ref,
            provider_id=slot["provider_id"],
            visit_type="follow_up",
            start=slot["start"],
            reason="Check",
        )
    appointment_id = booked["appointment"]["id"]
    async with clinic.connect(answer="decline") as session:
        ref = await session.verify(name, born, last4)
        kept = await session.call("cancel_appointment", patient_ref=ref, appointment_id=appointment_id, reason="x")
    async with clinic.connect(answer=None) as session:
        ref = await session.verify(name, born, last4)
        cannot = await session.fail("cancel_appointment", patient_ref=ref, appointment_id=appointment_id, reason="x")
    async with clinic.connect(answer="accept") as session:
        ref = await session.verify(name, born, last4)
        cancelled = await session.call(
            "cancel_appointment", patient_ref=ref, appointment_id=appointment_id, reason="Feeling better"
        )
        free_again = await session.call(
            "find_available_slots",
            visit_type="follow_up",
            provider_id=slot["provider_id"],
            date_from=slot["start"][:10],
            date_to=slot["start"][:10],
            limit=50,
        )
    assert kept["status"] == "kept"
    assert cannot.code == "cannot_confirm"
    assert cancelled["status"] == "cancelled"
    assert slot["start"] in [s["start"] for s in free_again["slots"]]


async def test_late_cancellation_is_refused_unless_staff_override(
    clinic: Clinic, monkeypatch: pytest.MonkeyPatch
) -> None:
    ((name, born, last4),) = await clinic.patients(1, established=True)
    async with clinic.connect() as session:
        ref = await session.verify(name, born, last4)
        slot = await clinic.open_slot(session, days_ahead=12)
        booked = await session.call(
            "book_appointment",
            patient_ref=ref,
            provider_id=slot["provider_id"],
            visit_type="follow_up",
            start=slot["start"],
            reason="Check",
        )
    appointment_id = booked["appointment"]["id"]
    # Pretend it is now 3 hours before the visit.
    monkeypatch.setattr(clinic.deps, "now", lambda: datetime.fromisoformat(slot["start"]) - timedelta(hours=3))
    async with clinic.connect("assistant") as session:
        ref = await session.verify(name, born, last4)
        late = await session.fail("cancel_appointment", patient_ref=ref, appointment_id=appointment_id, reason="x")
        no_override = await session.fail(
            "cancel_appointment", patient_ref=ref, appointment_id=appointment_id, reason="x", staff_override=True
        )
    async with clinic.connect("staff") as session:
        ref = await session.verify(name, born, last4)
        done = await session.call(
            "cancel_appointment",
            patient_ref=ref,
            appointment_id=appointment_id,
            reason="Family emergency, fee waived",
            staff_override=True,
        )
    assert late.code == "late_cancellation"
    assert "(555) 010-0100" in late.text
    assert no_override.code == "forbidden"
    assert done["status"] == "cancelled"
    assert "override" in done["message"].lower()
    row = (
        await clinic.query(
            "SELECT late_cancel_override, cancelled_by_key FROM appointments WHERE id = %s", appointment_id
        )
    )[0]
    assert row == {"late_cancel_override": True, "cancelled_by_key": clinic.principals["staff"].key_id}


async def test_one_patient_cannot_touch_another_patients_appointment(clinic: Clinic) -> None:
    (a_name, a_born, a_last4), (b_name, b_born, b_last4) = await clinic.patients(2, established=True)
    async with clinic.connect() as session:
        a_ref = await session.verify(a_name, a_born, a_last4)
        b_ref = await session.verify(b_name, b_born, b_last4)
        slot = await clinic.open_slot(session, days_ahead=7)
        booked = await session.call(
            "book_appointment",
            patient_ref=a_ref,
            provider_id=slot["provider_id"],
            visit_type="follow_up",
            start=slot["start"],
            reason="Check",
        )
        refused = await session.fail(
            "cancel_appointment", patient_ref=b_ref, appointment_id=booked["appointment"]["id"], reason="x"
        )
    assert refused.code == "invalid_input"
    assert session.asked[-1].startswith("Book")  # no cancel dialog was shown


async def test_a_patient_reference_does_not_work_under_another_key(clinic: Clinic) -> None:
    async with clinic.connect("assistant") as session:
        ref = await session.verify(*JORDAN)
    async with clinic.connect("staff") as session:
        refused = await session.fail("list_patient_appointments", patient_ref=ref)
    assert refused.code == "not_verified"
