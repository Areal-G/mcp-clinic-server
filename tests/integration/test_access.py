"""Who may do what: patient verification and lockout, API keys and scopes, staff handoff, the audit trail."""

from __future__ import annotations

import random
import string
from datetime import date

import pytest
from psycopg import AsyncConnection
from psycopg.errors import InsufficientPrivilege, RaiseException

from clinic_mcp import identity, scheduling
from clinic_mcp.auth import verify_key
from clinic_mcp.errors import ClinicError
from clinic_mcp.server import RateLimiter

from .conftest import Clinic

pytestmark = pytest.mark.anyio

ALL_TOOLS = [
    "search_clinic_info",
    "list_providers",
    "find_available_slots",
    "verify_patient",
    "list_patient_appointments",
    "book_appointment",
    "confirm_appointment",
    "cancel_appointment",
    "request_staff_handoff",
]


async def test_verification_ignores_accents_case_and_spacing(clinic: Clinic) -> None:
    async with clinic.connect() as session:
        exact = await session.call(
            "verify_patient", full_name="María José Núñez", date_of_birth="1992-11-03", phone_last4="0187"
        )
        folded = await session.call(
            "verify_patient", full_name="  maria  jose NUNEZ ", date_of_birth="1992-11-03", phone_last4="0187"
        )
    assert exact["first_name"] == folded["first_name"] == "María"


async def test_twins_with_one_birthday_are_told_apart_by_phone(clinic: Clinic) -> None:
    async with clinic.connect() as session:
        first = await session.verify("Casey Morgan", "1978-01-30", "0119")
        second = await session.verify("Casey Morgan", "1978-01-30", "0120")
    refs = clinic.deps.references
    key = clinic.principals["assistant"].key_id
    assert refs.check(first, key).patient_id != refs.check(second, key).patient_id


async def test_a_child_on_a_parents_phone_is_a_separate_patient(clinic: Clinic) -> None:
    async with clinic.connect() as session:
        parent = await session.call(
            "verify_patient", full_name="Jordan Avery Blake", date_of_birth="1985-04-12", phone_last4="0142"
        )
        child = await session.call(
            "verify_patient", full_name="Theo Blake", date_of_birth="2016-06-21", phone_last4="0142"
        )
    assert (parent["first_name"], child["first_name"]) == ("Jordan", "Theo")


@pytest.mark.parametrize(
    ("name", "born", "last4"),
    [
        ("Jordan Avery Blake", "1985-04-12", "9999"),  # wrong phone
        ("Jordan Avery Blake", "1985-04-13", "0142"),  # wrong birthday
        ("Jordan Blake", "1985-04-12", "0142"),  # not the full name
        ("Nobody Here", "1990-01-01", "0000"),  # not a patient
    ],
)
async def test_every_mismatch_gets_the_same_answer(clinic: Clinic, name: str, born: str, last4: str) -> None:
    async with clinic.connect() as session:
        failure = await session.fail("verify_patient", full_name=name, date_of_birth=born, phone_last4=last4)
    assert failure.code == "verification_failed"
    assert failure.message == "Those details do not match a patient record."


async def test_five_misses_pause_verification_even_with_the_right_details(clinic: Clinic) -> None:
    ((name, born, last4),) = await clinic.patients(1)
    wrong = "0000" if last4 != "0000" else "1111"
    async with clinic.connect() as session:
        for _ in range(identity.MAX_FAILURES_PER_PERSON):
            missed = await session.fail("verify_patient", full_name=name, date_of_birth=born, phone_last4=wrong)
            assert missed.code == "verification_failed"
        locked = await session.fail("verify_patient", full_name=name, date_of_birth=born, phone_last4=last4)
        # Another person is not affected.
        await session.verify(*(await clinic.patients(2))[1])
    assert locked.code == "verification_locked"
    assert "(555) 010-0100" in locked.text
    rows = await clinic.query(
        "SELECT outcome, error_code, patient_id, detail FROM audit_log WHERE tool = 'verify_patient' ORDER BY id DESC"
        " LIMIT 2 OFFSET 1"
    )
    assert rows[0]["outcome"] == "locked"
    assert rows[1]["outcome"] == "denied"
    # Nothing the caller typed is stored: no name, no birthday, no digits.
    for row in rows:
        assert row["patient_id"] is None
        assert name.split()[0] not in str(row["detail"])


async def test_one_key_cannot_guess_its_way_through_many_people(clinic: Clinic) -> None:
    key = clinic.principals["revoked"].key_id  # any key id: the limit is counted per key
    for i in range(identity.MAX_FAILURES_PER_KEY):
        with pytest.raises(ClinicError, match="do not match"):
            await verify(clinic, key, f"Guess {i}", date(1990, 1, 1), "0000")
    with pytest.raises(ClinicError) as caught:
        await verify(clinic, key, "Jordan Avery Blake", date(1985, 4, 12), "0142")
    assert caught.value.code == "verification_locked"


async def verify(clinic: Clinic, key: str, name: str, born: date, last4: str) -> identity.Verification:
    return await identity.verify_patient(clinic.deps.pool, clinic.deps.attempts, key, name, born, last4)


async def attempts_on(clinic: Clinic, name: str) -> int:
    rows = await clinic.query(
        "SELECT count(*) AS n FROM verification_attempts WHERE name_hash = %s", clinic.deps.attempts.name(name)
    )
    return int(rows[0]["n"])


async def test_guessing_the_birth_date_pauses_the_name_and_paused_attempts_are_not_counted(clinic: Clinic) -> None:
    key = clinic.principals["expired"].key_id  # its own per-key count
    name = "Casey " + "".join(random.choice(string.ascii_lowercase) for _ in range(12))  # unused by other tests
    for day in range(1, identity.MAX_FAILURES_PER_NAME + 1):
        with pytest.raises(ClinicError, match="do not match"):
            await verify(clinic, key, name, date(1978, 2, day), "0119")
    assert await attempts_on(clinic, name) == identity.MAX_FAILURES_PER_NAME
    for _ in range(3):
        with pytest.raises(ClinicError) as caught:
            await verify(clinic, key, name, date(1978, 1, 30), "0119")  # now right, but paused
        assert caught.value.code == "verification_locked"
    # Refused attempts are not recorded as failures, so they cannot keep the pause going.
    assert await attempts_on(clinic, name) == identity.MAX_FAILURES_PER_NAME
    # The table holds keyed hashes only.
    rows = await clinic.query("SELECT subject_hash, name_hash FROM verification_attempts LIMIT 1")
    assert len(bytes(rows[0]["name_hash"])) == 32


async def test_keys_see_only_the_tools_their_scopes_allow(clinic: Clinic) -> None:
    async with clinic.connect("assistant") as session:
        tools = (await session.client.list_tools()).tools
    async with clinic.connect("docs_only") as session:
        docs_tools = [t.name for t in (await session.client.list_tools()).tools]
        handoff = await session.fail("request_staff_handoff", topic="other", summary="Please call me back.")
        booking = await session.fail(
            "book_appointment",
            patient_ref="x",
            provider_id=1,
            visit_type="follow_up",
            start="2030-01-07T09:00:00-05:00",
            reason="x",
        )
    assert [t.name for t in tools] == ALL_TOOLS
    assert docs_tools == ["search_clinic_info"]
    assert handoff.code == booking.code == "forbidden"
    hints = {t.name: t.annotations for t in tools}
    cancel, search = hints["cancel_appointment"], hints["search_clinic_info"]
    assert cancel is not None
    assert search is not None
    assert cancel.destructive_hint is True
    assert search.read_only_hint is True
    assert all(t.output_schema for t in tools)


async def test_revoked_expired_and_malformed_keys_do_not_authenticate(clinic: Clinic) -> None:
    pool = clinic.deps.pool
    assert await verify_key(pool, clinic.keys["assistant"]) is not None
    assert await verify_key(pool, clinic.keys["revoked"]) is None
    assert await verify_key(pool, clinic.keys["expired"]) is None
    real = clinic.keys["assistant"]
    middle = len(real) // 2
    assert await verify_key(pool, real[:middle] + ("A" if real[middle] != "A" else "B") + real[middle + 1 :]) is None
    assert await verify_key(pool, "hfc_short") is None
    assert await verify_key(pool, "") is None


async def test_handoff_creates_a_ticket_and_flags_emergencies(clinic: Clinic) -> None:
    async with clinic.connect() as session:
        ref = await session.verify("Jordan Avery Blake", "1985-04-12", "0142")
        routine = await session.call(
            "request_staff_handoff", topic="billing", summary="Question about a bill from March.", patient_ref=ref
        )
        urgent = await session.call(
            "request_staff_handoff",
            topic="clinical_question",
            summary="My mother has slurred speech since this morning, what should we do?",
            urgency="routine",
            callback_phone="2075550100",
        )
    assert routine["urgency"] == "routine"
    assert routine["emergency"] is None
    assert urgent["urgency"] == "urgent"
    assert "911" in urgent["emergency"]["advice"]
    rows = await clinic.query(
        "SELECT topic, urgency, emergency_flag, patient_id IS NOT NULL AS has_patient FROM staff_handoffs"
        " WHERE id = ANY(%s::uuid[]) ORDER BY created_at",
        [routine["ticket_id"], urgent["ticket_id"]],
    )
    assert rows == [
        {"topic": "billing", "urgency": "routine", "emergency_flag": False, "has_patient": True},
        {"topic": "clinical_question", "urgency": "urgent", "emergency_flag": True, "has_patient": False},
    ]


async def test_the_audit_log_cannot_be_changed(clinic: Clinic) -> None:
    async with clinic.connect() as session:
        await session.call("list_providers")
    async with await AsyncConnection.connect(clinic.app_url, autocommit=True) as app:
        with pytest.raises(InsufficientPrivilege):
            await app.execute("UPDATE audit_log SET outcome = 'ok'")
    async with await AsyncConnection.connect(clinic.owner_url, autocommit=True) as owner:
        with pytest.raises(RaiseException, match="append-only"):
            await owner.execute("DELETE FROM audit_log")


async def test_the_app_role_cannot_edit_patients_or_rewrite_appointments(clinic: Clinic) -> None:
    async with await AsyncConnection.connect(clinic.app_url, autocommit=True) as app:
        with pytest.raises(InsufficientPrivilege):
            await app.execute("UPDATE patients SET phone = '0000000000'")
        with pytest.raises(InsufficientPrivilege):
            await app.execute("DELETE FROM appointments")
        with pytest.raises(InsufficientPrivilege):
            await app.execute("UPDATE appointments SET patient_id = 1")


async def test_rate_limit_applies_per_key(clinic: Clinic, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clinic.deps, "limiter", RateLimiter(2))
    async with clinic.connect("assistant") as session:
        await session.call("list_providers")
        await session.call("list_providers")
        limited = await session.fail("list_providers")
    async with clinic.connect("staff") as session:
        await session.call("list_providers")
    assert limited.code == "rate_limited"


async def test_unexpected_errors_reach_the_model_without_internals(
    clinic: Clinic, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(*_: object, **__: object) -> None:
        raise RuntimeError("connection to 10.0.0.7 refused: password authentication failed for clinic_app")

    monkeypatch.setattr(scheduling, "find_slots", broken)
    async with clinic.connect() as session:
        failure = await session.fail(
            "find_available_slots", visit_type="follow_up", date_from="2030-01-07", date_to="2030-01-08"
        )
    assert failure.code == "internal"
    assert "10.0.0.7" not in failure.text
    assert "clinic_app" not in failure.text
    row = (await clinic.audit("find_available_slots"))[-1]
    assert (row["outcome"], row["error_code"]) == ("error", "internal")


async def test_front_desk_prompt_carries_the_rules_and_the_date(clinic: Clinic) -> None:
    async with clinic.connect() as session:
        prompt = await session.client.get_prompt("front_desk", {"patient_first_name": "Ana"})
    text = prompt.messages[0].content.text  # type: ignore[union-attr]
    assert "The patient's first name is Ana." in text
    assert "Today is" in text
    assert "911" in text
