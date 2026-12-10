"""Providers, open slots, holds, bookings and cancellations.

Slots are computed, not stored: weekly opening hours (local time) minus time off minus live appointments, on a
15-minute grid in America/New_York. The database has the last word on double booking: an exclusion constraint
allows one live (held or booked) appointment per provider, and per patient, at any instant. So two people taking
the same slot at the same moment get one booking and one `slot_unavailable`, not two bookings.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from uuid import UUID

from psycopg import AsyncConnection, errors
from psycopg.types.range import Range
from psycopg_pool import AsyncConnectionPool

from clinic_mcp.config import CLINIC_PHONE, CLINIC_TZ, SLOT_MINUTES
from clinic_mcp.db import Conn
from clinic_mcp.errors import ClinicError, invalid, not_found

LATE_CANCEL_WINDOW = timedelta(hours=24)
MAX_SEARCH_DAYS = 14
MAX_UPCOMING_PER_PATIENT = 3
"""Bookings and live holds one patient can have ahead at once, so one integration cannot fill a calendar."""

Row = dict[str, object]


# ---------------------------------------------------------------------------------------------------------------------
# Time on the clinic's clock


def to_local(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        raise invalid("Times need a UTC offset, e.g. 2026-03-10T09:15:00-04:00.")
    return moment.astimezone(CLINIC_TZ)


def describe(moment: datetime) -> str:
    """'Tue 10 Mar 2026, 9:15 AM ET' - what a person should hear."""
    local = to_local(moment)
    hour = local.strftime("%I").lstrip("0")
    return f"{local:%a} {local.day} {local:%b %Y}, {hour}:{local:%M %p} ET"


def _local_instant(day: date, clock: time) -> datetime | None:
    """The instant a wall-clock time happens on a day, or None if it does not exist (the hour skipped when
    daylight saving starts). A repeated hour (when it ends) resolves to its first occurrence."""
    naive = datetime.combine(day, clock)
    candidate = naive.replace(tzinfo=CLINIC_TZ, fold=0)
    if candidate.astimezone(UTC).astimezone(CLINIC_TZ).replace(tzinfo=None) != naive:
        return None
    return candidate


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """The n-th weekday (Monday=0) of a month; n=-1 for the last."""
    if n > 0:
        first = date(year, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = (date(year + month // 12, month % 12 + 1, 1)) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def closes_early(day: date) -> time | None:
    """When the clinic closes on a holiday or holiday eve (knowledge/hours-and-locations.md): midnight for a full
    closure, 1 PM on the day before Thanksgiving and on Christmas Eve, None on an ordinary day."""
    thanksgiving = _nth_weekday(day.year, 11, 3, 4)
    closed = {
        date(day.year, 1, 1),
        _nth_weekday(day.year, 5, 0, -1),  # Memorial Day
        date(day.year, 7, 4),
        _nth_weekday(day.year, 9, 0, 1),  # Labor Day
        thanksgiving,
        date(day.year, 12, 25),
    }
    if day in closed:
        return time.min
    if day in (thanksgiving - timedelta(days=1), date(day.year, 12, 24)):
        return time(13, 0)
    return None


def open_blocks(day: date, blocks: Sequence[tuple[time, time]]) -> list[tuple[time, time]]:
    """A provider's weekly hours on one day, cut short by holiday closures."""
    cutoff = closes_early(day)
    if cutoff is None:
        return list(blocks)
    return [(opens, min(closes, cutoff)) for opens, closes in blocks if opens < cutoff]


def grid_starts(day: date, blocks: Sequence[tuple[time, time]], minutes: int) -> list[datetime]:
    """Every start on the 15-minute grid where a visit of `minutes` fits inside one opening block."""
    starts: list[datetime] = []
    for opens, closes in blocks:
        block_start = _local_instant(day, opens)
        block_end = _local_instant(day, closes)
        if block_start is None or block_end is None:
            continue
        current = block_start
        while current + timedelta(minutes=minutes) <= block_end:
            local = current.astimezone(CLINIC_TZ)
            if local.minute % SLOT_MINUTES == 0:
                starts.append(local)
            current += timedelta(minutes=SLOT_MINUTES)
    return starts


def on_grid(moment: datetime) -> bool:
    local = to_local(moment)
    return local.minute % SLOT_MINUTES == 0 and local.second == 0 and local.microsecond == 0


# ---------------------------------------------------------------------------------------------------------------------
# Reference data


@dataclass(frozen=True, slots=True)
class VisitType:
    code: str
    name: str
    minutes: int
    new_patients_only: bool
    telehealth: bool
    description: str


@dataclass(frozen=True, slots=True)
class Provider:
    id: int
    name: str
    specialty: str
    accepting_new: bool
    visit_types: tuple[str, ...]
    bio: str


async def visit_types(pool: AsyncConnectionPool[Conn]) -> list[VisitType]:
    async with pool.connection() as conn:
        cur = await conn.execute(
            "SELECT code, name, minutes, new_patients_only, telehealth, description"
            " FROM visit_types ORDER BY minutes, code"
        )
        return [VisitType(**row) for row in await cur.fetchall()]  # type: ignore[arg-type]


async def providers(pool: AsyncConnectionPool[Conn], visit_type: str | None = None) -> list[Provider]:
    async with pool.connection() as conn:
        cur = await conn.execute(
            """SELECT p.id, p.full_name || ', ' || p.credentials AS name, p.specialty, p.accepting_new, p.bio,
                      array_agg(pvt.visit_type ORDER BY pvt.visit_type) AS visit_types
                 FROM providers p JOIN provider_visit_types pvt ON pvt.provider_id = p.id
                GROUP BY p.id
               HAVING %(vt)s::text IS NULL OR %(vt)s = ANY (array_agg(pvt.visit_type))
                ORDER BY p.full_name""",
            {"vt": visit_type},
        )
        return [
            Provider(
                int(row["id"]),  # type: ignore[call-overload]
                str(row["name"]),
                str(row["specialty"]),
                bool(row["accepting_new"]),
                tuple(row["visit_types"]),  # type: ignore[arg-type]
                str(row["bio"]),
            )
            for row in await cur.fetchall()
        ]


async def _visit_type(conn: AsyncConnection[Row], code: str) -> VisitType:
    cur = await conn.execute(
        "SELECT code, name, minutes, new_patients_only, telehealth, description FROM visit_types WHERE code = %s",
        (code,),
    )
    row = await cur.fetchone()
    if row is None:
        raise not_found(f"There is no visit type '{code}'.", "Use one of the codes list_providers shows.")
    return VisitType(**row)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------------------------------
# Open slots


@dataclass(frozen=True, slots=True)
class Slot:
    provider_id: int
    provider_name: str
    start: datetime
    end: datetime


@dataclass(frozen=True, slots=True)
class BookingRules:
    min_lead: timedelta
    horizon: timedelta


def _overlaps(start: datetime, end: datetime, busy: Sequence[tuple[datetime, datetime]]) -> bool:
    return any(start < busy_end and busy_start < end for busy_start, busy_end in busy)


async def find_slots(
    pool: AsyncConnectionPool[Conn],
    *,
    visit_type: str,
    date_from: date,
    date_to: date,
    rules: BookingRules,
    now: datetime,
    provider_id: int | None = None,
    limit: int = 20,
) -> list[Slot]:
    if date_to < date_from:
        raise invalid("date_to is before date_from.")
    if (date_to - date_from).days >= MAX_SEARCH_DAYS:
        raise invalid(f"Search at most {MAX_SEARCH_DAYS} days at a time.", "Narrow the date range.")
    async with pool.connection() as conn:
        vt = await _visit_type(conn, visit_type)
        cur = await conn.execute(
            """SELECT p.id, p.full_name || ', ' || p.credentials AS name
                 FROM providers p JOIN provider_visit_types pvt ON pvt.provider_id = p.id AND pvt.visit_type = %s
                WHERE %s::int IS NULL OR p.id = %s
                ORDER BY p.full_name""",
            (visit_type, provider_id, provider_id),
        )
        candidates = await cur.fetchall()
        if provider_id is not None and not candidates:
            raise not_found(f"Provider {provider_id} does not offer '{vt.name}' visits, or does not exist.")
        ids = [row["id"] for row in candidates]
        cur = await conn.execute(
            "SELECT provider_id, weekday, starts, ends FROM provider_hours WHERE provider_id = ANY(%s) ORDER BY starts",
            (ids,),
        )
        hours: dict[tuple[int, int], list[tuple[time, time]]] = {}
        for row in await cur.fetchall():
            hours.setdefault((row["provider_id"], row["weekday"]), []).append((row["starts"], row["ends"]))  # type: ignore[arg-type]
        cur = await conn.execute(
            "SELECT provider_id, day FROM provider_time_off WHERE provider_id = ANY(%s) AND day BETWEEN %s AND %s",
            (ids, date_from, date_to),
        )
        away = {(row["provider_id"], row["day"]) for row in await cur.fetchall()}
        window_start = datetime.combine(date_from, time.min, CLINIC_TZ)
        window_end = datetime.combine(date_to + timedelta(days=1), time.min, CLINIC_TZ)
        cur = await conn.execute(
            """SELECT provider_id, lower(during) AS starts, upper(during) AS ends FROM appointments
                WHERE provider_id = ANY(%s) AND during && tstzrange(%s, %s)
                  AND (status = 'booked' OR (status = 'held' AND hold_expires_at > now()))""",
            (ids, window_start, window_end),
        )
        busy: dict[int, list[tuple[datetime, datetime]]] = {}
        for row in await cur.fetchall():
            busy.setdefault(row["provider_id"], []).append((row["starts"], row["ends"]))  # type: ignore[arg-type]

    earliest = now + rules.min_lead
    latest = now + rules.horizon
    length = timedelta(minutes=vt.minutes)
    slots: list[Slot] = []
    day = date_from
    while day <= date_to:
        for row in candidates:
            pid = int(row["id"])  # type: ignore[call-overload]
            if (pid, day) in away:
                continue
            for start in grid_starts(day, open_blocks(day, hours.get((pid, day.isoweekday()), [])), vt.minutes):
                end = start + length
                if earliest <= start <= latest and not _overlaps(start, end, busy.get(pid, [])):
                    slots.append(Slot(pid, str(row["name"]), start, end))
        day += timedelta(days=1)
    slots.sort(key=lambda slot: (slot.start, slot.provider_name))
    return slots[:limit]


# ---------------------------------------------------------------------------------------------------------------------
# Booking


@dataclass(frozen=True, slots=True)
class BookingPlan:
    provider_id: int
    provider_name: str
    provider_accepting_new: bool
    visit: VisitType
    start: datetime
    end: datetime

    @property
    def summary(self) -> str:
        return f"{self.visit.name} ({self.visit.minutes} min) with {self.provider_name} on {describe(self.start)}"


async def plan_booking(
    pool: AsyncConnectionPool[Conn],
    *,
    provider_id: int,
    visit_type: str,
    start: datetime,
    patient_id: int,
    rules: BookingRules,
    now: datetime,
) -> BookingPlan:
    """Everything that can be checked before asking the patient to confirm. The final word on availability is the
    insert itself."""
    if not on_grid(start):
        raise invalid("Appointments start on the quarter hour (:00, :15, :30, :45), Eastern time.")
    local = to_local(start)
    if start < now + rules.min_lead:
        raise invalid(
            "That time is too soon to book.", f"Offer a slot at least {rules.min_lead} from now, or the front desk."
        )
    if start > now + rules.horizon:
        raise invalid(f"Bookings open {rules.horizon.days} days ahead. That date is further out.")
    async with pool.connection() as conn:
        vt = await _visit_type(conn, visit_type)
        cur = await conn.execute(
            """SELECT p.full_name || ', ' || p.credentials AS name, p.accepting_new
                 FROM providers p JOIN provider_visit_types pvt ON pvt.provider_id = p.id AND pvt.visit_type = %s
                WHERE p.id = %s""",
            (visit_type, provider_id),
        )
        provider = await cur.fetchone()
        if provider is None:
            raise not_found(f"Provider {provider_id} does not offer '{vt.name}' visits, or does not exist.")
        await _check_patient(conn, vt, str(provider["name"]), bool(provider["accepting_new"]), patient_id)
        cur = await conn.execute(
            """SELECT EXISTS (SELECT 1 FROM provider_time_off WHERE provider_id = %s AND day = %s) AS away,
                      ARRAY(SELECT ARRAY[starts, ends] FROM provider_hours
                             WHERE provider_id = %s AND weekday = %s ORDER BY starts) AS blocks""",
            (provider_id, local.date(), provider_id, local.isoweekday()),
        )
        found = await cur.fetchone()
    assert found is not None
    blocks = open_blocks(local.date(), [(block[0], block[1]) for block in found["blocks"]])  # type: ignore[attr-defined]
    if found["away"] or local not in grid_starts(local.date(), blocks, vt.minutes):
        raise ClinicError(
            "outside_hours",
            f"{provider['name']} is not seeing patients for a {vt.minutes}-minute visit at {describe(start)}.",
            "Use find_available_slots to pick an open time.",
        )
    return BookingPlan(
        provider_id,
        str(provider["name"]),
        bool(provider["accepting_new"]),
        vt,
        local,
        local + timedelta(minutes=vt.minutes),
    )


async def _check_patient(
    conn: AsyncConnection[Row], visit: VisitType, provider_name: str, accepting_new: bool, patient_id: int
) -> None:
    """The rules that depend on the patient's history. Run when planning, and again inside the booking
    transaction (under the patient's lock), since the history can change in between."""
    cur = await conn.execute(
        """SELECT EXISTS (SELECT 1 FROM appointments
                           WHERE patient_id = %(p)s AND status = 'booked' AND lower(during) < now()) AS seen,
                  (SELECT count(*) FROM appointments
                    WHERE patient_id = %(p)s AND upper(during) > now()
                      AND (status = 'booked' OR (status = 'held' AND hold_expires_at > now()))) AS upcoming""",
        {"p": patient_id},
    )
    row = await cur.fetchone()
    assert row is not None
    established = bool(row["seen"])  # seen before = a past visit, not just a future booking
    if visit.new_patients_only and established:
        raise invalid(f"'{visit.name}' is for new patients. This patient has been seen before.")
    if not established and not accepting_new:
        raise invalid(f"{provider_name} is not accepting new patients.", "Offer another provider.")
    if int(row["upcoming"]) >= MAX_UPCOMING_PER_PATIENT:  # type: ignore[call-overload]
        raise ClinicError(
            "too_many_appointments",
            f"This patient already has {MAX_UPCOMING_PER_PATIENT} upcoming appointments or holds.",
            "Check list_patient_appointments; cancel one first, or ask the patient to call the front desk.",
        )


def _slot_error(error: errors.ExclusionViolation) -> ClinicError:
    if error.diag.constraint_name == "one_live_appointment_per_patient":
        return ClinicError(
            "slot_unavailable",
            "The patient already has an appointment that overlaps that time.",
            "Check list_patient_appointments, then pick another time.",
        )
    return ClinicError(
        "slot_unavailable", "That time was just taken.", "Use find_available_slots again and offer another time."
    )


async def _release_expired_holds(conn: AsyncConnection[Row], plan: BookingPlan, patient_id: int) -> None:
    """Expired holds still count for the exclusion constraint until they are swept; sweep the ones in the way."""
    await conn.execute(
        """UPDATE appointments SET status = 'expired', updated_at = now()
            WHERE status = 'held' AND hold_expires_at <= now()
              AND (provider_id = %s OR patient_id = %s) AND during && tstzrange(%s, %s)""",
        (plan.provider_id, patient_id, plan.start, plan.end),
    )


@dataclass(frozen=True, slots=True)
class Appointment:
    id: UUID
    status: str
    provider_name: str
    visit_name: str
    start: datetime
    end: datetime
    hold_expires_at: datetime | None
    reason: str


_APPOINTMENT_SELECT = """
SELECT a.id, a.status::text AS status, p.full_name || ', ' || p.credentials AS provider_name, v.name AS visit_name,
       lower(a.during) AS start, upper(a.during) AS "end", a.hold_expires_at, a.reason
  FROM appointments a JOIN providers p ON p.id = a.provider_id JOIN visit_types v ON v.code = a.visit_type
"""


def _appointment(row: Row) -> Appointment:
    return Appointment(**row)  # type: ignore[arg-type]


async def _fetch(conn: AsyncConnection[Row], appointment_id: UUID) -> Appointment:
    cur = await conn.execute(_APPOINTMENT_SELECT + " WHERE a.id = %s", (appointment_id,))
    row = await cur.fetchone()
    assert row is not None
    return _appointment(row)


async def create_appointment(
    conn: AsyncConnection[Row],
    plan: BookingPlan,
    *,
    patient_id: int,
    key_id: str,
    reason: str,
    hold_for: timedelta | None,
) -> Appointment:
    """Book (hold_for=None, the patient confirmed) or hold the slot. Runs in the caller's transaction."""
    # One booking per patient at a time, so the history checks below cannot race another booking for them.
    await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended('patient-booking', %s))", (patient_id,))
    await _check_patient(conn, plan.visit, plan.provider_name, plan.provider_accepting_new, patient_id)
    await _release_expired_holds(conn, plan, patient_id)
    try:
        async with conn.transaction():  # a savepoint: the caller's transaction survives a conflict
            cur = await conn.execute(
                """INSERT INTO appointments (provider_id, patient_id, visit_type, during, status, reason,
                                             hold_expires_at, booked_via, created_by_key)
                   VALUES (%s, %s, %s, %s, %s, %s, now() + %s, %s, %s) RETURNING id""",
                (
                    plan.provider_id,
                    patient_id,
                    plan.visit.code,
                    Range(plan.start, plan.end, "[)"),
                    "held" if hold_for else "booked",
                    reason,
                    hold_for,
                    None if hold_for else "confirmed_in_dialog",
                    key_id,
                ),
            )
            row = await cur.fetchone()
    except errors.ExclusionViolation as error:
        raise _slot_error(error) from error
    assert row is not None
    return await _fetch(conn, row["id"])  # type: ignore[arg-type]


async def confirm_hold(conn: AsyncConnection[Row], *, hold_id: UUID, patient_id: int, key_id: str) -> Appointment:
    cur = await conn.execute(
        """UPDATE appointments SET status = 'booked', booked_via = 'hold_confirmed', hold_expires_at = NULL,
                                   updated_at = now()
            WHERE id = %s AND patient_id = %s AND created_by_key = %s AND status = 'held' AND hold_expires_at > now()
              AND lower(during) > now()
        RETURNING id""",
        (hold_id, patient_id, key_id),
    )
    if await cur.fetchone():
        return await _fetch(conn, hold_id)
    cur = await conn.execute(
        "SELECT status::text AS status FROM appointments WHERE id = %s AND patient_id = %s AND created_by_key = %s",
        (hold_id, patient_id, key_id),
    )
    row = await cur.fetchone()
    if row is None:
        raise not_found("There is no hold with that id for this patient.")
    if row["status"] == "booked":
        return await _fetch(conn, hold_id)  # confirming twice is harmless
    raise ClinicError(
        "hold_expired",
        "The hold on that time has expired or was released.",
        "Check the slot with find_available_slots and book again.",
    )


async def cancel(
    conn: AsyncConnection[Row],
    *,
    appointment_id: UUID,
    patient_id: int,
    key_id: str,
    reason: str,
    staff_override: bool,
    now: datetime,
) -> tuple[Appointment, bool]:
    """Cancel a booking or release a hold. Returns the appointment and whether it was a late cancellation.

    Inside 24 hours of the start a booking can only be cancelled with a staff override (the caller checks the
    scope); holds can always be released.
    """
    cur = await conn.execute(
        """SELECT status::text AS status, lower(during) AS start FROM appointments
            WHERE id = %s AND patient_id = %s FOR UPDATE""",
        (appointment_id, patient_id),
    )
    row = await cur.fetchone()
    if row is None:
        raise not_found("This patient has no appointment with that id.")
    status, start = str(row["status"]), row["start"]
    assert isinstance(start, datetime)
    if status in ("cancelled", "expired"):
        raise invalid(f"That appointment is already {status}.")
    if start <= now:
        raise invalid("That appointment has already started or passed.")
    late = status == "booked" and start - now < LATE_CANCEL_WINDOW
    if late and not staff_override:
        raise ClinicError(
            "late_cancellation",
            f"Appointments within 24 hours of the start cannot be cancelled online (this one is {describe(start)}).",
            f"The patient should call the front desk at {CLINIC_PHONE}; offer request_staff_handoff with topic "
            "'scheduling'. A late cancellation may carry the fee in the cancellation policy.",
        )
    await conn.execute(
        """UPDATE appointments SET status = 'cancelled', cancelled_at = now(), cancelled_by_key = %s,
                                   cancel_reason = %s, late_cancel_override = %s, hold_expires_at = NULL,
                                   updated_at = now()
            WHERE id = %s""",
        (key_id, reason, late, appointment_id),
    )
    return await _fetch(conn, appointment_id), late


async def patient_appointments(pool: AsyncConnectionPool[Conn], patient_id: int) -> list[Appointment]:
    """Upcoming bookings and live holds, soonest first."""
    async with pool.connection() as conn:
        cur = await conn.execute(
            _APPOINTMENT_SELECT
            + """ WHERE a.patient_id = %s AND upper(a.during) > now()
                    AND (a.status = 'booked' OR (a.status = 'held' AND a.hold_expires_at > now()))
                  ORDER BY lower(a.during)""",
            (patient_id,),
        )
        return [_appointment(row) for row in await cur.fetchall()]


async def sweep_expired_holds(pool: AsyncConnectionPool[Conn]) -> int:
    async with pool.connection() as conn, conn.transaction():
        cur = await conn.execute(
            "UPDATE appointments SET status = 'expired', updated_at = now()"
            " WHERE status = 'held' AND hold_expires_at <= now()"
        )
        return cur.rowcount
