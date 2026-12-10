"""Demo data: providers, hours, visit types, made-up patients and appointments around today's date.

Every person here is invented. Phone numbers use the 555-01xx range reserved for fiction.
"""

from __future__ import annotations

import random
from datetime import date, datetime, time, timedelta

from psycopg import AsyncConnection
from psycopg.types.range import Range

from clinic_mcp.config import CLINIC_TZ
from clinic_mcp.identity import name_key
from clinic_mcp.scheduling import open_blocks

SEED_KEY_ID = "seedsystem"
"""Owns the demo appointments. Revoked from the start: it cannot sign in."""

VISIT_TYPES = [
    ("new_patient", "New patient visit", 60, True, False, "First visit: history, exam and care plan."),
    ("annual_physical", "Annual physical", 45, False, False, "Yearly check-up and preventive screening."),
    ("follow_up", "Follow-up visit", 30, False, False, "Review of an ongoing condition or recent results."),
    ("sick_visit", "Sick visit", 15, False, False, "A new, minor illness: cough, fever, rash, sore throat."),
    ("telehealth_follow_up", "Video follow-up", 15, False, True, "Short follow-up by video."),
    ("well_child", "Well-child visit", 30, False, False, "Check-up and vaccines for children up to 17."),
]

# (name, credentials, specialty, accepting new, bio, visit types, weekly hours {iso weekday: [(start, end)]})
_WEEKDAY_SPLIT = {d: [(time(8), time(12)), (time(13), time(17))] for d in range(1, 6)}
PROVIDERS = [
    (
        "Lena Ortiz",
        "MD",
        "Family medicine",
        True,
        "Family physician with a focus on diabetes and heart health. Speaks English and Spanish.",
        ["new_patient", "annual_physical", "follow_up", "sick_visit", "telehealth_follow_up"],
        _WEEKDAY_SPLIT,
    ),
    (
        "Samuel Okafor",
        "DO",
        "Family medicine",
        True,
        "Osteopathic family physician; sports injuries and back pain. Saturday mornings.",
        ["new_patient", "annual_physical", "follow_up", "sick_visit", "well_child"],
        {
            1: [(time(9), time(12, 30)), (time(13, 30), time(18))],
            2: [(time(9), time(12, 30)), (time(13, 30), time(18))],
            4: [(time(9), time(12, 30)), (time(13, 30), time(18))],
            6: [(time(9), time(13))],
        },
    ),
    (
        "Priya Raman",
        "NP",
        "Family medicine and women's health",
        True,
        "Nurse practitioner: women's health, contraception and preventive care.",
        ["new_patient", "annual_physical", "follow_up", "telehealth_follow_up"],
        {d: [(time(8, 30), time(12)), (time(12, 45), time(16, 30))] for d in range(2, 6)},
    ),
    (
        "Mei Chen",
        "MD",
        "Pediatrics",
        False,
        "Pediatrician. Her panel is full; new pediatric patients see Dr. Okafor.",
        ["well_child", "sick_visit", "follow_up"],
        {d: [(time(8), time(12)), (time(13), time(16))] for d in range(1, 5)},
    ),
    (
        "Marcus Bell",
        "PA",
        "Same-day care",
        True,
        "Physician assistant for same-day sick visits.",
        ["sick_visit"],
        {d: [(time(8), time(12)), (time(12, 30), time(17))] for d in range(1, 6)},
    ),
]

_FIRST = [
    "Ana",
    "Ben",
    "Chloe",
    "Dev",
    "Elena",
    "Farid",
    "Grace",
    "Hiro",
    "Isla",
    "Jonah",
    "Kemi",
    "Liam",
    "Maya",
    "Noah",
    "Olivia",
    "Pedro",
    "Quinn",
    "Rosa",
    "Sam",
    "Tara",
    "Uma",
    "Victor",
    "Wen",
    "Yusuf",
    "Zoe",
]
_LAST = [
    "Alvarez",
    "Brooks",
    "Castillo",
    "Dubois",
    "Eriksen",
    "Fitzgerald",
    "Goldberg",
    "Haddad",
    "Ivanova",
    "Jensen",
    "Kowalski",
    "Lindqvist",
    "Moreau",
    "Nakamura",
    "O'Connell",
    "Petrova",
    "Quintero",
    "Rahman",
    "Silva",
    "Tanaka",
]

# Fixed patients the tests and the demo use. Everyone else is generated.
FIXED_PATIENTS = [
    ("Jordan Avery Blake", date(1985, 4, 12), "2075550142"),
    ("María José Núñez", date(1992, 11, 3), "2075550187"),
    ("Theo Blake", date(2016, 6, 21), "2075550142"),  # a child on his parent's phone
    ("Casey Morgan", date(1978, 1, 30), "2075550119"),  # has a twin with the same birthday below
    ("Casey Morgan", date(1978, 1, 30), "2075550120"),
]


async def is_seeded(conn: AsyncConnection[dict[str, object]]) -> bool:
    cur = await conn.execute("SELECT EXISTS (SELECT 1 FROM providers) AS seeded")
    row = await cur.fetchone()
    return bool(row and row["seeded"])


async def seed(
    conn: AsyncConnection[dict[str, object]], *, today: date | None = None, rng_seed: int = 7
) -> dict[str, int]:
    """Insert the demo data in the caller's transaction. Appointments are placed relative to `today` (Eastern)."""
    rng = random.Random(rng_seed)  # noqa: S311 - repeatable demo data, not security
    today = today or datetime.now(CLINIC_TZ).date()

    await conn.execute(
        "INSERT INTO api_keys (id, name, secret_sha256, scopes, revoked_at) VALUES (%s, %s, %s, %s, now())"
        " ON CONFLICT (id) DO NOTHING",
        (SEED_KEY_ID, "Demo data (cannot sign in)", bytes(32), ["appointments:write"]),
    )
    async with conn.cursor() as cur:
        await cur.executemany(
            "INSERT INTO visit_types (code, name, minutes, new_patients_only, telehealth, description)"
            " VALUES (%s, %s, %s, %s, %s, %s)",
            VISIT_TYPES,
        )
    provider_ids: dict[str, int] = {}
    provider_hours: dict[int, dict[int, list[tuple[time, time]]]] = {}
    provider_kinds: dict[int, list[str]] = {}
    for name, credentials, specialty, accepting, bio, kinds, hours in PROVIDERS:
        cur = await conn.execute(
            "INSERT INTO providers (full_name, credentials, specialty, accepting_new, bio)"
            " VALUES (%s, %s, %s, %s, %s) RETURNING id",
            (name, credentials, specialty, accepting, bio),
        )
        row = await cur.fetchone()
        assert row is not None
        pid = int(row["id"])  # type: ignore[call-overload]
        provider_ids[name], provider_hours[pid], provider_kinds[pid] = pid, hours, kinds
        async with conn.cursor() as batch:
            await batch.executemany(
                "INSERT INTO provider_visit_types (provider_id, visit_type) VALUES (%s, %s)",
                [(pid, kind) for kind in kinds],
            )
            await batch.executemany(
                "INSERT INTO provider_hours (provider_id, weekday, starts, ends) VALUES (%s, %s, %s, %s)",
                [(pid, day, start, end) for day, blocks in hours.items() for start, end in blocks],
            )
    # Dr. Ortiz is away on the Friday of next week.
    next_friday = today + timedelta(days=(4 - today.weekday()) % 7 + 7)
    await conn.execute(
        "INSERT INTO provider_time_off (provider_id, day, reason) VALUES (%s, %s, 'Conference')",
        (provider_ids["Lena Ortiz"], next_friday),
    )

    people = list(FIXED_PATIENTS)
    for i in range(150):
        name = f"{_FIRST[i % len(_FIRST)]} {_LAST[(i * 7) % len(_LAST)]}"
        born = date(1940, 1, 1) + timedelta(days=rng.randrange(0, 365 * 80))
        people.append((name, born, f"20755501{(20 + i) % 100:02d}"))
    patient_ids: list[int] = []
    for name, born, phone in people:
        cur = await conn.execute(
            "INSERT INTO patients (full_name, name_key, date_of_birth, phone) VALUES (%s, %s, %s, %s) RETURNING id",
            (name, name_key(name), born, phone),
        )
        row = await cur.fetchone()
        assert row is not None
        patient_ids.append(int(row["id"]))  # type: ignore[call-overload]

    # Past visits make most patients "established"; future ones fill part of the next two weeks. The first fixed
    # patient (Jordan) has one past visit and nothing upcoming, so the demo starts from a clean slate.
    appointments = 0
    established = [
        pid for i, pid in enumerate(patient_ids) if i == 0 or (i >= len(FIXED_PATIENTS) and rng.random() < 0.7)
    ]
    for offset, patients in ((-120, established), (1, rng.sample(patient_ids[len(FIXED_PATIENTS) :], 30))):
        for patient_id in patients:
            for _ in range(20):  # find a free slot for this patient
                pid = rng.choice(list(provider_hours))
                kind = "follow_up" if "follow_up" in provider_kinds[pid] else provider_kinds[pid][0]
                day = today + timedelta(days=offset + rng.randrange(0, 14 if offset > 0 else 100))
                blocks = open_blocks(day, provider_hours[pid].get(day.isoweekday(), []))
                if not blocks or day == today:
                    continue
                opens, closes = rng.choice(blocks)
                minutes = 30 if kind != "sick_visit" else 15
                slots = (closes.hour * 60 + closes.minute - opens.hour * 60 - opens.minute - minutes) // 15
                start = datetime.combine(day, opens, CLINIC_TZ) + timedelta(minutes=15 * rng.randrange(0, slots + 1))
                cur = await conn.execute(
                    """INSERT INTO appointments (provider_id, patient_id, visit_type, during, status, booked_via,
                                                 created_by_key, reason)
                       SELECT %s, %s, %s, %s, 'booked', 'staff', %s, 'Routine visit'
                        WHERE NOT EXISTS (SELECT 1 FROM appointments
                                           WHERE status IN ('held', 'booked') AND during && %s
                                             AND (provider_id = %s OR patient_id = %s))""",
                    (
                        pid,
                        patient_id,
                        kind,
                        Range(start, start + timedelta(minutes=minutes), "[)"),
                        SEED_KEY_ID,
                        Range(start, start + timedelta(minutes=minutes), "[)"),
                        pid,
                        patient_id,
                    ),
                )
                if cur.rowcount:
                    appointments += 1
                    break
    return {"providers": len(PROVIDERS), "patients": len(patient_ids), "appointments": appointments}
