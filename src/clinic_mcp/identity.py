"""Patient identity: name + date of birth + last four digits of the phone number on file.

A match returns a short-lived *patient reference* (`pv1.<payload>.<signature>`), an HMAC-signed token naming the
patient, the API key it was issued to and an expiry. Tools that act for a patient take the reference, never a
patient id, so a model cannot act for someone it has not verified, and a reference leaked from one integration is
useless under another key.

Failures all get the same answer, whichever detail was wrong, so the tool cannot be used to find out whether a
person is a patient. Failed attempts pause verification:

- 5 on one name and birth date within 15 minutes (someone guessing the phone digits),
- 10 on one name within 15 minutes, or 20 within a day (someone guessing the birth date, or guessing slowly),
- 50 on one API key within 15 minutes (a client trying many people).

Attempts made while paused are refused without being counted, so a pause always ends. The counts are kept per
HMAC of the name (never the name itself) and read under advisory locks on the key and the person, so parallel
guesses cannot slip past them.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta

from psycopg_pool import AsyncConnectionPool

from clinic_mcp.config import CLINIC_PHONE
from clinic_mcp.db import Conn
from clinic_mcp.errors import ClinicError

MAX_FAILURES_PER_PERSON = 5
MAX_FAILURES_PER_NAME = 10
MAX_FAILURES_PER_NAME_PER_DAY = 20
MAX_FAILURES_PER_KEY = 50
LOCKOUT_WINDOW = timedelta(minutes=15)
DAY = timedelta(days=1)


def _failed() -> ClinicError:
    # A new error each time: re-raising one shared instance would chain every failure's traceback onto it and keep
    # the typed details alive.
    return ClinicError(
        "verification_failed",
        "Those details do not match a patient record.",
        "Ask the patient to check the spelling of their full legal name, their date of birth and the phone number "
        "they gave the clinic. Do not say which detail was wrong.",
    )


def name_key(name: str) -> str:
    """A name folded for matching, ignoring accents, case, punctuation and spacing: "José  O'Neil" -> "jose oneil"."""
    decomposed = unicodedata.normalize("NFKD", name)
    letters = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    letters = re.sub(r"[^\w\s-]", "", letters.casefold())
    return re.sub(r"[\s_-]+", " ", letters).strip()


class AttemptHasher:
    """Keyed hashes of who an attempt was about. Keyed, so the attempts table cannot be matched against a list of
    names and birth dates without the signing secret."""

    def __init__(self, secret: str) -> None:
        self._key = hmac.new(secret.encode(), b"clinic_mcp/verification-attempt/v1", hashlib.sha256).digest()

    def person(self, name: str, date_of_birth: date) -> bytes:
        return self._mac(f"person|{name_key(name)}|{date_of_birth.isoformat()}")

    def name(self, name: str) -> bytes:
        return self._mac(f"name|{name_key(name)}")

    def _mac(self, text: str) -> bytes:
        return hmac.new(self._key, text.encode(), hashlib.sha256).digest()


@dataclass(frozen=True, slots=True)
class VerifiedPatient:
    patient_id: int
    key_id: str
    expires_at: int


class PatientReferences:
    """Issues and checks patient references. The key is derived from the signing secret, so it differs from the
    one that seals MCP request state."""

    PREFIX = "pv1"

    def __init__(self, secret: str, ttl_seconds: int, now: Callable[[], float] = time.time) -> None:
        self._key = hmac.new(secret.encode(), b"clinic_mcp/patient-reference/v1", hashlib.sha256).digest()
        self._ttl = ttl_seconds
        self._now = now

    def issue(self, patient_id: int, key_id: str) -> tuple[str, int]:
        expires_at = int(self._now()) + self._ttl
        payload = _b64(json.dumps({"p": patient_id, "k": key_id, "e": expires_at}, separators=(",", ":")).encode())
        return f"{self.PREFIX}.{payload}.{self._sign(payload)}", expires_at

    def check(self, reference: str, key_id: str) -> VerifiedPatient:
        parts = reference.strip().split(".")
        # Compared as bytes: compare_digest refuses non-ASCII str, and a reference is plain ASCII when genuine.
        if (
            len(parts) != 3
            or parts[0] != self.PREFIX
            or not hmac.compare_digest(self._sign(parts[1]).encode(), parts[2].encode("utf-8", "replace"))
        ):
            raise _not_verified("That patient reference is not valid.")
        try:
            claims = json.loads(_unb64(parts[1]))
            patient_id, issued_to, expires_at = int(claims["p"]), str(claims["k"]), int(claims["e"])
        except (ValueError, KeyError, TypeError) as error:
            raise _not_verified("That patient reference is not valid.") from error
        if issued_to != key_id:
            raise _not_verified("That patient reference was issued to another integration.")
        if expires_at <= self._now():
            raise _not_verified("The patient's verification has expired.")
        return VerifiedPatient(patient_id, issued_to, expires_at)

    def _sign(self, payload: str) -> str:
        return _b64(hmac.new(self._key, payload.encode(), hashlib.sha256).digest())


def _not_verified(message: str) -> ClinicError:
    return ClinicError("not_verified", message, "Verify the patient again with verify_patient.")


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


@dataclass(frozen=True, slots=True)
class Verification:
    patient_id: int
    first_name: str


async def verify_patient(
    pool: AsyncConnectionPool[Conn],
    hasher: AttemptHasher,
    key_id: str,
    full_name: str,
    date_of_birth: date,
    phone_last4: str,
) -> Verification:
    """The patient whose name, birth date and phone all match, or a ClinicError. Every counted attempt is recorded
    (the audit log records the refused ones too)."""
    person = hasher.person(full_name, date_of_birth)
    name = hasher.name(full_name)
    async with pool.connection() as conn, conn.transaction():
        # Key first, then name: always the same order, so two attempts cannot deadlock.
        await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 1))", (key_id,))
        await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 2))", (name.hex(),))
        cur = await conn.execute(
            """SELECT
                  count(*) FILTER (WHERE subject_hash = %(person)s AND at > now() - %(window)s) AS person,
                  count(*) FILTER (WHERE name_hash = %(name)s AND at > now() - %(window)s) AS name,
                  count(*) FILTER (WHERE name_hash = %(name)s) AS name_day,
                  count(*) FILTER (WHERE key_id = %(key)s AND at > now() - %(window)s) AS key
                 FROM verification_attempts
                WHERE NOT succeeded AND at > now() - %(day)s
                  AND (subject_hash = %(person)s OR name_hash = %(name)s OR key_id = %(key)s)""",
            {"person": person, "name": name, "key": key_id, "window": LOCKOUT_WINDOW, "day": DAY},
        )
        counts = await cur.fetchone()
        assert counts is not None
        locked = (
            int(counts["person"]) >= MAX_FAILURES_PER_PERSON  # type: ignore[call-overload]
            or int(counts["name"]) >= MAX_FAILURES_PER_NAME  # type: ignore[call-overload]
            or int(counts["name_day"]) >= MAX_FAILURES_PER_NAME_PER_DAY  # type: ignore[call-overload]
            or int(counts["key"]) >= MAX_FAILURES_PER_KEY  # type: ignore[call-overload]
        )
        matches: list[dict[str, object]] = []
        if not locked:
            cur = await conn.execute(
                "SELECT id, full_name, phone FROM patients WHERE name_key = %s AND date_of_birth = %s",
                (name_key(full_name), date_of_birth),
            )
            # Check every candidate the same way, so timing does not reveal which detail was right.
            matches = [
                row
                for row in await cur.fetchall()
                if hmac.compare_digest(str(row["phone"])[-4:].encode(), phone_last4.encode())
            ]
            # Committed before any error is raised. Attempts refused while paused are not counted, so a pause ends.
            await conn.execute(
                """INSERT INTO verification_attempts (key_id, subject_hash, name_hash, succeeded)
                   VALUES (%s, %s, %s, %s)""",
                (key_id, person, name, len(matches) == 1),
            )
    if locked:
        raise ClinicError(
            "verification_locked",
            "Verification is paused after too many attempts that did not match.",
            f"Do not keep trying. Ask the patient to call the front desk at {CLINIC_PHONE}, or offer "
            "request_staff_handoff.",
        )
    if len(matches) != 1:
        raise _failed()
    row = matches[0]
    return Verification(int(row["id"]), str(row["full_name"]).split()[0])  # type: ignore[call-overload]
