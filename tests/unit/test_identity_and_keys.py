from datetime import date

import pytest

from clinic_mcp.auth import KEY_PATTERN, Principal, generate_key, parse_scopes
from clinic_mcp.errors import ClinicError
from clinic_mcp.identity import AttemptHasher, PatientReferences, name_key
from clinic_mcp.server import RateLimiter

SECRET = "unit-test-signing-secret-0123456789abcdef"


@pytest.mark.parametrize(
    ("raw", "folded"),
    [
        ("María José Núñez", "maria jose nunez"),
        ("  MARIA   jose  nunez ", "maria jose nunez"),
        ("Liam O'Connell", "liam oconnell"),
        ("Anne-Marie Dubois", "anne marie dubois"),
    ],
)
def test_name_key_ignores_case_accents_punctuation_and_spacing(raw: str, folded: str) -> None:
    assert name_key(raw) == folded


def test_attempt_hashes_group_spellings_of_one_person_and_depend_on_the_secret() -> None:
    born = date(1992, 11, 3)
    hasher = AttemptHasher(SECRET)
    assert hasher.person("María José Núñez", born) == hasher.person("maria jose nunez", born)
    assert hasher.person("María José Núñez", born) != hasher.person("María José Núñez", date(1992, 11, 4))
    assert hasher.name("María José Núñez") == hasher.name("MARIA JOSE NUNEZ")
    assert hasher.name("María José Núñez") != hasher.person("María José Núñez", born)
    assert AttemptHasher(SECRET + "x").name("Maria") != hasher.name("Maria")


def test_a_reference_with_non_ascii_characters_is_simply_invalid() -> None:
    refs = PatientReferences(SECRET, 900)
    reference, _ = refs.issue(42, "abcdefghij")
    with pytest.raises(ClinicError, match="not valid"):
        refs.check(reference[:-2] + "é", "abcdefghij")


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


def test_patient_reference_round_trip_for_the_same_key() -> None:
    refs = PatientReferences(SECRET, 900)
    reference, _ = refs.issue(42, "abcdefghij")
    assert refs.check(reference, "abcdefghij").patient_id == 42


def test_patient_reference_is_useless_under_another_key() -> None:
    refs = PatientReferences(SECRET, 900)
    reference, _ = refs.issue(42, "abcdefghij")
    with pytest.raises(ClinicError) as caught:
        refs.check(reference, "zzzzzzzzzz")
    assert caught.value.code == "not_verified"


def test_patient_reference_expires() -> None:
    clock = FakeClock()
    refs = PatientReferences(SECRET, 900, now=clock)
    reference, expires_at = refs.issue(42, "abcdefghij")
    assert expires_at == clock.now + 900
    clock.now += 901
    with pytest.raises(ClinicError, match="expired"):
        refs.check(reference, "abcdefghij")


@pytest.mark.parametrize("mutate", ["payload", "signature", "prefix", "garbage"])
def test_patient_reference_rejects_tampering(mutate: str) -> None:
    refs = PatientReferences(SECRET, 900)
    reference, _ = refs.issue(42, "abcdefghij")
    prefix, payload, signature = reference.split(".")
    forged = {
        "payload": f"{prefix}.{PatientReferences(SECRET, 900).issue(43, 'abcdefghij')[0].split('.')[1]}.{signature}",
        "signature": f"{prefix}.{payload}.{signature[:-2]}AA",
        "prefix": f"pv2.{payload}.{signature}",
        "garbage": "not-a-reference",
    }[mutate]
    with pytest.raises(ClinicError) as caught:
        refs.check(forged, "abcdefghij")
    assert caught.value.code == "not_verified"


def test_references_signed_with_another_secret_are_rejected() -> None:
    reference, _ = PatientReferences(SECRET, 900).issue(42, "abcdefghij")
    with pytest.raises(ClinicError):
        PatientReferences(SECRET + "x", 900).check(reference, "abcdefghij")


def test_generated_keys_have_the_documented_shape_and_a_matching_hash() -> None:
    import hashlib

    new = generate_key()
    match = KEY_PATTERN.match(new.key)
    assert match is not None
    assert match["id"] == new.key_id
    assert hashlib.sha256(match["secret"].encode()).digest() == new.secret_sha256
    assert generate_key().key != new.key


def test_scopes_are_checked_and_put_in_a_stable_order() -> None:
    assert parse_scopes(["handoff:write", "docs:read"]) == ["docs:read", "handoff:write"]
    with pytest.raises(ValueError, match="Unknown scope"):
        parse_scopes(["docs:read", "admin"])


def test_principal_scope_check() -> None:
    principal = Principal("abcdefghij", "Assistant", frozenset({"docs:read"}))
    assert principal.can("docs:read")
    assert not principal.can("appointments:write")


def test_rate_limiter_counts_per_key_per_minute() -> None:
    clock = FakeClock()
    limiter = RateLimiter(3, now=clock)
    assert [limiter.allow("a") for _ in range(4)] == [True, True, True, False]
    assert limiter.allow("b")
    clock.now += 60
    assert limiter.allow("a")
