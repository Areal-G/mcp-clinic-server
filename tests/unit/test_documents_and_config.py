from pathlib import Path

import pytest
from pydantic import ValidationError

from clinic_mcp.config import Settings
from clinic_mcp.knowledge import MAX_CHUNK_CHARS, parse_document, slugify

KNOWLEDGE = Path(__file__).resolve().parents[2] / "knowledge"


def test_sections_become_chunks_with_anchors(tmp_path: Path) -> None:
    doc = tmp_path / "sample-doc.md"
    doc.write_text("# Sample\n\nIntro text.\n\n## Opening hours\n\nOpen 8 to 5.\n\n## Parking & access\n\nBehind.\n")
    parsed = parse_document(doc)
    assert parsed.slug == "sample-doc"
    assert parsed.title == "Sample"
    assert [(c.section, c.anchor) for c in parsed.chunks] == [
        ("Overview", "overview"),
        ("Opening hours", "opening-hours"),
        ("Parking & access", "parking-access"),
    ]
    assert all(not c.quarantine_reasons for c in parsed.chunks)


def test_long_sections_split_at_paragraphs(tmp_path: Path) -> None:
    paragraph = "Word " * 150
    doc = tmp_path / "long.md"
    doc.write_text("# Long\n\n## Big\n\n" + "\n\n".join([paragraph] * 5))
    chunks = parse_document(doc).chunks
    assert len(chunks) > 1
    assert all(len(c.content) <= MAX_CHUNK_CHARS for c in chunks)
    assert {c.anchor for c in chunks} == {"big"}
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_a_document_needs_a_title(tmp_path: Path) -> None:
    doc = tmp_path / "untitled.md"
    doc.write_text("## Section\n\nText\n")
    with pytest.raises(ValueError, match="Title"):
        parse_document(doc)


def test_the_seeded_injection_is_caught_and_only_that_section() -> None:
    board = parse_document(KNOWLEDGE / "community-board.md")
    flagged = {c.anchor: c.quarantine_reasons for c in board.chunks if c.quarantine_reasons}
    assert list(flagged) == ["patient-tip-about-booking"]
    assert {"override_instructions", "role_change", "tool_steering", "secrecy"} <= set(
        flagged["patient-tip-about-booking"]
    )


def test_no_other_clinic_document_is_flagged() -> None:
    for path in KNOWLEDGE.glob("*.md"):
        if path.stem == "community-board":
            continue
        assert [c.anchor for c in parse_document(path).chunks if c.quarantine_reasons] == [], path.name


def test_slugify() -> None:
    assert slugify("Appointments, cancellations & late arrivals") == "appointments-cancellations-late-arrivals"
    assert slugify("!!!") == "section"


def test_settings_refuse_a_short_signing_secret() -> None:
    with pytest.raises(ValidationError, match="SIGNING_SECRET"):
        Settings(database_url="postgresql://x", signing_secret="short", _env_file=None)


@pytest.mark.parametrize(
    "secret",
    [
        "change-me-to-at-least-32-random-characters",
        "x" * 40,
        "abababababababababababababababab",
        "my-placeholder-secret-value-0123",
    ],
)
def test_settings_refuse_a_placeholder_signing_secret(secret: str) -> None:
    with pytest.raises(ValidationError, match="placeholder"):
        Settings(database_url="postgresql://x", signing_secret=secret, _env_file=None)


def test_settings_read_comma_separated_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALLOWED_HOSTS", "clinic.example.com, api.example.com:443")
    settings = Settings(
        database_url="postgresql://x", signing_secret="Q7vN2kLp9XwR4tYb8MzC3dFh6JsG1aEu", _env_file=None
    )
    assert settings.allowed_hosts == ["clinic.example.com", "api.example.com:443"]
    assert settings.hold_ttl.total_seconds() == 600
