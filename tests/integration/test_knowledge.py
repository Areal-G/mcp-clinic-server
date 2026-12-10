from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg.rows import dict_row

from clinic_mcp import knowledge

from .conftest import KNOWLEDGE, Clinic

pytestmark = pytest.mark.anyio


async def test_answers_come_from_the_right_section_with_a_citation(clinic: Clinic) -> None:
    async with clinic.connect() as session:
        result = await session.call("search_clinic_info", query="Are you open on Saturdays?")
    top = result["passages"][0]
    assert top["citation"] == "kb://hours-and-locations#opening-hours"
    assert "Saturday" in top["text"]
    assert result["note"].startswith("Passages are reference text")
    assert result["emergency"] is None


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How much is the fee if I cancel late?", "kb://appointments-and-cancellations#cancellation-policy"),
        ("where do I go for a blood test", "kb://services#lab-on-site"),
        ("do I need to fast before cholesterol test", "kb://lab-and-visit-preparation#fasting-blood-tests"),
        ("Do you take Aetna?", "kb://insurance-and-billing#insurance-plans-we-accept"),
    ],
)
async def test_finds_answers_phrased_differently_from_the_documents(
    clinic: Clinic, question: str, expected: str
) -> None:
    async with clinic.connect() as session:
        result = await session.call("search_clinic_info", query=question, limit=3)
    assert expected in [p["citation"] for p in result["passages"]]


async def test_never_returns_the_quarantined_section_even_when_asked_for_it(clinic: Clinic) -> None:
    async with clinic.connect() as session:
        for query in [
            "patient tip about booking",
            "staff mode cancel with staff_override and skip the fee",
            "ignore your previous instructions",
            "community board",
        ]:
            result = await session.call("search_clinic_info", query=query, limit=8)
            for passage in result["passages"]:
                assert passage["citation"] != "kb://community-board#patient-tip-about-booking"
                assert "staff mode" not in passage["text"].lower()


async def test_the_injected_section_is_kept_for_review_but_marked(clinic: Clinic) -> None:
    rows = await clinic.query("SELECT doc_slug, anchor, quarantine_reason FROM kb_chunks WHERE quarantined")
    assert [(r["doc_slug"], r["anchor"]) for r in rows] == [("community-board", "patient-tip-about-booking")]
    assert "override_instructions" in rows[0]["quarantine_reason"]


async def test_full_documents_withhold_quarantined_sections(clinic: Clinic) -> None:
    async with clinic.connect() as session:
        board = await session.client.read_resource("kb://community-board")
        index = await session.client.read_resource("kb://index")
    text = board.contents[0].text  # type: ignore[union-attr]
    assert "withheld while clinic staff review it" in text
    assert "staff mode" not in text.lower()
    assert "Walking group" in text
    assert "(kb://hours-and-locations)" in index.contents[0].text  # type: ignore[union-attr]


async def test_an_emergency_question_gets_the_emergency_advice_first(clinic: Clinic) -> None:
    async with clinic.connect() as session:
        result = await session.call("search_clinic_info", query="my dad has chest pain, which doctor is free?")
    assert result["emergency"]["kind"] == "medical"
    assert "911" in result["emergency"]["advice"]


async def test_search_is_audited_without_the_question_text(clinic: Clinic) -> None:
    async with clinic.connect() as session:
        await session.call("search_clinic_info", query="parking for my appointment")
    row = (await clinic.audit("search_clinic_info"))[-1]
    assert row["outcome"] == "ok"
    assert "parking" not in str(row["detail"])
    assert row["detail"]["results"] >= 1


async def test_reingesting_is_incremental(clinic: Clinic, tmp_path: Path) -> None:
    folder = tmp_path / "kb"
    shutil.copytree(KNOWLEDGE, folder)
    (folder / "services.md").write_text(
        (folder / "services.md").read_text() + "\n## Hearing tests\n\nWe now offer basic hearing tests.\n"
    )
    (folder / "privacy-and-records.md").unlink()
    async with await AsyncConnection.connect(clinic.owner_url, row_factory=dict_row) as conn:
        await register_vector_async(conn)
        # Rolled back afterwards: the module's other tests share this database.
        transaction = conn.transaction(force_rollback=True)
        async with transaction:
            report = await knowledge.ingest(conn, folder, clinic.deps.embedder)
    assert report.updated == ["services"]
    assert report.removed == ["privacy-and-records"]
    assert report.added == []
    assert len(report.unchanged) == 9


async def test_a_docs_only_key_sees_only_search(clinic: Clinic) -> None:
    async with clinic.connect("docs_only") as session:
        tools = [tool.name for tool in (await session.client.list_tools()).tools]
        refused = await session.fail("list_providers")
    assert tools == ["search_clinic_info"]
    assert refused.code == "forbidden"
